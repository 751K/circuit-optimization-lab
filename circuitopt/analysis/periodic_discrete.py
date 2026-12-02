"""Periodic small-signal analyses on the engine's own discretization.

PAC and PNoise linearize a PSS orbit. This module solves them on exactly the
discrete operator the transient integrated: one period is re-run from the PSS
``x0`` on the orbit's own grid with ``linearize`` on, and every step ``k`` of
that record contributes its own row

    (G_k + a0_k C_k) dx_k + a1_k C_{k-1} dx_{k-1} + a2_k C_{k-2} dx_{k-2} = b_k

with the integrator's scaled ``[a0, a1, a2]`` (a backward-Euler self-start, a
variable-step BDF2 row, ...). There is no resampling onto a uniform grid and no
cell averaging: a device's ``ddt`` spike at a clock edge sits on the step that
resolved it, and a noise source enters at each step with its own PSD at that
step's operating point. The periodic boundary is the shooting one: the node
perturbation at the period end equals ``exp(j w T)`` times the one at the start,
and a device's internal unknowns at the start are settled from its terminals
(the same start the PSS shooting map uses, see ``_shooting_monodromy``).

The numerics live in the Rust core (``co_core::periodic_orbit``, bound as
``circuitopt_core.DiscreteOrbitOperator``):

* Every step's matrix is factored once, frequency-independently, through the
  engine's own condensed MNA system (device-private unknowns found from the
  record's pattern, componentwise backward-error check, full-LU fallback);
  steps are independent and factor in parallel.
* Only charge carries one step into the next, so the recurrences run on the
  ``r`` rows where some ``C_k`` (or an input's charge coupling) is nonzero --
  a compact model's resistive internal nodes and algebraic unknowns drop out.
* Per frequency only the scalar phases ``exp(j w t_k)`` and the ``n x n``
  boundary change; frequencies run in parallel.
* The PNoise adjoint is the exact transpose of the same operator; its
  boundary-dependent part is frequency-independent too and is built once.

This module orchestrates: it re-runs the period for the record, caches the
record and operator on ``pss_result``, and maps drives and outputs onto the
record's state. Every device family goes through this unchanged: the record
is the engine's.
"""
from __future__ import annotations

import numpy as np

from ..run_contract import SimulationInvalid

def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        return (value.shape, value.tobytes())
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def orbit_record(all_sizes, all_nf, tbias, pss_result, *, input_keys=(),
                 noise=False, cache=True):
    """The engine's small-signal record of one PSS period on its own grid.

    Returns ``{"lin": transient linearization, "nodes": {node: values at
    lin["t"]}, "inputs": {key: values at lin["t"]}, "input_keys": [...]}``.
    Every requested input key must be one of the orbit's waveforms. The record is cached on ``pss_result`` and widened (one re-run) when a later
    call needs more inputs or the noise PSDs.
    """
    from .transient_solver import transient

    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    t0 = float(t_orbit[0])
    orbit_inputs = pss_result.get("inputs", {}) or {}
    input_keys = tuple(input_keys)
    missing = sorted(key for key in input_keys if key not in orbit_inputs)
    if missing:
        raise ValueError(
            f"input key(s) {missing} are not input waveforms of the PSS orbit")
    store = pss_result.setdefault("_discrete_record_cache", {}) if cache else {}
    base = ("discrete_record_v1", _freeze(all_sizes), _freeze(all_nf),
            _freeze(tbias), float(period))
    have = store.get(base)
    if have is not None and set(input_keys) <= set(have["input_keys"]) and (
            have["noise"] or not noise):
        return have
    if have is not None:
        input_keys = tuple(sorted(set(input_keys) | set(have["input_keys"])))
        noise = noise or have["noise"]
    topo = pss_result["topology"]
    grid = t_orbit[t_orbit <= t0 + period]
    if grid[-1] < t0 + period:
        grid = np.append(grid, t0 + period)
    inputs = {key: np.interp(grid, t_orbit, np.asarray(val, float))
              for key, val in orbit_inputs.items()}
    request = {"noise_frequency": 1.0 if noise else None}
    if input_keys:
        request["inputs"] = list(input_keys)
    tr = transient(
        all_sizes, tbias, grid, topo=topo, nf=all_nf,
        corner=pss_result.get("corner"),
        model_types=pss_result.get("model_types"),
        device_kwargs=pss_result.get("device_kwargs"),
        V0=np.asarray(pss_result["x0"], float), inputs=inputs,
        node_inputs=pss_result.get("node_inputs"),
        current_inputs=pss_result.get("current_inputs"),
        max_step=pss_result.get("transient_max_step"),
        integration_method=pss_result.get("integration_method", "gear2"),
        linearize=request,
    )
    if int(tr.get("nfail", 0)):
        raise SimulationInvalid(
            "not_converged", "periodic orbit re-run for the small-signal "
            "record did not converge", analysis="pac")
    lin = tr["linearization"]
    tau = np.asarray(lin["t"], float)
    t_tr = np.asarray(tr["t"], float)
    nodes = {node: np.interp(tau, t_tr, np.asarray(tr["nodes"][node], float))
             for node in topo.solved}
    rec = {
        "lin": lin, "nodes": nodes,
        "inputs": {key: np.interp(tau, grid, val) for key, val in inputs.items()},
        "input_keys": tuple(input_keys), "noise": bool(noise),
        "t0": t0, "period": period,
    }
    if cache:
        store[base] = rec
    return rec


class DiscreteOrbitOperator:
    """The discrete periodic small-signal operator of one orbit record.

    ``weights`` is the output sense vector over the record's state; ``drive``
    an optional ``{input key: amplitude}`` whose couplings are folded into the
    per-step forcing (PAC). The numerics live in the Rust core
    (``co_core::periodic_orbit``): one factorisation per step through the
    engine's own condensed MNA system (in parallel), the charge-row
    recurrences, the monodromy, and the adjoint's frequency-independent
    boundary part are built here; :meth:`pac`, :meth:`adjoint` and
    :meth:`harmonics` then run per call.
    """

    def __init__(self, record, n_nodes, n_aug, weights, drive=None):
        from ._rust_periodic import discrete_orbit_operator

        lin = record["lin"]
        G = lin["G"]
        S = int(G.rows)
        tau = np.asarray(lin["t"], float) - float(record["t0"])
        core_drive = None
        if drive:
            names = list(lin["inputs"]["names"])
            amps = np.zeros(len(names), dtype=complex)
            for key, amp in drive.items():
                amps[names.index(key)] += complex(amp)
            core_drive = (lin["inputs"]["G"], lin["inputs"]["C"], amps)
        w = np.zeros(S)
        w[:len(weights)] = np.asarray(weights, float)
        self.n_internal = S - int(n_aug)
        try:
            self._core = discrete_orbit_operator(
                tau, float(record["period"]), lin["coefficients"], G, lin["C"],
                int(n_nodes), self.n_internal, w, core_drive)
        except RuntimeError as exc:                # a step that cannot be factored
            raise np.linalg.LinAlgError(str(exc)) from exc
        self.n, self.S, self.M = int(n_nodes), S, int(self._core.samples)
        self.R = np.asarray(self._core.charge_rows, dtype=int)
        self.has_drive = core_drive is not None

    @property
    def Phi(self):
        """Node monodromy over the period."""
        return self._core.monodromy

    @property
    def nbytes(self):
        return int(self._core.nbytes)

    def pac(self, freqs):
        """Sideband-0 response of the output to the drive ``exp(j w t)``."""
        if not self.has_drive:
            raise ValueError("operator was built without a drive")
        return self._core.pac(np.asarray(freqs, float))

    def adjoint(self, freqs, max_sideband, fundamental):
        """Per-sideband node adjoints ``Z_r`` for ``r = -K..K``.

        ``Z_r[p]`` is the sideband-0 output response to a unit current
        ``exp(j (w + r w0) t)`` injected into node ``p`` -- the transfer the
        cyclostationary fold contracts with each source's harmonics. Returns
        ``(nfreq, 2K+1, n)``.
        """
        try:
            return self._core.adjoint(np.asarray(freqs, float), int(max_sideband),
                                      float(fundamental))
        except (ValueError, RuntimeError) as exc:
            raise FloatingPointError(str(exc)) from exc

    def harmonics(self, values, count, fundamental):
        """Fourier coefficients ``(1/T) int v(t) exp(-j d w0 t) dt`` of per-step
        samples ``values`` (samples ``1..M-1`` on axis 0) for ``|d| < count/2``,
        laid out like an FFT of length ``count`` (index ``d % count``)."""
        values = np.asarray(values)
        flat = np.ascontiguousarray(values.reshape(values.shape[0], -1),
                                    dtype=complex)
        out = self._core.harmonics(flat, int(count), float(fundamental))
        return out.reshape((int(count),) + values.shape[1:])


def build_operator(record, topo, *, drive=None, cache=True, cache_store=None,
                   analysis="pac"):
    """A cached :class:`DiscreteOrbitOperator` for ``record``. An orbit the
    operator cannot be built on (too few steps, an overflowing or singular
    step matrix) raises :class:`SimulationInvalid`."""
    out_w = topo.output_weights()
    weights = np.zeros(topo.n)
    for node, wt in out_w.items():
        weights[topo.idx[node]] = wt
    base = ("discrete_operator_v1", id(record["lin"]), tuple(weights))
    key = base + (_freeze(dict(drive or {})),)
    store = cache_store if (cache and cache_store is not None) else {}
    if key in store:
        return store[key]
    if not drive:
        # The adjoint does not depend on a drive: any operator of this record
        # serves (a drive only adds charge rows, which carry no charge here).
        for other_key, other in store.items():
            if other_key[:3] == base:
                return other
    try:
        op = DiscreteOrbitOperator(record, topo.n, topo.n_aug, weights, drive=drive)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError,
            RuntimeError) as exc:
        raise SimulationInvalid(
            "periodic_operator_failed",
            "the periodic small-signal operator could not be built on this "
            f"orbit: {type(exc).__name__}: {exc}", analysis=analysis) from exc
    if cache and cache_store is not None:
        store[key] = op
    return op
