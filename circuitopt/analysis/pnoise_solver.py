"""Generic PSS-based periodic-noise solver.

This module contains the topology-independent PNoise machinery: the exact
adjoint on the engine's own discretization of the orbit
(:mod:`circuitopt.analysis.periodic_discrete`), the per-step noise sources, and
the cyclostationary fold to the baseband output. Wrappers such as the PMOS
chopper only provide a PSS orbit, optional PAC gains, and device-specific
noise policy.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..run_contract import NUMERICAL_FAILURES
from ..circuit._device_batch import open_orbit_batch
from ..circuit.device_factory import (
    apply_silicon_corner,
    build_devices,
    dev_corner,
    dev_nf,
    get_ss_params,
    resolve_binding,
)
from .noise_solver import band_rms, noise_analysis
from ..run_contract import ModelEvaluationError, SimulationInvalid
from .pac_solver import (
    _is_constant_wave,
    _merge_sizes_and_nf,
    pac_solve,
)
from .. import diagnostics

if TYPE_CHECKING:
    from ..circuit.device_factory import CircuitBinding


_KB = 1.380649e-23
_TEMP = 300.15


def _psd_matrix_sqrt(matrix):
    """Hermitian PSD square root used to modulate correlated 1/f noise.

    Accepts a single 4x4 matrix or any stack of them; ``eigh`` is applied to the
    whole stack in one call, which is what makes the orbit-wide version cheap
    (a 9984-matrix orbit: 73.5 ms one at a time, 15.5 ms stacked, identical to
    the last bit).
    """
    matrix = np.asarray(matrix, dtype=complex)
    adjoint = np.conjugate(np.swapaxes(matrix, -1, -2))
    values, vectors = np.linalg.eigh(0.5 * (matrix + adjoint))
    root = np.sqrt(np.maximum(values.real, 0.0))
    return (vectors * root[..., None, :]) @ np.conjugate(
        np.swapaxes(vectors, -1, -2))


#: 1/f reference and slope-probe frequencies. The exponent is read off the two
#: as a log-log slope; both come back from one noise call per orbit sample.
_FLICKER_REFERENCE_HZ = 1.0
_FLICKER_PROBE_HZ = 10.0


def _flicker_exponent(reference, probe):
    """Log-log 1/f slope between the reference and probe flicker matrices.

    Accepts single 4x4 matrices or any stack of them, and returns the matching
    array of slopes. Entries where either trace is non-positive -- the device
    has no resolvable 1/f content at that sample -- come back as ``nan``, which
    callers drop rather than average in.
    """
    ref_power = np.maximum(np.real(np.trace(reference, axis1=-2, axis2=-1)), 0.0)
    probe_power = np.maximum(np.real(np.trace(probe, axis1=-2, axis2=-1)), 0.0)
    resolvable = (ref_power > 0.0) & (probe_power > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(resolvable, probe_power / ref_power, np.nan)
        exponent = -np.log(ratio) / np.log(
            _FLICKER_PROBE_HZ / _FLICKER_REFERENCE_HZ)
    return np.where(resolvable, exponent, np.nan)


def _batched_terminal_noise(batch, entries, n_samples, term_value):
    """Terminal-noise grids for ``entries`` through the shared batch core.

    ``entries`` is ``[(row, name, drain, gate, source), ...]`` aligned with the
    devices ``batch`` was opened over; the orbit is handed over as one
    ``(device, sample)`` bias grid. Each block of samples costs one
    compiled-backend evaluation plus one noise call for the whole device set,
    in place of three scalar compact-model solves per device.

    Returns freshly allocated ``(white, flicker_factor, exponents)`` keyed by
    row. Nothing is written into the caller's grids, so a batch that dies
    mid-orbit leaves no half-filled state behind and the caller can simply fall
    back to evaluating the same devices one at a time. That matters most for
    the exponent lists, which are appended to rather than indexed: a partial
    batch followed by a full scalar pass would shift their median.
    """
    frequencies = np.array([_FLICKER_REFERENCE_HZ, _FLICKER_PROBE_HZ], float)
    bias = np.empty((3, len(entries), n_samples))   # (vs/vd/vg, device, sample)
    for m in range(n_samples):
        for position, (_row, _name, d, g, s) in enumerate(entries):
            bias[0, position, m] = term_value(s, m)
            bias[1, position, m] = term_value(d, m)
            bias[2, position, m] = term_value(g, m)
    result = batch.evaluate_grid(bias[0], bias[1], bias[2], frequencies)
    reference = result["noise_white"][:, :, 0]
    flicker = result["noise_flicker"]
    hermitian = 0.5 * (
        reference + np.conjugate(np.swapaxes(reference, -1, -2)))
    roots = _psd_matrix_sqrt(flicker[:, :, 0])
    slopes = _flicker_exponent(flicker[:, :, 0], flicker[:, :, 1])
    white_grid, flicker_grid, exponents = {}, {}, {}
    for position, (row, *_rest) in enumerate(entries):
        white_grid[row] = np.ascontiguousarray(hermitian[position])
        flicker_grid[row] = np.ascontiguousarray(roots[position])
        exponents[row] = [float(slope) for slope in slopes[position]
                          if np.isfinite(slope)]
    return white_grid, flicker_grid, exponents


def _fold_terminal_noise_source(
        adj, terminal_indices, white_grid, flicker_vector,
        frequency, ks, fundamental, max_sideband, flicker_exponent=1.0):
    """Fold one correlated multi-terminal cyclostationary noise source."""
    nb = len(ks)
    zterm = np.zeros((nb, len(terminal_indices)), dtype=complex)
    for terminal, indices in enumerate(terminal_indices):
        if indices is not None:
            zterm[:, terminal] = adj[indices]

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        contribution = float(np.real(np.einsum(
            "ra,rlab,lb->",
            zterm,
            white_grid,
            np.conj(zterm),
            optimize=True,
        )))
        nu = np.abs(float(frequency) + ks * float(fundamental))
        nu[nu < 1e-9] = 1e-9
        # Each sideband reads a window of the flicker harmonics that slides by
        # one row. Contracting them one sideband at a time recomputes einsum's
        # contraction path nb times over 4x4 operands, which costs far more than
        # the arithmetic; gathering the windows and contracting once is 33.3 ms
        # -> 4.3 ms over a whole PNoise fold. two_k - sideband is never negative
        # (sideband <= 2 * max_sideband), so the gather reproduces the slices.
        two_k = 2 * int(max_sideband)
        offsets = np.arange(nb)
        windows = flicker_vector[(two_k - offsets)[:, None] + offsets[None, :]]
        modulated = np.einsum("rt,srtq->sq", zterm, windows, optimize=True)
        contribution += float(np.sum(
            (modulated.real ** 2 + modulated.imag ** 2)
            / (nu ** float(flicker_exponent))[:, None]
        ))
    return max(contribution, 0.0)



def _static_bias_from_pss(topo, tbias, pss_result):
    if pss_result.get("current_inputs"):
        return None
    if any(not _is_constant_wave(v) for v in pss_result.get("inputs", {}).values()):
        return None
    if any(not _is_constant_wave(pss_result["nodes"][node]) for node in topo.solved):
        return None

    out = dict(tbias)
    inputs = pss_result.get("inputs", {})
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})
    for node, key in node_inputs.items():
        if key not in inputs or node not in topo.rails:
            return None
        value = float(np.asarray(inputs[key], float)[0])
        ref = topo.rails[node]
        if isinstance(ref, str):
            out[ref] = value
        elif abs(float(ref) - value) > 1e-9 * max(1.0, abs(value)):
            return None

    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in getattr(topo, "transient_inputs", {}).items():
        if key not in inputs or dev not in dev_by_name:
            return None
        gate = dev_by_name[dev][1]
        if gate in topo.idx or gate not in topo.rails:
            return None
        value = float(np.asarray(inputs[key], float)[0])
        ref = topo.rails[gate]
        if isinstance(ref, str):
            out[ref] = value
        elif abs(float(ref) - value) > 1e-9 * max(1.0, abs(value)):
            return None
    return out


def _try_lti_noise_fast_path(sizes, bias, freqs, *, pss_result, nf, corner,
                             band, gains, pac_result, input_drive,
                             noise_devices, gds_noise_devices,
                             model_types=None, device_kwargs=None):
    if noise_devices is not None or gds_noise_devices:
        return None
    topo = pss_result["topology"]
    tbias = _static_bias_from_pss(topo, dict(pss_result.get("bias", bias)), pss_result)
    if tbias is None:
        return None
    x0_guess = dict(zip(topo.solved, np.asarray(pss_result["x0"], float)))
    noise = noise_analysis(
        sizes, tbias, freqs, corner=corner, x0_guess=x0_guess, topo=topo, nf=nf,
        model_types=model_types, device_kwargs=device_kwargs,
    )
    if noise is None:
        return None
    if gains is None:
        if pac_result is None:
            if input_drive is None:
                raise ValueError("gains, pac_result, or input_drive is required")
            pac_result = pac_solve(
                sizes, tbias, freqs, pss_result=pss_result,
                input_drive=input_drive, nf=nf, corner=corner,
            )
        gains = pac_result["gains"]
    gains = np.asarray(gains, float)
    out_psd = np.asarray(noise["out_psd"], float)
    irn_psd = out_psd / np.maximum(gains ** 2, 1e-300)
    return {
        "freqs": np.asarray(freqs, float),
        "f_chop": 1.0 / float(pss_result.get("period", 1.0)),
        "fundamental": 1.0 / float(pss_result.get("period", 1.0)),
        "out_psd": out_psd,
        "out_asd": np.sqrt(out_psd),
        "dev_psd": noise.get("dev_psd", {}),
        "gains": gains,
        "irn_psd": irn_psd,
        "irn_uV_band": band_rms(freqs, irn_psd, band[0], band[1]) * 1e6,
        "out_uV_band": band_rms(freqs, out_psd, band[0], band[1]) * 1e6,
        "max_sideband": 0,
        "pss": pss_result,
        "pac": pac_result,
        "noise": noise,
        "method": "lti_noise_fast_path",
        "pnoise_linearization_cache_hit": False,
        "pnoise_cache_enabled": False,
        "pnoise_noise_source_count": len(noise.get("dev_psd", {})),
        "pnoise_rust_fold_used": False,
    }


def _sample_orbit_noise(devices, dev_inst, all_sizes, all_nf, corner,
                        gated_noise, n_samples, term_value, engine_noise):
    """Every device's noise at each of ``n_samples`` orbit samples.

    ``term_value(node, m)`` is a terminal voltage at sample ``m`` and
    ``engine_noise(name, m)`` the ``(white, 1 Hz flicker)`` drain-source PSD
    of a device the engine carries (``m`` an index array: all samples at
    once). Returns ``(Sth, Sfl, terminal_white,
    terminal_flicker_factor, terminal_flicker_exponents)``: per-sample scalar
    PSDs ``(devices, n_samples)`` and, for compact models with a terminal
    noise matrix, ``(n_samples, 4, 4)`` white matrices and flicker factors.
    """
    N = int(n_samples)
    Sth = np.zeros((len(devices), N))
    Sfl = np.zeros((len(devices), N))
    terminal_white = {}
    terminal_flicker_factor = {}
    terminal_flicker_exponents = {}
    for j, (name, _d, _g, _s) in enumerate(devices):
        if getattr(dev_inst[name], "HAS_TERMINAL_NOISE", False):
            terminal_white[j] = np.zeros((N, 4, 4), dtype=complex)
            terminal_flicker_factor[j] = np.zeros((N, 4, 4), dtype=complex)
            terminal_flicker_exponents[j] = []
    # Devices whose terminal noise comes straight from the compact model and
    # which nothing conductance-gates: the whole set is re-biased and read
    # back one orbit sample per compiled-backend call. Everything else stays
    # on the scalar loop below.
    batch_entries = [
        (j, name, d, g, s) for j, (name, d, g, s) in enumerate(devices)
        if j in terminal_white and name not in gated_noise
    ]
    batched_rows = set()
    batch = open_orbit_batch(
        (dev_inst[item[1]] for item in batch_entries), n_samples=N)
    if batch is not None:
        try:
            with batch:
                white_grid, flicker_grid, exponents = _batched_terminal_noise(
                    batch, batch_entries, N, term_value)
        except NUMERICAL_FAILURES as exc:
            # Re-run the set through the scalar adapter instead of guessing:
            # it names the offending device, which a batch status cannot.
            # Nothing has been written yet, so the scalar loop below simply
            # covers every device as if the batch had never been opened.
            diagnostics.note(
                "pnoise.terminal_noise_batch_fallback", exc,
                detail="periodic terminal-noise batch failed; "
                       "re-evaluating device by device",
            )
        else:
            terminal_white.update(white_grid)
            terminal_flicker_factor.update(flicker_grid)
            terminal_flicker_exponents.update(exponents)
            batched_rows = set(white_grid)
    # A device the engine carries reads its own noise statements at the orbit
    # state straight from the record: one vectorized read per device, no
    # terminal voltages needed.
    every_sample = np.arange(N)
    for j, (name, _d, _g, _s) in enumerate(devices):
        if j in terminal_white or name in gated_noise:
            continue
        S_th, S_fl1 = engine_noise(name, every_sample)
        Sth[j] = np.maximum(np.asarray(S_th, float), 0.0)
        Sfl[j] = np.maximum(np.asarray(S_fl1, float), 0.0)
        batched_rows.add(j)
    remaining = [(j, item) for j, item in enumerate(devices)
                 if j not in batched_rows]
    for m in range(N if remaining else 0):
        for j, (name, d, g, s) in remaining:
            Vs = term_value(s, m)
            Vd = term_value(d, m)
            Vg = term_value(g, m)
            if name in gated_noise:
                # Only the conductance-gated branch reads the small-signal
                # operating point. Evaluating it for every device would be a
                # second full compact-model solve per orbit sample whose
                # result the other two branches discard. Gated devices
                # are compact models with a terminal noise matrix (see
                # above), whose own linearization supplies gds.
                p = get_ss_params(
                    all_sizes[name][0], all_sizes[name][1], Vs, Vd, Vg,
                    corner=dev_corner(corner, name), nf=dev_nf(all_nf, name),
                    dev_inst=dev_inst[name],
                )
                S_th = 4.0 * _KB * _TEMP * abs(p["gds"])
                terminal_white[j][m, 0, 0] = S_th
                terminal_white[j][m, 2, 2] = S_th
                terminal_white[j][m, 0, 2] = -S_th
                terminal_white[j][m, 2, 0] = -S_th
                continue
            elif j in terminal_white:
                try:
                    noise = dev_inst[name].get_terminal_noise(
                        Vs, Vd, Vg, frequency=_FLICKER_REFERENCE_HZ)
                    white = noise.components.get("white")
                    flicker = noise.components.get("flicker")
                    if white is not None:
                        terminal_white[j][m] = 0.5 * (white + white.conj().T)
                    if flicker is not None:
                        terminal_flicker_factor[j][m] = (
                            _psd_matrix_sqrt(flicker))
                        probe = dev_inst[name].get_terminal_noise(
                            Vs, Vd, Vg, frequency=_FLICKER_PROBE_HZ
                        ).components.get("flicker")
                        exponent = (
                            float(_flicker_exponent(flicker, probe))
                            if probe is not None else float("nan")
                        )
                        if np.isfinite(exponent):
                            terminal_flicker_exponents[j].append(exponent)
                    continue
                except NUMERICAL_FAILURES as exc:
                    raise ModelEvaluationError(
                        name, "periodic terminal-noise evaluation", exc
                    ) from exc
            else:  # pragma: no cover - engine devices are read above
                raise AssertionError(f"unsampled device {name!r}")
    return (Sth, Sfl, terminal_white, terminal_flicker_factor,
            terminal_flicker_exponents)


def _assemble_noise_sources(devices, topo, samples, count, harmonics):
    """Fold-ready noise sources from per-sample PSDs.

    ``harmonics(values, axis)`` turns the sample axis into Fourier
    coefficients laid out like an FFT of length ``count``. Thermal noise is
    white, so its cyclostationary matrix is the Toeplitz of its POWER's
    harmonics. Flicker is a MODULATED stationary 1/f source i(t)=m(t)*n(t)
    with the modulation amplitude m(t)=sqrt(PWR(t)); its harmonic matrix is
    built from the harmonics of m(t), NOT of the power. (FFT(PWR) with a
    separable 1/sqrt(nu_k nu_l) weight over-counts a strongly-modulated 1/f
    source by <PWR>/<sqrt(PWR)>^2 -- several-fold for a hard switch whose
    PWR ∝ Ich(t)^2 spikes during conduction.)
    """
    Sth, Sfl, terminal_white, terminal_flicker_factor, exponents_by_row = samples
    idx = topo.idx
    Sthf = harmonics(Sth, 1)
    Mflf = harmonics(np.sqrt(Sfl), 1)
    sources = []
    for j, (name, d, g, s) in enumerate(devices):
        if j in terminal_white:
            exponents = exponents_by_row[j]
            flicker_exponent = (
                float(np.median(exponents)) if exponents else 1.0)
            sources.append((
                name,
                (idx.get(d), idx.get(g), idx.get(s), None),
                flicker_exponent,
                harmonics(terminal_white[j], 0),
                harmonics(terminal_flicker_factor[j], 0),
            ))
        else:
            sources.append((name, idx.get(d), idx.get(s), Sthf[j], Mflf[j]))
    for name, a, b, R in topo.resistors:
        sth = np.zeros(count, dtype=complex)
        sfl = np.zeros(count, dtype=complex)
        sth[0] = 4.0 * _KB * _TEMP / float(R)
        sources.append((name, idx.get(a), idx.get(b), sth, sfl))
    return sources


def _discrete_pnoise_setup(all_sizes, all_nf, tbias, pss_result, freqs, K,
                           fundamental, *, devices, corner, gated_noise,
                           switch_noise_conductance_gated, rails, node_inputs,
                           model_types, device_kwargs, cache=True):
    """Noise sources and sideband adjoints on the engine's own discretization.

    Each source is evaluated at every step of the orbit record (its own PSD
    at that step's operating point) and its harmonics are the exact
    quadrature of those samples; the adjoints ``Z_r`` are the transpose of
    the same discrete operator PAC solves (see
    :mod:`circuitopt.analysis.periodic_discrete`). Returns ``(noise_sources, adjs,
    cache_hit, meta)`` with ``adjs`` laid out ``[(r+K)*n + node]``.
    """
    from .periodic_discrete import build_operator, orbit_record

    topo = pss_result["topology"]
    idx = topo.idx
    record = orbit_record(all_sizes, all_nf, tbias, pss_result,
                          noise=True, cache=cache)
    op = build_operator(
        record, topo, cache=cache,
        cache_store=pss_result.setdefault("_discrete_operator_cache", {}),
        analysis="pnoise")
    lin = record["lin"]
    count = 4 * int(K) + 2
    key = ("pnoise_discrete_sources_v1", id(lin), count, float(fundamental),
           tuple(sorted(gated_noise)), bool(switch_noise_conductance_gated))
    store = pss_result.setdefault("_pnoise_cache", {}) if cache else {}
    cache_hit = key in store
    if cache_hit:
        sources = store[key]
    else:
        nodes, inputs = record["nodes"], record["inputs"]

        def term_value(node, m):                  # m = step m+1 of the record
            if node in idx:
                return nodes[node][m + 1]
            if node in node_inputs:
                return inputs[node_inputs[node]][m + 1]
            return rails[node]

        rows = {name: k for k, name in enumerate(lin["devices"])}
        white = np.asarray(lin["noise"]["white"], float)
        flicker = np.asarray(lin["noise"]["flicker"], float)

        def engine_noise(name, m):
            return white[m + 1, rows[name]], flicker[m + 1, rows[name]]

        dev_inst = build_devices(all_sizes, nf=all_nf, corner=corner, topo=topo,
                                 model_types=model_types,
                                 device_kwargs=device_kwargs)
        samples = _sample_orbit_noise(
            devices, dev_inst, all_sizes, all_nf, corner, gated_noise,
            op.M - 1, term_value, engine_noise)

        def harmonics(values, axis):
            moved = np.moveaxis(np.asarray(values), axis, 0)
            return np.moveaxis(op.harmonics(moved, count, fundamental), 0, axis)

        sources = _assemble_noise_sources(devices, topo, samples, count, harmonics)
        if cache:
            store[key] = sources
    t0 = time.perf_counter()
    try:
        with np.errstate(all="ignore"):
            Z = op.adjoint(freqs, K, fundamental)              # (nf, nb, n)
    except FloatingPointError as exc:
        raise SimulationInvalid(
            "non_finite_result",
            f"PNoise adjoint overflowed on this orbit: {exc}",
            analysis="pnoise") from exc
    adjs = Z.reshape(len(freqs), -1)
    meta = {"n_internal": op.n_internal, "steps": op.M - 1,
            "state_size": op.S - topo.n_branches,
            "adjoint_time_s": time.perf_counter() - t0}
    return sources, adjs, cache_hit, meta


def pnoise_solve(sizes: Mapping[str, tuple[float, float]], bias: Mapping[str, float],
                 freqs: np.ndarray, *, pss_result: dict, fundamental: float | None = None,
                 nf: int | Mapping[str, int] | None = None,
                 corner: str | Mapping[str, Any] | None = None,
                 max_sideband: int = 10,
                 band: tuple[float, float] = (0.05, 100.0), gains: Any = None,
                 pac_result: dict | None = None,
                 input_drive: Mapping[str, complex] | None = None,
                 noise_devices: Sequence[str] | None = None,
                 gds_noise_devices: Sequence[str] | None = None,
                 switch_noise_conductance_gated: bool = True,
                 cache_linearization: bool = True, lti_fast_path: bool = True,
                 binding: CircuitBinding | None = None) -> dict:
    """Solve periodic output noise around a PSS orbit.

    The circuit is linearized along the supplied PSS trajectory on the
    engine's own discretization of it: the adjoint is the transpose of the
    operator the transient integrated (its steps and integration rows), each
    noise source enters at every step with its PSD at that step's operating
    point, and the source harmonics are the exact quadrature of those samples
    (see :mod:`circuitopt.analysis.periodic_discrete`). The adjoint then folds
    cyclostationary device/resistor noise to the baseband output over
    ``max_sideband`` sidebands. A time-invariant orbit reduces exactly to
    ordinary noise analysis (``lti_fast_path``).

    If ``gains`` is not supplied, pass either ``pac_result`` or ``input_drive``;
    the latter lets this function run :func:`pac_solve` and compute input-
    referred noise with the same sideband-0 convention.

    ``gds_noise_devices`` replaces the named devices' noise by ``4kT|gds|``
    (no flicker) from their own linearization. It applies to compact models
    that return a terminal noise matrix (the BSIM4/ngspice PDKs); a device the
    engine carries (the Verilog-A OTFT) always contributes its own noise
    statements at its orbit state and is listed in
    ``pnoise_engine_noise_devices_not_gated`` instead.

    ``binding`` is an optional :class:`CircuitBinding`. Only its ``nf`` and
    ``corner`` fill in for the matching signature kwargs —
    ``topo``/``model_types``/``device_kwargs`` travel with ``pss_result`` and are
    NOT overridden. Explicit non-None ``nf``/``corner`` still win, and both still
    fall back to ``pss_result`` after this.
    """
    _, nf, corner, _, _, _ = resolve_binding(binding, nf=nf, corner=corner)
    freqs = np.asarray(freqs, float)
    if np.any(freqs < 0.0):
        raise ValueError("PNoise frequencies must be non-negative")
    topo = pss_result["topology"]
    n = topo.n
    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    if period <= 0.0:
        raise ValueError("PSS result must span one positive period")
    if corner is None:
        corner = pss_result.get("corner")
    if fundamental is None:
        fundamental = 1.0 / period
    fundamental = float(fundamental)
    if fundamental <= 0.0:
        raise ValueError("fundamental must be positive")

    K = int(max_sideband)
    if K < 0:
        raise ValueError("max_sideband must be non-negative")

    tbias = dict(pss_result.get("bias", bias))
    all_sizes, all_nf = _merge_sizes_and_nf(sizes, nf, pss_result)
    # per-device model binding (silicon) travels with the PSS result
    model_types = pss_result.get("model_types")
    device_kwargs = pss_result.get("device_kwargs")
    device_kwargs, corner = apply_silicon_corner(
        model_types, device_kwargs, corner)
    # Conductance gating (4kT*gds in place of a device's own noise) is for
    # compact models that hand back a terminal noise matrix. A device the
    # engine carries contributes its own noise statements at its orbit state
    # (internal nodes included), as Spectre does: for a switch those already
    # follow the channel through on and off, so there is nothing to gate.
    gated_noise = set()
    engine_noise_requested = ()
    requested_gate = (set(gds_noise_devices or ())
                      if switch_noise_conductance_gated else set())
    if requested_gate:
        probe = build_devices(all_sizes, nf=all_nf, corner=corner, topo=topo,
                              model_types=model_types,
                              device_kwargs=device_kwargs)
        gated_noise = {
            name for name in requested_gate
            if getattr(probe.get(name), "HAS_TERMINAL_NOISE", False)}
        engine_noise_requested = tuple(sorted(
            name for name in requested_gate - gated_noise if name in probe))
    if lti_fast_path:
        fast = _try_lti_noise_fast_path(
            all_sizes, tbias, freqs, pss_result=pss_result, nf=all_nf,
            corner=corner, band=band, gains=gains, pac_result=pac_result,
            input_drive=input_drive, noise_devices=noise_devices,
            gds_noise_devices=sorted(gated_noise),
            model_types=model_types, device_kwargs=device_kwargs,
        )
        if fast is not None:
            fast["f_chop"] = fundamental
            fast["fundamental"] = fundamental
            return fast

    rails = topo.rail_values(tbias)
    node_inputs = pss_result.get("node_inputs", {})
    devices = list(topo.devices)
    keep = set(noise_devices) if noise_devices is not None else None

    t_linear0 = time.perf_counter()
    all_noise_sources, adjs, cache_hit, meta = _discrete_pnoise_setup(
        all_sizes, all_nf, tbias, pss_result, freqs, K, fundamental,
        devices=devices, corner=corner, gated_noise=gated_noise,
        switch_noise_conductance_gated=switch_noise_conductance_gated,
        rails=rails, node_inputs=node_inputs,
        model_types=model_types, device_kwargs=device_kwargs,
        cache=cache_linearization)
    adjoint_time_s = float(meta["adjoint_time_s"])
    linearization_time_s = time.perf_counter() - t_linear0 - adjoint_time_s
    n_state = n

    noise_sources = [
        item for item in all_noise_sources
        if keep is None or item[0] in keep
    ]

    nb = 2 * K + 1
    ks = np.arange(-K, K + 1)
    m_grid = ks[:, None] - ks[None, :]

    def coeff(F, k):
        return F[np.asarray(k) % F.shape[0]]

    harm_offsets = np.arange(nb, dtype=int) * n_state
    # thermal: Toeplitz of the power harmonics (white -> correct).
    # flicker: the sqrt(PWR) modulation harmonics M_{-2K..2K}; the fold builds the
    # cyclostationary matrix S_kl = sum_a M_{k-a} M*_{l-a} / nu_a from them.
    mvec_idx = np.arange(-2 * K, 2 * K + 1)
    source_grids = []
    for name, pi, qi, sth_coeff, sfl_coeff in noise_sources:
        if isinstance(pi, tuple):
            terminal_indices = tuple(
                None if terminal is None
                else harm_offsets + int(terminal)
                for terminal in pi
            )
            source_grids.append((
                name,
                terminal_indices,
                None,
                coeff(sth_coeff, m_grid),
                coeff(sfl_coeff, mvec_idx),
                "terminal",
                float(qi),
            ))
        else:
            source_grids.append((
                name,
                None if pi is None else harm_offsets + int(pi),
                None if qi is None else harm_offsets + int(qi),
                coeff(sth_coeff, m_grid),
                coeff(sfl_coeff, mvec_idx),
                "scalar",
                1.0,
            ))
    has_terminal_noise = any(
        source[-2] == "terminal" for source in source_grids)
    # The compiled fold takes scalar (node-pair) sources; terminal-noise
    # sources need the general path and fold in Python below.
    use_rust_fold = not has_terminal_noise
    source_names = [name for name, *_ in source_grids]
    t_fold0 = time.perf_counter()
    if use_rust_fold:
        ns = len(source_grids)
        p_indices = np.full((ns, nb), -1, dtype=np.int64)
        q_indices = np.full((ns, nb), -1, dtype=np.int64)
        sth_stack = np.empty((ns, nb, nb), dtype=np.complex128)
        mfl_stack = np.empty((ns, 4 * K + 1), dtype=np.complex128)
        for si, (
                _name, p_idx, q_idx, sth_grid, mfl_vec, _kind, _exponent
        ) in enumerate(source_grids):
            if p_idx is not None:
                p_indices[si] = np.asarray(p_idx, dtype=np.int64)
            if q_idx is not None:
                q_indices[si] = np.asarray(q_idx, dtype=np.int64)
            sth_stack[si] = np.asarray(sth_grid, dtype=np.complex128)
            mfl_stack[si] = np.asarray(mfl_vec, dtype=np.complex128)
        args = (
            np.asarray(adjs, dtype=np.complex128),
            np.asarray(freqs, dtype=np.float64), int(K), float(fundamental),
            p_indices, q_indices, sth_stack, mfl_stack,
        )
        from ._rust_periodic import fold_psd

        out_psd, dev_stack = fold_psd(*args)
        dev_psd = {
            name: np.asarray(dev_stack[si], dtype=float)
            for si, name in enumerate(source_names)
        }
    else:
        out_psd = np.zeros(len(freqs))
        dev_psd = {name: np.zeros(len(freqs)) for name in source_names}
        two_k = 2 * K
        for fi, freq in enumerate(freqs):
            freq = float(freq)
            adj = adjs[fi]
            nu = np.abs(freq + ks * fundamental)        # nu_a per sideband
            nu[nu < 1e-9] = 1e-9
            inv_nu = 1.0 / nu

            for (
                    name, p_idx, q_idx, sth_grid, mfl_vec, kind, exponent
            ) in source_grids:
                if kind == "terminal":
                    contrib = _fold_terminal_noise_source(
                        adj,
                        p_idx,
                        sth_grid,
                        mfl_vec,
                        freq,
                        ks,
                        fundamental,
                        K,
                        exponent,
                    )
                    dev_psd[name][fi] += contrib
                    out_psd[fi] += contrib
                    continue
                if p_idx is None:
                    Z = np.zeros(nb, dtype=complex)
                else:
                    Z = adj[p_idx].copy()
                if q_idx is not None:
                    Z -= adj[q_idx]
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    # thermal (white): Toeplitz quadratic form Z^H S_th Z.
                    contrib = float(np.real(Z @ (sth_grid @ np.conj(Z))))
                    # flicker (1/f, cyclostationary): sum_a |sum_r Z_r M_{r-a}|^2 / nu_a,
                    # with M_{r-a}=mfl_vec[(r-a)+2K] -> for sideband a, slice [2K-a:2K-a+nb].
                    U = np.array([Z @ mfl_vec[two_k - a: two_k - a + nb]
                                  for a in range(nb)])
                    contrib += float(np.sum((U.real ** 2 + U.imag ** 2) * inv_nu))
                contrib = max(contrib, 0.0)
                dev_psd[name][fi] += contrib
                out_psd[fi] += contrib
    fold_time_s = time.perf_counter() - t_fold0

    if gains is None:
        if pac_result is None:
            if input_drive is None:
                raise ValueError("gains, pac_result, or input_drive is required")
            pac_result = pac_solve(
                sizes, bias, freqs, pss_result=pss_result,
                input_drive=input_drive, nf=nf, corner=corner,
            )
        gains = pac_result["gains"]
    gains = np.asarray(gains, float)
    irn_psd = out_psd / np.maximum(gains ** 2, 1e-300)
    return {
        "freqs": freqs,
        "f_chop": fundamental,
        "fundamental": fundamental,
        "out_psd": out_psd,
        "out_asd": np.sqrt(out_psd),
        "dev_psd": dev_psd,
        "gains": gains,
        "irn_psd": irn_psd,
        "irn_uV_band": band_rms(freqs, irn_psd, band[0], band[1]) * 1e6,
        "out_uV_band": band_rms(freqs, out_psd, band[0], band[1]) * 1e6,
        "max_sideband": K,
        "pss": pss_result,
        "pac": pac_result,
        "pnoise_linearization_cache_hit": bool(cache_hit),
        "pnoise_cache_enabled": bool(cache_linearization),
        "pnoise_state_size": int(meta["state_size"]),
        "pnoise_device_internal_states": int(meta["n_internal"]),
        "pnoise_discrete_steps": int(meta["steps"]),
        "pnoise_noise_source_count": int(len(noise_sources)),
        "pnoise_terminal_noise_source_count": int(sum(
            source[-2] == "terminal" for source in source_grids)),
        "pnoise_rust_fold_used": bool(use_rust_fold),
        "pnoise_conductance_gated_devices": tuple(sorted(gated_noise)),
        "pnoise_engine_noise_devices_not_gated": engine_noise_requested,
        "pnoise_linearization_time_s": float(linearization_time_s),
        "pnoise_adjoint_time_s": adjoint_time_s,
        "pnoise_fold_time_s": float(fold_time_s),
        "method": "pss_discrete_orbit_adjoint",
    }
