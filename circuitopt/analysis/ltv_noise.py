"""Bias-modulated transient noise along a large-signal trajectory (LTV).

:func:`circuitopt.analysis.transient_solver.transient` with ``noise=`` freezes every
noise PSD at the t0 operating point (ngspice ``trnoise``). Switched circuits --
a pixel reset, a sampled comparator, a switched-capacitor integrator -- need the
noise to follow the bias: a switch's channel noise exists only while it is on,
and the kT/C it leaves behind is frozen when it opens. This module does that as
a linear time-varying small-signal problem, the same first-order approximation
Spectre's transient noise and pnoise make:

1. run the noiseless transient (any backend);
2. linearize at every time point: ``G_k``, ``C_k`` and the noise sources' white
   PSD ``S_w`` and flicker coefficient ``K`` (``S = K/f``) --
   ``device.evaluate_batch(vs, vd, vg, noise_frequency=f)`` gives every device's
   four-terminal G/C/noise along the trajectory in batched compiled calls;
3. hand the stacks to :class:`LtvNoise`, which runs everything else in Rust
   (``circuitopt_core.ltv_*``): per-step LU of ``C_k/h + G_k`` (backward Euler),
   exact covariance propagation, exact per-step probe variances, and parallel
   Monte Carlo.

Flicker noise is a sum of Ornstein-Uhlenbeck processes (``per_decade`` time
constants per decade between ``tau_min`` and ``tau_max``) scaled by
``sqrt(K_k)``; it is 1/f between ``1/(2 pi tau_max)`` and ``1/(2 pi tau_min)``.

Conventions: ``S_w`` is one-sided (A^2/Hz); a backward-Euler step of length
``h`` draws variance ``S_w/(2h)``. Node voltages are the noise ``dv`` on the
rows of ``G``/``C``; a source column of ``B`` is the current it injects (+1 into
a node, -1 out of one).
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np


def flicker_taus(tau_min: float = 1e-8, tau_max: float = 1.0,
                 per_decade: int = 3) -> tuple[np.ndarray, float]:
    """OU time constants for the 1/f synthesis and their ln-spacing ``dln``."""
    n = int(round(np.log10(tau_max / tau_min) * per_decade)) + 1
    taus = np.geomspace(tau_min, tau_max, n)
    return taus, float(np.log(taus[1] / taus[0]))


def _core():
    import circuitopt_core

    return circuitopt_core


class PackedMatrices:
    """A ``(steps, rows, cols)`` stack of matrices sharing one sparsity pattern,
    stored as ``values`` ``(steps, nnz)`` at the flat row-major positions
    ``index`` ``(nnz,)``.

    ``transient(linearize=...)`` returns its ``G``/``C``/input couplings this
    way: the topology fixes which entries can ever be nonzero, so a long record
    keeps only those (a third of a dense 10 x 10 on a switched-capacitor stage).
    The Rust kernels consume it directly. ``stack[k]`` is step ``k`` as a dense
    matrix, ``stack[a:b]`` a packed sub-stack, and ``toarray()`` the full dense
    stack (``np.asarray`` works too) -- mind its size on a long transient.
    """

    __slots__ = ("values", "index", "rows", "cols")

    def __init__(self, values, index, rows: int, cols: int):
        self.values = np.ascontiguousarray(values, dtype=float)
        self.index = np.ascontiguousarray(index, dtype=np.int64)
        self.rows, self.cols = int(rows), int(cols)
        if self.values.ndim != 2 or self.values.shape[1] != self.index.size:
            raise ValueError("values must be (steps, nnz) matching index")
        if self.index.size and (self.index.min() < 0 or self.index.max() >= self.rows * self.cols):
            raise ValueError("index out of range for rows x cols")

    @classmethod
    def from_dense(cls, dense) -> "PackedMatrices":
        """Pack a dense ``(steps, rows, cols)`` stack on its union nonzero pattern."""
        dense = np.asarray(dense, dtype=float)
        steps, rows, cols = dense.shape
        flat = dense.reshape(steps, rows * cols)
        index = np.flatnonzero(np.any(flat != 0.0, axis=0))
        return cls(flat[:, index], index, rows, cols)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.values.shape[0], self.rows, self.cols)

    ndim = 3
    dtype = np.dtype(float)

    @property
    def nbytes(self) -> int:
        return self.values.nbytes + self.index.nbytes

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return PackedMatrices(self.values[key], self.index, self.rows, self.cols)
        if isinstance(key, (int, np.integer)):
            out = np.zeros(self.rows * self.cols)
            out[self.index] = self.values[key]
            return out.reshape(self.rows, self.cols)
        return self.toarray()[key]

    def toarray(self) -> np.ndarray:
        out = np.zeros((len(self), self.rows * self.cols))
        out[:, self.index] = self.values
        return out.reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        out = self.toarray()
        return out if dtype is None else out.astype(dtype)

    def _core_arg(self):
        return (self.values, self.index, self.rows, self.cols)

    def __repr__(self) -> str:
        return (f"PackedMatrices(shape={self.shape}, nnz={self.index.size}, "
                f"{self.nbytes / 2**20:.1f} MiB)")


def _stack(x, name):
    """A dense (steps, rows, cols) array, or PackedMatrices, as a Rust stack arg."""
    if isinstance(x, PackedMatrices):
        return x._core_arg()
    a = np.ascontiguousarray(x, dtype=float)
    if a.ndim != 3:
        raise ValueError(f"{name} must be (steps, rows, cols), got shape {a.shape}")
    return a


def _f64(x, ndim):
    a = np.ascontiguousarray(x, dtype=float)
    if a.ndim != ndim:
        raise ValueError(f"expected a {ndim}-D array, got shape {a.shape}")
    return a


class LtvNoise:
    """An LTV noise system: ``t`` (steps), ``G``/``C`` (steps x n x n, dense
    arrays or :class:`PackedMatrices`), white
    sources ``B`` (n x ns) with PSDs ``Sw`` (ns x steps), and optional flicker
    sources ``Bf`` (n x nf) with coefficients ``K`` (nf x steps).

    ``labels`` names the n rows so probes can be given as ``{node: weight}``.
    Arrays are kept as C-contiguous float64 and passed to Rust without copies.
    """

    def __init__(self, t, G, C, B, Sw, *, Bf=None, K=None, labels: Sequence[str] | None = None,
                 tau_min: float = 1e-8, tau_max: float = 1.0, per_decade: int = 3):
        self.t = _f64(t, 1)
        self.G = G if isinstance(G, PackedMatrices) else _f64(G, 3)
        self.C = C if isinstance(C, PackedMatrices) else _f64(C, 3)
        steps, n, _ = self.G.shape
        self.B = _f64(np.reshape(B, (n, -1)), 2)
        self.Sw = _f64(np.reshape(Sw, (self.B.shape[1], steps)), 2)
        if Bf is None or K is None or np.size(K) == 0:
            self.Bf, self.K = np.zeros((n, 0)), np.zeros((0, steps))
        else:
            self.Bf = _f64(np.reshape(Bf, (n, -1)), 2)
            self.K = _f64(np.reshape(K, (self.Bf.shape[1], steps)), 2)
        self.taus, self.dln = flicker_taus(tau_min, tau_max, per_decade)
        self.labels = list(labels) if labels is not None else [str(i) for i in range(n)]
        self.idx = {name: i for i, name in enumerate(self.labels)}
        self.n, self.steps = n, steps

    @classmethod
    def from_transient(cls, result, topo, *, include=None, exclude=(), flicker_devices=None,
                       temperature: float = 300.15, white_scale: float = 1.0,
                       flicker_scale: float = 1.0, **taus) -> "LtvNoise":
        """Build from ``transient(..., linearize={"noise_frequency": f})``.

        ``G``/``C`` are the integrator's own linearization (no device is
        re-evaluated). Sources: each device's drain-source channel noise
        (white ``S_w``; flicker as ``K = S_fl(f) * f``, exact at ``f``) and each
        resistor's ``4kT/R``. ``include``/``exclude`` filter source names;
        ``flicker_devices`` limits the flicker states (default: all devices).
        """
        lin = result.get("linearization") if isinstance(result, Mapping) else None
        if lin is None:
            raise ValueError('transient result has no "linearization"; pass linearize=')
        labels = list(lin["labels"])
        row = {name: i for i, name in enumerate(labels)}
        steps, n = len(lin["t"]), len(labels)
        keep = lambda name: (include is None or name in include) and name not in exclude
        cols, sw, fcols, kf = [], [], [], []
        noise = lin.get("noise")
        if noise is not None:
            f = float(noise["frequency"])
            terminals = {name: (d, s) for name, d, _g, s in topo.devices}
            for k, name in enumerate(lin["devices"]):
                if not keep(name):
                    continue
                d, s = terminals[name]
                col = np.zeros(n)
                if d in row:
                    col[row[d]] -= 1.0        # channel current leaves the drain node
                if s in row:
                    col[row[s]] += 1.0
                cols.append(col)
                sw.append(np.maximum(noise["white"][:, k], 0.0) * white_scale)
                if flicker_devices is None or name in flicker_devices:
                    fcols.append(col)
                    kf.append(np.maximum(noise["flicker"][:, k], 0.0) * f * flicker_scale)
        kt4 = 4.0 * 1.380649e-23 * float(temperature)
        for item in getattr(topo, "resistors", []) or []:
            name, a, b, r = item[:4]
            if not keep(name):
                continue
            col = np.zeros(n)
            if a in row:
                col[row[a]] += 1.0
            if b in row:
                col[row[b]] -= 1.0
            cols.append(col)
            sw.append(np.full(steps, kt4 / float(r)))
        B = np.array(cols).T if cols else np.zeros((n, 0))
        Sw = np.array(sw) if sw else np.zeros((0, steps))
        Bf = np.array(fcols).T if fcols else None
        K = np.array(kf) if kf else None
        return cls(lin["t"], lin["G"], lin["C"], B, Sw, Bf=Bf, K=K, labels=labels, **taus)

    # -- helpers --------------------------------------------------------------
    def _system(self):
        return (self.t, _stack(self.G, "G"), _stack(self.C, "C"), self.B, self.Sw, self.Bf,
                self.K, self.taus, self.dln)

    def step_index(self, time: float) -> int:
        """Nearest time-grid index to ``time``."""
        return int(np.argmin(np.abs(self.t - float(time))))

    def probe_vector(self, probe) -> np.ndarray:
        """``{node: weight}``, a node name, or an n-vector -> n-vector."""
        if isinstance(probe, str):
            probe = {probe: 1.0}
        if isinstance(probe, Mapping):
            e = np.zeros(self.n)
            for node, w in probe.items():
                e[self.idx[node]] += float(w)
            return e
        e = np.asarray(probe, dtype=float)
        if e.shape != (self.n,):
            raise ValueError(f"probe vector must have length {self.n}")
        return e

    def _coef(self, functionals: Sequence[Iterable[tuple[float, float]]]) -> np.ndarray:
        coef = np.zeros((self.steps, len(functionals)))
        for a, terms in enumerate(functionals):
            for time, c in terms:
                coef[self.step_index(time), a] += float(c)
        return coef

    # -- analyses ---------------------------------------------------------------
    def functional_cov(self, functionals, probe, *, white: bool = True,
                       flicker: bool = True) -> np.ndarray:
        """Exact covariance of ``F_a = sum_i c_i * probe . dv(t_i)``.

        ``functionals`` is a list of ``[(t_i, c_i), ...]``; a CDS difference is
        ``[(t_rst, -1), (t_sig, +1)]``. Times snap to the nearest grid point.
        """
        return _core().ltv_functional_cov(
            *self._system(), self._coef(functionals), self.probe_vector(probe),
            white=white, flicker=flicker)

    def variance(self, terms, probe, *, white: bool = True, flicker: bool = True) -> float:
        """Variance of one functional (see :meth:`functional_cov`)."""
        return float(self.functional_cov([terms], probe, white=white, flicker=flicker)[0, 0])

    def components(self, terms, probe) -> tuple[float, float]:
        """``(white, flicker)`` variance of one functional; they add."""
        vw = self.variance(terms, probe, flicker=False)
        vf = self.variance(terms, probe, white=False) if self.K.shape[0] else 0.0
        return vw, vf

    def probe_variance(self, probes, *, white: bool = True, flicker: bool = True) -> np.ndarray:
        """Exact variance of each probe at every step: ``(steps, len(probes))``."""
        rows = np.array([self.probe_vector(p) for p in probes]).reshape(-1, self.n)
        return _core().ltv_probe_variance(*self._system(), np.ascontiguousarray(rows),
                                          white=white, flicker=flicker)

    def monte_carlo(self, sample_times: Mapping[str, float], probes, *, n_mc: int = 1000,
                    seed: int = 1, white: bool = True, flicker: bool = True) -> dict:
        """Sampled noise: ``{probe_key: {sample_name: (n_mc,) array}}``.

        ``probes`` is a list of node names or a ``{key: {node: weight}}`` map.
        Streams are seeded per chunk, so results depend only on ``seed``/``n_mc``.
        """
        if isinstance(probes, Mapping):
            keys, rows = list(probes), [self.probe_vector(p) for p in probes.values()]
        else:
            keys, rows = list(probes), [self.probe_vector(p) for p in probes]
        names = list(sample_times)
        steps = [self.step_index(sample_times[k]) for k in names]
        out = _core().ltv_monte_carlo(
            *self._system(), steps, np.ascontiguousarray(np.array(rows).reshape(-1, self.n)),
            int(n_mc), int(seed), white=white, flicker=flicker)
        return {key: {name: out[i, p].copy() for i, name in enumerate(names)}
                for p, key in enumerate(keys)}


def linear_response(result, perturbations, *, dc_start: bool = True):
    """Small-signal response of every node to input perturbations, from a
    ``transient(..., linearize={"inputs": [key, ...]})`` result -- the first-order
    replacement for "change the input a little and run the transient again".

    ``perturbations`` is ``{input_key: du}`` (or a list of such mappings, solved
    together with one factorization per step). ``du`` is sampled on the
    linearization grid ``result["linearization"]["t"]`` or, if it has the
    requested grid's length, on ``result["t"]`` (then interpolated).

    It uses the transient's own integration coefficients (BE or gear2), so it
    equals (perturbed - nominal transient) to second order in ``du``. The start
    is the DC response to ``du(t0)`` when ``dc_start`` (what a re-run transient
    does, since it solves its own initial operating point), else zero.

    Returns ``{label: dx(t)}`` over the linearization grid (a list for a list).
    """
    lin = result.get("linearization") if isinstance(result, Mapping) else None
    if lin is None or "inputs" not in lin:
        raise ValueError('linear_response needs transient(..., linearize={"inputs": [...]})')
    names = list(lin["inputs"]["names"])
    t = np.asarray(lin["t"], dtype=float)
    single = isinstance(perturbations, Mapping)
    cases = [perturbations] if single else list(perturbations)
    du = np.zeros((len(cases), len(t), len(names)))
    for r, case in enumerate(cases):
        for key, wave in case.items():
            if key not in names:
                raise KeyError(f"{key!r} was not recorded; linearize inputs are {names}")
            w = np.asarray(wave, dtype=float)
            if w.shape == t.shape:
                du[r, :, names.index(key)] = w
            elif "t" in result and w.shape == np.shape(result["t"]):
                du[r, :, names.index(key)] = np.interp(t, np.asarray(result["t"], float), w)
            else:
                raise ValueError(f"perturbation {key!r} has length {w.size}, "
                                 f"expected {t.size} (linearization grid)")
    dx = _core().ltv_linear_response(
        _stack(lin["G"], "G"), _stack(lin["C"], "C"),
        _stack(lin["inputs"]["G"], "Gin"), _stack(lin["inputs"]["C"], "Cin"),
        np.ascontiguousarray(lin["coefficients"], dtype=float), du, dc_start=dc_start)
    labels = list(lin["labels"])
    packed = [{name: a[:, i] for i, name in enumerate(labels)} for a in dx]
    return packed[0] if single else packed
