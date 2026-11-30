"""Transient noise: random noise currents injected into a transient run.

Same idea as Spectre's ``tran ... noisefmax=`` and ngspice's ``trnoise``:

1. Solve the DC operating point and collect every noise source the small-signal
   ``noise`` analysis uses (:func:`circuitopt.noise_solver.noise_sources`):
   MOS channel noise (thermal + 1/f), the correlated terminal-noise matrices of
   compact BSIM4 models, and 4kT/R of every resistor.
2. For each source, draw a Gaussian random current whose one-sided PSD matches
   the source's PSD between ``fmin`` and ``fmax``. Correlated ports of one
   device (drain/gate/source of a terminal-noise model) are drawn jointly from
   the cross-spectral matrix, so their correlation is kept. Sources are
   independent of each other.
3. Sample the currents every ``1/(2*fmax)`` seconds and add them to the
   transient as ordinary time-varying current sources (``current_inputs``).
   The solver interpolates linearly between samples, which keeps the
   low-frequency PSD exact and rolls off the band edge like a sinc^2.

Limitation: the noise PSDs are frozen at the DC operating point. This is exact
for small-signal (linear) operation around that point, and is what ngspice's
``trnoise`` sources do, but it does not modulate noise with a large signal the
way Spectre's bias-dependent transient noise does. Switched circuits whose
devices change operating region (choppers, comparators) should use ``pnoise``
for cyclostationary noise or treat this result as a stationary estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import copy
import logging

import numpy as np
from scipy.fft import next_fast_len

from . import diagnostics
from .noise_solver import NoiseSource, noise_sources


_MAX_FFT = 2 ** 26        # samples per source; ~1 GB of complex spectrum at k=3


@dataclass(frozen=True)
class TransientNoise:
    """Transient-noise settings.

    fmax : highest noise frequency [Hz]. Noise is sampled every 1/(2*fmax),
        so this sets the time step the solver must take.
    fmin : lowest noise frequency [Hz]; default ``1/(tstop - tstart)``. Below
        it no noise is generated, which bounds the 1/f power.
    seed : random seed (``None`` draws a fresh one, reported in the result).
    scale : multiplier on every noise PSD (``0`` turns noise off while keeping
        the same time grid, handy for a noiseless reference run).
    sources : only these source names (devices/resistors) make noise.
    points_per_decade : density of the log grid the PSDs are evaluated on
        before interpolation onto the FFT bins.
    return_currents : include the injected current waveforms in the result.
    """
    fmax: float
    fmin: float | None = None
    seed: int | None = None
    scale: float = 1.0
    sources: tuple[str, ...] | None = None
    points_per_decade: int = 40
    return_currents: bool = False

    @classmethod
    def coerce(cls, value: Any) -> "TransientNoise":
        if isinstance(value, cls):
            config = value
        elif isinstance(value, Mapping):
            known = {field for field in cls.__dataclass_fields__}
            unknown = sorted(set(value) - known)
            if unknown:
                raise ValueError(
                    f"Unknown transient noise option(s) {unknown}; "
                    f"valid keys are {sorted(known)}")
            if "fmax" not in value:
                raise ValueError("transient noise needs 'fmax' [Hz]")
            config = cls(**dict(value))
        else:
            raise TypeError(
                "noise must be a TransientNoise or a mapping with at least 'fmax'")
        sources = config.sources
        if sources is not None:
            sources = (sources,) if isinstance(sources, str) else tuple(sources)
        config = replace(config, fmax=float(config.fmax), sources=sources,
                         fmin=None if config.fmin is None else float(config.fmin),
                         scale=float(config.scale))
        if not np.isfinite(config.fmax) or config.fmax <= 0.0:
            raise ValueError("transient noise fmax must be positive")
        if config.fmin is not None and not 0.0 < config.fmin < config.fmax:
            raise ValueError("transient noise needs 0 < fmin < fmax")
        if config.scale < 0.0 or not np.isfinite(config.scale):
            raise ValueError("transient noise scale must be >= 0")
        if int(config.points_per_decade) < 4:
            raise ValueError("points_per_decade must be at least 4")
        return config


def _psd_factor(psd: np.ndarray) -> np.ndarray:
    """``L`` with ``L L^H = psd`` for a stack of Hermitian PSD matrices."""
    hermitian = 0.5 * (psd + np.conj(np.swapaxes(psd, -1, -2)))
    if hermitian.shape[-1] == 1:
        return np.sqrt(np.maximum(hermitian.real, 0.0)).astype(complex)
    values, vectors = np.linalg.eigh(hermitian)
    return vectors * np.sqrt(np.maximum(values, 0.0))[..., None, :]


def synthesize(psd_on_bins: np.ndarray, n_fft: int, dt: float,
               rng: np.random.Generator) -> np.ndarray:
    """Real Gaussian sequences with a given one-sided cross-spectral density.

    psd_on_bins : ``(n_fft//2 + 1, k, k)`` one-sided cross-PSD [unit^2/Hz] on
        the rfft bins ``f = m / (n_fft*dt)``. Bins set to zero carry no noise.
    Returns ``(k, n_fft)`` samples spaced ``dt``.
    """
    nbins, k, _ = psd_on_bins.shape
    if nbins != n_fft // 2 + 1:
        raise ValueError("psd_on_bins must cover the rfft bins of n_fft")
    white = (rng.standard_normal((nbins, k))
             + 1j * rng.standard_normal((nbins, k))) / np.sqrt(2.0)
    # E|X_m|^2 = n_fft*S/(2*dt) puts S*df of variance in every interior bin.
    spectrum = np.einsum("fij,fj->fi", _psd_factor(psd_on_bins), white)
    spectrum *= np.sqrt(n_fft / (2.0 * dt))
    spectrum[0] = 0.0                    # no DC noise
    if n_fft % 2 == 0:
        spectrum[-1] = 0.0               # Nyquist bin has no quadrature partner
    return np.fft.irfft(spectrum, n=n_fft, axis=0).T


def _interp_log(freqs: np.ndarray, values: np.ndarray, targets: np.ndarray):
    """Interpolate ``(F, k, k)`` complex values linearly in log-frequency."""
    x = np.log(freqs)
    xt = np.log(targets)
    flat = values.reshape(len(freqs), -1)
    out = np.empty((len(targets), flat.shape[1]), dtype=complex)
    for col in range(flat.shape[1]):
        out[:, col] = (np.interp(xt, x, flat[:, col].real)
                       + 1j * np.interp(xt, x, flat[:, col].imag))
    return out.reshape((len(targets),) + values.shape[1:])


def _merged_grid(tgrid: np.ndarray, tnoise: np.ndarray, dt: float):
    """Union of the caller's grid and the noise sample times.

    Noise samples closer than ``1e-6*dt`` to a caller point are dropped so the
    solver never sees a near-zero step; the caller's points are all kept.
    """
    inside = tnoise[(tnoise > tgrid[0]) & (tnoise < tgrid[-1])]
    pos = np.searchsorted(tgrid, inside)
    left = np.abs(inside - tgrid[np.clip(pos - 1, 0, len(tgrid) - 1)])
    right = np.abs(tgrid[np.clip(pos, 0, len(tgrid) - 1)] - inside)
    inside = inside[np.minimum(left, right) > 1e-6 * dt]
    return np.union1d(tgrid, inside)


def _fixed_node(topo) -> str:
    rails = getattr(topo, "rails", None) or {}
    if not rails:
        raise ValueError(
            "transient noise needs a rail to return ground-referenced noise "
            "currents to; the topology has none")
    return next(iter(rails))


def plan_noise_currents(config: TransientNoise, tgrid: np.ndarray,
                        sources: Sequence[NoiseSource], topo,
                        source_psd: Any, rng: np.random.Generator):
    """Draw every source's currents on the noise grid.

    ``source_psd(source, bin_freqs)`` returns that source's ``(nbins, k, k)``
    PSD. Returns ``(t_noise, [(p, q, waveform), ...], n_fft, dt)``.
    """
    t0, t1 = float(tgrid[0]), float(tgrid[-1])
    span = t1 - t0
    dt = 0.5 / config.fmax
    fmin = config.fmin if config.fmin is not None else 1.0 / span
    if fmin >= config.fmax:
        raise ValueError(
            f"transient noise fmin {fmin:g} Hz must be below fmax {config.fmax:g} Hz")
    n_samples = int(np.ceil(span / dt - 1e-9)) + 1
    n_fft = next_fast_len(max(n_samples, int(np.ceil(1.0 / (fmin * dt)))))
    n_fft += n_fft % 2
    if n_fft > _MAX_FFT:
        raise ValueError(
            f"transient noise needs {n_fft} samples per source (fmax/fmin = "
            f"{config.fmax / fmin:.3g}); raise fmin or lower fmax")
    bins = np.arange(n_fft // 2 + 1) / (n_fft * dt)
    live = (bins >= fmin * (1 - 1e-9)) & (bins <= config.fmax * (1 + 1e-9))
    t_noise = t0 + dt * np.arange(n_samples)

    ground = None
    injections = []
    for src in sources:
        psd = np.zeros((len(bins),) + src.psd.shape[1:], dtype=complex)
        psd[live] = source_psd(src, bins[live])
        if config.scale != 1.0:
            psd *= config.scale
        draws = synthesize(psd, n_fft, dt, rng)[:, :n_samples]
        for k, (p, q) in enumerate(src.ports):
            if p is None and q is None:
                continue
            if p is None or q is None:
                ground = ground or _fixed_node(topo)
            injections.append((src.name, k, p if p is not None else ground,
                               q if q is not None else ground, draws[k]))
    return t_noise, injections, n_fft, dt, fmin


def run_transient_noise(call: dict, transient_fn) -> dict:
    """Run ``transient_fn(**call)`` with transient noise currents added.

    ``call`` holds the original :func:`transient` arguments, including
    ``noise``. Every input waveform is resampled (linearly, as the solver
    itself interpolates) onto the merged time grid.
    """
    call = dict(call)
    config = TransientNoise.coerce(call.pop("noise"))
    if call.get("adaptive"):
        raise ValueError(
            "transient noise needs a fixed time grid: an adaptive step would "
            "skip noise samples and filter the noise (use adaptive=False)")
    tgrid = np.ascontiguousarray(call["tgrid"], dtype=float)
    if tgrid.ndim != 1 or len(tgrid) < 2 or np.any(np.diff(tgrid) <= 0):
        raise ValueError("transient noise needs a strictly increasing tgrid")

    inputs = call.get("inputs")
    if inputs is None:
        inputs = {}
        for key in ("vip", "vin"):
            if call.get(key) is not None:
                inputs[key] = call[key]
    inputs = {key: np.broadcast_to(np.asarray(val, float), tgrid.shape)
              for key, val in inputs.items()}
    call["vip"] = call["vin"] = None

    from .device_factory import resolve_binding

    topo, nf, corner, model_types, device_kwargs, _ = resolve_binding(
        call.get("binding"), topo=call.get("topo"), nf=call.get("nf"),
        corner=call.get("corner"), model_types=call.get("model_types"),
        device_kwargs=call.get("device_kwargs"))
    if topo is None:
        from .topology import AFE_TOPO
        topo = AFE_TOPO

    span = float(tgrid[-1] - tgrid[0])
    fmin = config.fmin if config.fmin is not None else 1.0 / span
    decades = max(np.log10(config.fmax / fmin), 0.5)
    grid = np.logspace(np.log10(fmin), np.log10(config.fmax),
                       int(np.ceil(decades * config.points_per_decade)) + 1)
    # The noise sources must sit at the point the transient starts from: the
    # DC solution with every waveform-driven source held at its t0 sample.
    # Waveform-valued vsources only resolve against transient inputs, so the
    # DC solve sees a copy of the topology with those sources pinned.
    bias0 = dict(call["bias"])
    for node, key in (call.get("node_inputs") or {}).items():
        ref = (getattr(topo, "rails", None) or {}).get(node)
        if isinstance(ref, str) and key in inputs:
            bias0[ref] = float(inputs[key][0])
    topo0 = topo
    if any(isinstance(value, str) and value in inputs
           for _name, _p, _q, value in getattr(topo, "vsources", ())):
        topo0 = copy.copy(topo)
        topo0.vsources = [
            (name, p, q, float(inputs[value][0])
             if isinstance(value, str) and value in inputs else value)
            for name, p, q, value in topo.vsources]
    x0_guess = None
    if call.get("V0") is not None:
        V0 = np.asarray(call["V0"], dtype=float)
        x0_guess = V0[:len(topo.solved)]
    found = noise_sources(call["sizes"], bias0, grid, corner=corner,
                          x0_guess=x0_guess, topo=topo0, nf=nf,
                          model_types=model_types, device_kwargs=device_kwargs)
    if found is None:
        raise RuntimeError("transient noise: DC operating point did not converge")
    sources = list(found["sources"])
    if config.sources is not None:
        names = {src.name for src in sources}
        missing = sorted(set(config.sources) - names)
        if missing:
            raise ValueError(
                f"transient noise sources {missing} are not noise sources of "
                f"this circuit; available: {sorted(names)}")
        sources = [src for src in sources if src.name in set(config.sources)]

    seed = config.seed
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 63))
    rng = np.random.default_rng(seed)

    def source_psd(src, freqs):
        return _interp_log(grid, src.psd, freqs)

    t_noise, injections, n_fft, dt, fmin = plan_noise_currents(
        config, tgrid, sources, topo, source_psd, rng)

    merged = _merged_grid(tgrid, t_noise, dt)
    new_inputs = {key: np.interp(merged, tgrid, val) for key, val in inputs.items()}
    current_inputs = list(call.get("current_inputs") or ())
    currents = {}
    for name, k, p, q, wave in injections:
        key = f"_tnoise_{name}_{k}"
        while key in new_inputs:
            key += "_"
        new_inputs[key] = np.interp(merged, t_noise, wave)
        current_inputs.append({"p": p, "q": q, "input": key})
        currents[key] = {"source": name, "port": k, "p": p, "q": q}

    edge_mask = call.get("edge_mask")
    if edge_mask is not None:
        edge_mask = np.asarray(edge_mask, dtype=bool)
        if len(edge_mask) != len(tgrid):
            raise ValueError("edge_mask length must match tgrid")
        call["edge_mask"] = np.isin(merged, tgrid[edge_mask])

    call.update(tgrid=merged, inputs=new_inputs, current_inputs=current_inputs)
    result = transient_fn(**call)
    # The transient solves its own start point; report how far it is from the
    # point the noise PSDs were evaluated at, and flag a real disagreement.
    nodes = result.get("nodes") or {}
    mismatch = max((abs(float(np.asarray(nodes[name])[0]) - float(found["dc"][name]))
                    for name in topo.solved
                    if name in nodes and name in found["dc"]), default=0.0)
    if mismatch > 1e-3:
        diagnostics.note(
            "transient_noise.op_mismatch", level=logging.WARNING,
            detail=(f"transient starts {mismatch*1e3:.3g} mV from the DC point "
                    "the noise sources were evaluated at; noise PSDs may be "
                    "off (pass V0, or check the t0 input values)"))
    info = {
        "fmax": config.fmax, "fmin": float(fmin), "seed": seed,
        "scale": config.scale, "dt": dt, "n_fft": int(n_fft),
        "n_samples": int(len(t_noise)),
        "sources": [src.name for src in sources],
        "injections": currents,
        "dc_op": found["dc"],
        "op_mismatch_V": mismatch,
    }
    if config.return_currents:
        info["t"] = t_noise
        info["currents"] = {key: np.interp(t_noise, merged, new_inputs[key])
                            for key in currents}
    result["noise"] = info
    return result
