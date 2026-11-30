"""Evaluate one transistor at many bias points in one call.

This is the device interface to use whenever more than a handful of points are
needed -- a trajectory, a sweep, a lookup table. ``device.evaluate_batch(vs, vd,
vg)`` (or :func:`evaluate_batch`) returns stacked four-terminal arrays in the
terminal order ``(drain, gate, source, bulk)`` with the bulk at ``device.vb``:

* ``currents`` (N, 4) -- positive leaving each terminal;
* ``conductance`` (N, 4, 4) -- ``dI_i/dV_j``;
* ``charges`` (N, 4) and ``capacitance`` (N, 4, 4) -- ``dQ_i/dV_j``;
* with ``noise_frequency``: ``noise_white`` / ``noise_flicker`` (N, 4, 4,
  complex) terminal-current cross-spectral densities [A^2/Hz] at that frequency.

Native BSIM4 devices (TSMC28/65, SKY130, GPDK045, FreePDK45 native bindings)
go through the compiled batch ABI: one call carries ``copies x 16`` bias points
(default 256), so a point costs ~2-4 us instead of ~30-45 us through the
single-point methods (``get_terminal_linearization`` etc.), and noise adds ~1 us.
Results equal the single-point path to round-off. Repeated bias points are
evaluated once, so a caller that rounds its trajectory also gets
de-duplication.

Other backends with a four-terminal interface (``HAS_TERMINAL_LINEARIZATION``)
fall back to looping over their single-point methods; a backend without one
raises :class:`TypeError`.

One caveat inherited from BSIM4: at exactly ``Vds = 0`` the source/drain
orientation is ambiguous and a reused handle keeps the previous one, so the
single-point path's capacitance there depends on evaluation history. The batch
path evaluates each point on a handle whose history is a strided subsequence of
the input; both are valid linearizations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._device_batch import open_orbit_batch

#: Copies of one device per sample row; 16 rows x 16 copies = 256 points per call.
BATCH_COPIES = 16


@dataclass(frozen=True)
class DeviceBatch:
    """Stacked four-terminal evaluation of one device at N bias points."""

    currents: np.ndarray
    conductance: np.ndarray
    charges: np.ndarray
    capacitance: np.ndarray
    noise_white: np.ndarray | None = None
    noise_flicker: np.ndarray | None = None
    noise_frequency: float | None = None

    def __len__(self) -> int:
        return len(self.currents)


def _bias_arrays(vs, vd, vg):
    vs, vd, vg = np.broadcast_arrays(*(np.asarray(x, dtype=float).ravel() for x in (vs, vd, vg)))
    bias = np.ascontiguousarray(np.stack([vs, vd, vg], axis=1))
    if not np.all(np.isfinite(bias)):
        raise ValueError("bias values must be finite")
    return bias


def has_native_batch(device) -> bool:
    """True when ``device`` runs batched in compiled code (native BSIM4)."""
    return callable(getattr(device, "create_native_solver_handle", None))


def _native(device, unique, noise_frequency, copies):
    count = len(unique)
    copies = max(1, min(int(copies), count))
    batch = open_orbit_batch([device] * copies, n_samples=-(-count // copies))
    if batch is None:
        return None
    out = {k: np.empty(shape) for k, shape in (
        ("currents", (count, 4)), ("conductance", (count, 4, 4)),
        ("charges", (count, 4)), ("capacitance", (count, 4, 4)))}
    if noise_frequency is not None:
        out["noise_white"] = np.empty((count, 4, 4), complex)
        out["noise_flicker"] = np.empty((count, 4, 4), complex)
        freq = np.array([float(noise_frequency)])
    width = len(batch)
    with batch:
        for start in range(0, count, width):
            stop = min(start + width, count)
            n = stop - start
            block = unique[start:stop]
            pad = (-n) % copies                 # the batch takes whole sample rows
            if pad:
                block = np.vstack([block, np.repeat(block[-1:], pad, axis=0)])
            i, g, q, c = batch.evaluate(block[:, 0], block[:, 1], block[:, 2])
            out["currents"][start:stop] = i[:n]
            out["conductance"][start:stop] = g[:n]
            out["charges"][start:stop] = q[:n]
            out["capacitance"][start:stop] = c[:n]
            if noise_frequency is not None:
                _, white, flicker = batch.noise(freq)
                out["noise_white"][start:stop] = white[:n, 0]
                out["noise_flicker"][start:stop] = flicker[:n, 0]
    return out


def _scalar(device, unique, noise_frequency):
    if not getattr(device, "HAS_TERMINAL_LINEARIZATION", False):
        raise TypeError(
            f"{type(device).__name__} has no four-terminal interface "
            "(HAS_TERMINAL_LINEARIZATION is False); evaluate_batch cannot run on it")
    if noise_frequency is not None and not getattr(device, "HAS_TERMINAL_NOISE", False):
        raise TypeError(f"{type(device).__name__} has no terminal noise model")
    count = len(unique)
    out = {"currents": np.empty((count, 4)), "conductance": np.empty((count, 4, 4)),
           "charges": np.full((count, 4), np.nan), "capacitance": np.empty((count, 4, 4))}
    if noise_frequency is not None:
        out["noise_white"] = np.empty((count, 4, 4), complex)
        out["noise_flicker"] = np.empty((count, 4, 4), complex)
    charges = getattr(device, "get_terminal_charges", None)
    for k, (s, d, g) in enumerate(unique.tolist()):
        out["currents"][k] = device.get_terminal_currents(s, d, g)
        out["conductance"][k], out["capacitance"][k] = device.get_terminal_linearization(s, d, g)
        if charges is not None:
            out["charges"][k] = charges(s, d, g)
        if noise_frequency is not None:
            comp = device.get_terminal_noise(s, d, g, float(noise_frequency)).components
            out["noise_white"][k] = comp["white"]
            out["noise_flicker"][k] = comp["flicker"]
    return out


def _dedupe(bias):
    """Unique bias rows and the map back. Consecutive repeats (a settled
    trajectory) are collapsed in O(N) first, so the sort only sees the rest."""
    change = np.ones(len(bias), dtype=bool)
    change[1:] = np.any(bias[1:] != bias[:-1], axis=1)
    runs = bias[change]
    run_of = np.cumsum(change) - 1
    unique, inverse = np.unique(runs, axis=0, return_inverse=True)
    return unique, np.ravel(inverse)[run_of]


def evaluate_batch(device, vs, vd, vg, *, noise_frequency: float | None = None,
                   copies: int = BATCH_COPIES) -> DeviceBatch:
    """Evaluate ``device`` at every ``(vs[k], vd[k], vg[k])``; see the module doc.

    ``vs``/``vd``/``vg`` broadcast against each other (a scalar source is fine).
    """
    bias = _bias_arrays(vs, vd, vg)
    if noise_frequency is not None and not (np.isfinite(noise_frequency) and noise_frequency > 0):
        raise ValueError("noise_frequency must be positive and finite")
    if len(bias) == 0:
        empty = {"currents": np.empty((0, 4)), "conductance": np.empty((0, 4, 4)),
                 "charges": np.empty((0, 4)), "capacitance": np.empty((0, 4, 4))}
        return DeviceBatch(**empty, noise_frequency=noise_frequency)
    unique, inverse = _dedupe(bias)
    out = _native(device, unique, noise_frequency, copies)
    if out is None:
        out = _scalar(device, unique, noise_frequency)
    fields = {k: v[inverse] for k, v in out.items()}
    return DeviceBatch(**fields, noise_frequency=noise_frequency)
