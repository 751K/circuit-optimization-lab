"""Evaluate a set of devices over a grid of bias points through the batch ABI.

This is the single batched device-evaluation core. Its input is a device list
and a ``(device, point)`` bias grid; its output is stacked four-terminal
results with that same leading ``(device, point)`` shape. Both four-terminal
batch interfaces are thin layouts over it:

* :func:`circuitopt.circuit.device_batch.evaluate_batch` -- one device at N points,
  laid out as ``copies`` columns of the same device;
* the periodic linearizations (PNoise terminal-noise matrices) -- every
  transistor at each orbit sample.

Driving that through the scalar adapter costs ~73 us per device-point of which
only ~1-3 us is the compact model: the rest is the per-call handle lease, the
six small array allocations, and the dataclass contract validation. The stable
C batch ABI takes one handle per bias, so one call carries a whole block of
points. The batching itself (and its Rayon parallelism) lives in the compiled
backend; this module only lays the grid out into blocks of handles and applies
the scalar adapter's contract -- bulk-terminal KCL closure, finiteness, and the
Hermitian/positive-semidefinite noise checks -- once per block, vectorized.

The batch is opened only when every device can supply an independent native
handle; anything else (OTFT, a backend without the batch entry point) returns
``None`` and the caller keeps its scalar path.

Two solver hot paths still call ``NativeBsim4Backend.evaluate_batch`` directly,
on purpose: the DC solve's terminal-current Newton callback (leased handles that
persist across iterations, currents only) and the DC noise analysis's one-shot
noise matrices (no contract validation, which would cost ~1 ms of a ~1.8 ms
``noise_analysis``).
"""
from __future__ import annotations

import numpy as np

from ..run_contract import NUMERICAL_FAILURES
from .. import diagnostics


def _hermitian_violation(matrices):
    """Max deviation from Hermitian symmetry over a stack of square matrices."""
    return float(np.max(np.abs(
        matrices - np.conjugate(np.swapaxes(matrices, -1, -2)))))


def _gershgorin_psd(matrices):
    """True when every Hermitian part in the stack is provably PSD.

    Gershgorin: each eigenvalue lies within a row radius of some diagonal
    entry, so a non-negative lower disc edge on every row bounds the
    spectrum at >= 0. Terminal-noise matrices are diagonally dominant, so this
    settles the PSD check without an ``eigvalsh`` per matrix; when it cannot,
    the caller falls back to the exact eigenvalue test.
    """
    hermitian = (matrices + np.conjugate(np.swapaxes(matrices, -1, -2))) * 0.5
    diagonal = np.diagonal(hermitian, axis1=-2, axis2=-1)
    radius = np.abs(hermitian).sum(axis=-1) - np.abs(diagonal)
    return bool(np.all(diagonal.real - radius >= 0.0))


def _close_at_reference(values, floor, absolute_tolerance, label):
    """Close BSIM's terminal residual at the bulk terminal, batch-wide.

    BSIM's cutoff-state load equations leave an abstol/gmin-scale remainder in
    the four-terminal sum; the scalar adapter absorbs it into the reference
    terminal before enforcing the public KCL contract, and the batch ABI hands
    back the same unreduced kernel output. This is that reduction, applied to a
    leading device axis: ``values`` is ``(device, 4)`` or ``(device, 4, 4)``,
    summed over the terminal axis. A genuinely broken reduction still raises.
    """
    from ..compact_models.bsim4 import Bsim4NativeError

    error = np.sum(values, axis=1)
    flat = np.abs(values).reshape(len(values), -1)
    scale = np.maximum(flat.max(axis=1) if flat.size else np.zeros(len(values)),
                       floor)
    limit = np.maximum(1e-8 * scale, absolute_tolerance)
    worst = np.abs(error).reshape(len(values), -1).max(axis=1) if len(values) else ()
    if len(values) and bool(np.any(worst > limit)):
        index = int(np.argmax(worst - limit))
        raise Bsim4NativeError(
            f"BSIM4 terminal-{label} reduction failed at batch index {index}: "
            f"residual={float(worst[index]):.6g}")
    values[:, 3] -= error
    return values


#: Orbit samples carried by one compiled-backend call. One sample is only as
#: wide as the circuit's device count, which leaves the backend's Rayon pool
#: with almost nothing to spread; several samples per call give it real width.
#: Measured on the 13-device chopper (evaluate + 2-frequency noise, 768-sample
#: orbit): 1 sample 121.6 ms, 4 samples 45.3 ms, 16 samples 18.8 ms, 48 samples
#: 12.9 ms. Handles cost 41.2 us each to build and are held for the whole orbit,
#: so 16 pays 8.6 ms to save 103 ms while 48 pays 25.7 ms to save only 5.9 ms
#: more.
ORBIT_BATCH_SAMPLES = 16


class NativeOrbitBatch:
    """Native BSIM4 handles for ``samples`` x ``devices``, re-biased per block.

    ``evaluate`` and ``noise`` mirror the scalar adapter's contract, including
    its bulk-terminal reduction and its Hermitian/positive-semidefinite noise
    validation -- checked across the whole block with one vectorized pass
    instead of one dataclass construction per device.

    Each orbit sample owns its own row of handles, so a device's handle sees a
    strided subsequence of the orbit rather than every sample. BSIM4 evaluation
    carries state between calls on one handle, so this changes the answer at the
    level that state is worth: measured at 1e-13 on tsmc28hpcp_chopper, zero on
    sky130_chopper.
    """

    def __init__(self, handles, bulk, devices_per_sample):
        import ctypes

        from ..compact_models.bsim4 import NativeBsim4Backend

        self._handles = list(handles)
        # Built once: every block passes a prefix view of it to the batch ABI.
        self._handle_array = NativeBsim4Backend.handle_array(self._handles)
        self._prefix = lambda count: (ctypes.c_void_p * count).from_address(
            ctypes.addressof(self._handle_array))
        self._stride = int(devices_per_sample)
        self._samples = len(self._handles) // max(self._stride, 1)
        self._bulk = np.asarray(bulk, dtype=float)
        self._terminals = np.empty((len(self._handles), 4), dtype=float)
        self._terminals[:, 3] = np.tile(self._bulk, self._samples)
        self._active = self._stride

    def __len__(self):
        return len(self._handles)

    @property
    def samples_per_call(self):
        """How many orbit samples one :meth:`evaluate` can carry."""
        return self._samples

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        for handle in self._handles:
            handle.close()
        self._handles = []

    def evaluate(self, vs, vd, vg):
        """Bias one block of samples; return (currents, conductance, charges, caps).

        ``vs``/``vd``/``vg`` are ``(block, devices)`` or a single sample's
        ``(devices,)``; ``block`` may be shorter than :attr:`samples_per_call`
        for the orbit's last, partial block. The returned arrays are
        ``(block * devices, ...)`` and carry the same bulk-terminal reduction
        the scalar adapter applies, so they are interchangeable with
        ``get_terminal_currents`` / ``get_terminal_linearization``.
        """
        from ..compact_models.bsim4 import Bsim4NativeError, NativeBsim4Backend

        flat_d = np.ravel(vd)
        count = flat_d.size
        if count > len(self._handles) or count % self._stride:
            raise ValueError(
                f"orbit batch takes whole samples of {self._stride} devices, "
                f"up to {self._samples}; got {count} values")
        self._active = count
        terminals = self._terminals[:count]
        terminals[:, 0] = flat_d
        terminals[:, 1] = np.ravel(vg)
        terminals[:, 2] = np.ravel(vs)
        currents, conductance, charges, capacitance = (
            NativeBsim4Backend.evaluate_batch(self._handles[:count], terminals,
                                              handles=self._prefix(count)))
        for block in (currents, conductance, charges, capacitance):
            if not np.all(np.isfinite(block)):
                raise Bsim4NativeError(
                    "BSIM4 batch evaluation contains non-finite values")
        _close_at_reference(currents, 1e-18, 1e-9, "current")
        _close_at_reference(conductance, 1e-18, 1e-9, "conductance")
        _close_at_reference(charges, 1e-24, 1e-18, "charge")
        _close_at_reference(capacitance, 1e-24, 1e-18, "capacitance")
        return currents, conductance, charges, capacitance

    def evaluate_grid(self, vs, vd, vg, frequencies=None):
        """Evaluate a ``(device, point)`` bias grid; the batching core.

        ``vs``/``vd``/``vg`` broadcast to ``(devices, points)`` with
        ``devices`` equal to the device set this batch was opened over and any
        number of points. Points are carried :attr:`samples_per_call` at a
        time, so the handle in row ``r`` sees points ``r, r + width, ...`` of
        its device -- the same strided history whatever the caller.

        Returns a dict of ``currents (D, P, 4)``, ``conductance (D, P, 4, 4)``,
        ``charges (D, P, 4)``, ``capacitance (D, P, 4, 4)`` and, with
        ``frequencies`` (length F), ``noise_total``/``noise_white``/
        ``noise_flicker`` ``(D, P, F, 4, 4)``. The arrays are views over
        point-major storage (the ABI's own layout).
        """
        vs, vd, vg = np.broadcast_arrays(*(
            np.asarray(x, dtype=float) for x in (vs, vd, vg)))
        devices = self._stride
        if vs.ndim != 2 or vs.shape[0] != devices:
            raise ValueError(
                f"bias grid must be ({devices}, points); got {vs.shape}")
        points = vs.shape[1]
        out = {"currents": np.empty((points, devices, 4)),
               "conductance": np.empty((points, devices, 4, 4)),
               "charges": np.empty((points, devices, 4)),
               "capacitance": np.empty((points, devices, 4, 4))}
        if frequencies is not None:
            frequencies = np.asarray(frequencies, dtype=float)
            shape = (points, devices, len(frequencies), 4, 4)
            for key in ("noise_total", "noise_white", "noise_flicker"):
                out[key] = np.empty(shape, dtype=complex)
        width = max(self._samples, 1)
        for start in range(0, points, width):
            stop = min(start + width, points)
            block = stop - start
            window = slice(start, stop)
            results = self.evaluate(vs[:, window].T, vd[:, window].T,
                                    vg[:, window].T)
            for key, values in zip(
                    ("currents", "conductance", "charges", "capacitance"),
                    results):
                out[key][window] = values.reshape(block, devices,
                                                  *values.shape[1:])
            if frequencies is not None:
                for key, values in zip(
                        ("noise_total", "noise_white", "noise_flicker"),
                        self.noise(frequencies)):
                    out[key][window] = values.reshape(block, devices,
                                                      *values.shape[1:])
        return {key: np.swapaxes(values, 0, 1) for key, values in out.items()}

    def noise(self, frequencies):
        """Terminal-noise (total, white, flicker) for the last biased block.

        Shapes are ``(block * devices, frequency, 4, 4)``, matching the block
        the preceding :meth:`evaluate` biased.
        """
        from ..compact_models.bsim4 import Bsim4ValidationError, NativeBsim4Backend

        total, flicker = NativeBsim4Backend.noise_batch(
            self._handles[:self._active], np.asarray(frequencies, dtype=float),
            handles=self._prefix(self._active))
        white = total - flicker
        if not (np.all(np.isfinite(total)) and np.all(np.isfinite(flicker))):
            raise Bsim4ValidationError("noise matrix contains non-finite values")
        for label, matrices in (("noise", total), ("white", white),
                                ("flicker", flicker)):
            if _hermitian_violation(matrices) > 1e-8 * max(
                    float(np.max(np.abs(matrices))), 1e-30):
                raise Bsim4ValidationError(f"{label} matrix must be Hermitian")
        if not _gershgorin_psd(total):
            eigenvalues = np.linalg.eigvalsh(
                (total + np.conjugate(np.swapaxes(total, -1, -2))) * 0.5)
            if float(np.min(eigenvalues)) < -1e-8 * max(
                    float(np.max(np.abs(eigenvalues))), 1e-30):
                raise Bsim4ValidationError(
                    "noise matrix must be positive semidefinite")
        return total, white, flicker


def open_orbit_batch(devices, n_samples=ORBIT_BATCH_SAMPLES):
    """Open a :class:`NativeOrbitBatch` over ``devices``, or ``None``.

    ``None`` means at least one device has no independent native handle to
    offer, so the caller must keep evaluating that set one device at a time.

    ``n_samples`` is how many orbit samples the caller has to walk, NOT the
    batch width: the width is ``min(n_samples, ORBIT_BATCH_SAMPLES)``, because
    each sample in the block costs one handle per device and a whole orbit's
    worth would cost far more to build than the batching saves.
    """
    devices = list(devices)
    if not devices:
        return None
    if any(dev is None or not callable(
            getattr(dev, "create_native_solver_handle", None))
            for dev in devices):
        return None
    samples_per_call = max(1, min(int(n_samples), ORBIT_BATCH_SAMPLES))
    handles = []
    try:
        for _ in range(samples_per_call):
            for dev in devices:
                handles.append(dev.create_native_solver_handle())
        return NativeOrbitBatch(
            handles, [float(getattr(dev, "vb", 0.0)) for dev in devices],
            len(devices))
    except NUMERICAL_FAILURES as exc:
        for handle in handles:
            handle.close()
        diagnostics.note(
            "model.orbit_batch_unavailable", exc,
            detail="native BSIM4 orbit batch unavailable; using scalar evaluation",
        )
        return None


def evaluate_devices(devices, vs, vd, vg, *, frequencies=None):
    """Open, evaluate and close a batch over a ``(device, point)`` grid.

    ``devices`` is the device list (repeats allowed: each entry gets its own
    handles), ``vs``/``vd``/``vg`` broadcast to ``(len(devices), points)``.
    Returns :meth:`NativeOrbitBatch.evaluate_grid`'s dict, or ``None`` when the
    set has no native batch (see :func:`open_orbit_batch`). Evaluation errors
    propagate: whether they mean "fall back" or "fail" is the caller's rule.
    """
    devices = list(devices)
    grid = np.broadcast_shapes(*(np.shape(x) for x in (vs, vd, vg)))
    batch = open_orbit_batch(devices, n_samples=grid[-1] if grid else 1)
    if batch is None:
        return None
    with batch:
        return batch.evaluate_grid(vs, vd, vg, frequencies)
