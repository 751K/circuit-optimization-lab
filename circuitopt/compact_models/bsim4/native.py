"""In-process Berkeley BSIM4.5 numerical backend.

The vendored compact-model equations are compiled into the ``circuitopt_core``
extension (the ``co-bsim4`` crate builds them at wheel-build time); this module
binds that already-compiled library through a small four-terminal C ABI. It
does not link libngspice, invoke an external circuit simulator, or compile
anything at runtime (the v1.x cc/ctypes runtime-compile path was removed in
v2.0.0). CircuitOpt owns parameter loading, internal-node reduction, and all
circuit-level analyses.
"""
from __future__ import annotations

import ctypes as C
import os
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np

from .abi import (
    Bsim4Bias,
    Bsim4Evaluation,
    Bsim4InstanceCard,
    Bsim4ModelCard,
    Bsim4Noise,
)


class Bsim4NativeError(RuntimeError):
    """The native BSIM4 kernel could not be built, configured, or evaluated."""


_STATUS = {
    1: "internal panic or singular compact-model matrix",
    7: "unknown or unsupported BSIM4 parameter",
    8: "native compact-model allocation failed",
    10: "requested BSIM4 topology is outside the native core-MOS scope",
    13: "parameters cannot be changed after BSIM4 setup",
}
_ABI_VERSION = 2
_EVAL_VP_T = C.CFUNCTYPE(
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
)
_build_lock = threading.RLock()
_rust_library = None


def _bind_abi(library) -> None:
    """Bind the four-terminal BSIM4 C ABI onto a loaded ``ctypes`` library.

    The compiled ``circuitopt_core`` cdylib exports the ABI. This does not
    affect numerical results — it only declares the argument/return
    marshalling and installs the runtime function pointer.
    """
    double_pointer = C.POINTER(C.c_double)
    library.co_bsim4_create.argtypes = (C.c_int, C.c_double)
    library.co_bsim4_create.restype = C.c_void_p
    library.co_bsim4_destroy.argtypes = (C.c_void_p,)
    library.co_bsim4_destroy.restype = None
    library.co_bsim4_set_model.argtypes = (
        C.c_void_p,
        C.c_char_p,
        C.c_double,
    )
    library.co_bsim4_set_model.restype = C.c_int
    library.co_bsim4_set_instance.argtypes = (
        C.c_void_p,
        C.c_char_p,
        C.c_double,
    )
    library.co_bsim4_set_instance.restype = C.c_int
    library.co_bsim4_set_card.argtypes = (
        C.c_void_p,
        C.POINTER(C.c_char_p),
        double_pointer,
        C.c_size_t,
        C.c_int,
        C.POINTER(C.c_size_t),
    )
    library.co_bsim4_set_card.restype = C.c_int
    library.co_bsim4_setup.argtypes = (C.c_void_p,)
    library.co_bsim4_setup.restype = C.c_int
    library.co_bsim4_dc.argtypes = (
        C.c_void_p,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
    )
    library.co_bsim4_dc.restype = C.c_int
    library.co_bsim4_eval.argtypes = library.co_bsim4_dc.argtypes
    library.co_bsim4_eval.restype = C.c_int
    library.co_bsim4_eval_vp.argtypes = (C.c_void_p,) * 6
    library.co_bsim4_eval_vp.restype = C.c_int
    library.co_bsim4_eval_batch.argtypes = (
        C.POINTER(C.c_void_p),
        C.c_size_t,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
        C.POINTER(C.c_int),
    )
    library.co_bsim4_eval_batch.restype = C.c_int
    library.co_bsim4_noise.argtypes = (
        C.c_void_p,
        C.c_double,
        double_pointer,
        double_pointer,
        double_pointer,
        double_pointer,
    )
    library.co_bsim4_noise.restype = C.c_int
    if hasattr(library, "co_bsim4_noise_batch"):
        library.co_bsim4_noise_batch.argtypes = (
            C.POINTER(C.c_void_p),
            C.c_size_t,
            double_pointer,
            C.c_size_t,
            double_pointer,
            double_pointer,
            double_pointer,
            double_pointer,
            C.POINTER(C.c_int),
        )
        library.co_bsim4_noise_batch.restype = C.c_int
    library._co_bsim4_eval_vp = _EVAL_VP_T(
        ("co_bsim4_eval_vp", library))


def _import_circuitopt_core():
    """Import the compiled Rust core. Isolated for testability."""
    import circuitopt_core

    return circuitopt_core


def _rust_extension_path(module) -> str | None:
    """Resolve the on-disk shared object backing ``circuitopt_core``.

    ``maturin develop`` installs an editable *package* whose ``__file__`` is the
    ``__init__.py``; the compiled object is a submodule (``.abi3.so``). A plain
    wheel install exposes the bare extension directly. Handle both, plus a
    directory scan as a last resort.
    """
    suffixes = (".so", ".dylib", ".pyd")
    direct = getattr(module, "__file__", None)
    if direct and direct.endswith(suffixes):
        return direct
    submodule = getattr(module, "circuitopt_core", None)
    submodule_file = getattr(submodule, "__file__", None)
    if submodule_file and submodule_file.endswith(suffixes):
        return submodule_file
    for directory in getattr(module, "__path__", None) or ():
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in names:
            if name.endswith(suffixes):
                return os.path.join(directory, name)
    return None


def _bind_rust_library():
    global _rust_library
    if _rust_library is not None:
        return _rust_library
    with _build_lock:
        if _rust_library is not None:
            return _rust_library
        try:
            module = _import_circuitopt_core()
        except ImportError as exc:
            raise Bsim4NativeError(
                "CIRCUIT_BSIM4_BACKEND=rust requires the compiled circuitopt_core "
                "extension, which is not importable; build it with "
                "`maturin develop --release -m rust/crates/co-py/Cargo.toml`"
            ) from exc
        path = _rust_extension_path(module)
        if not path:
            raise Bsim4NativeError(
                "could not locate the compiled circuitopt_core shared object "
                f"(module {getattr(module, '__file__', module)!r})")
        library = C.CDLL(path)
        library.co_bsim4_abi_version.argtypes = ()
        library.co_bsim4_abi_version.restype = C.c_uint
        abi_version = int(library.co_bsim4_abi_version())
        if abi_version != _ABI_VERSION:
            raise Bsim4NativeError(
                f"rust BSIM4 ABI version {abi_version} != expected {_ABI_VERSION}")
        _bind_abi(library)
        _rust_library = library
    return _rust_library


def _backend_choice() -> str:
    """Validate the backend selector at call time (never baked at import).

    ``rust`` — the compiled ``circuitopt_core`` cdylib — is the only backend in
    v2.0.0. The retired ``cc`` value (v1.x runtime compilation of the vendored
    C with the user's compiler) errors loudly instead of being silently
    remapped, mirroring the engine-switch removals in ``_engine.py``.
    """
    value = os.environ.get("CIRCUIT_BSIM4_BACKEND", "rust").strip().lower()
    if value == "cc":
        raise Bsim4NativeError(
            "CIRCUIT_BSIM4_BACKEND=cc was removed in v2.0.0: the runtime "
            "cc/ctypes build of the vendored BSIM4 sources no longer exists; "
            "rust (the compiled circuitopt_core backend) is the only value")
    if value != "rust":
        raise Bsim4NativeError(
            f"CIRCUIT_BSIM4_BACKEND must be 'rust', got {value!r}")
    return value


def _select_library(backend: str):
    return _bind_rust_library()


def _raise_status(status: int, action: str, parameter: str | None = None) -> None:
    if status == 0:
        return
    detail = _STATUS.get(status, f"native status {status}")
    subject = f" parameter {parameter!r}" if parameter is not None else ""
    raise Bsim4NativeError(f"BSIM4 {action}{subject} failed: {detail}")


def _card_payload(card, attribute: str):
    """Marshal one immutable card into reusable ``ctypes`` arrays.

    A silicon model card carries hundreds of parameters, and one FFI crossing
    per parameter dominated handle construction. The cards are frozen and
    shared by every device that binds them, so the marshalled arrays are built
    once and memoized on the card itself.

    The order is the card's own iteration order, not the sorted one used for
    cache keys. Precedence between overlapping parameters (`k1` over `gamma1`,
    and so on) is resolved later in the vendor's temperature pass rather than in
    the setters, so reordering measured as numerically neutral -- but the card's
    order is what the parameter-at-a-time path used, and reproducing it costs
    nothing.
    """
    payload = getattr(card, attribute, None)
    if payload is None:
        items = tuple(card.parameters.items())
        names = [name.encode("ascii") for name, _ in items]
        payload = (
            (C.c_char_p * len(items))(*names),
            (C.c_double * len(items))(*[value for _, value in items]),
            len(items),
            tuple(name for name, _ in items),
        )
        object.__setattr__(card, attribute, payload)
    return payload


class _NativeDevice:
    def __init__(
        self,
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        temperature_k: float,
        *,
        backend: str = "rust",
    ):
        self._backend = backend
        self._library = _select_library(backend)
        self._pointer = self._library.co_bsim4_create(
            model.polarity, float(temperature_k))
        if not self._pointer:
            raise Bsim4NativeError("BSIM4 native device allocation failed")
        self._lock = threading.RLock()
        try:
            self._apply_card(model, "_native_model_payload", 0, "model setup")
            self._apply_card(
                instance, "_native_instance_payload", 1, "instance setup")
            _raise_status(
                self._library.co_bsim4_setup(self._pointer),
                "temperature/setup",
            )
        except Exception:
            self.close()
            raise

    def _apply_card(self, card, attribute: str, is_instance: int, action: str) -> None:
        names, values, count, order = _card_payload(card, attribute)
        failed = C.c_size_t(0)
        status = self._library.co_bsim4_set_card(
            self._pointer, names, values, count, is_instance, C.byref(failed))
        if status:
            index = failed.value
            parameter = order[index] if index < len(order) else None
            _raise_status(status, action, parameter)

    @property
    def pointer(self) -> int:
        """Process-local opaque handle used by the compiled-solver bridge."""
        if not self._pointer:
            raise Bsim4NativeError("BSIM4 native device is closed")
        return int(self._pointer)

    @property
    def kernel_evaluator(self):
        """Runtime ctypes pointer for the all-``void *`` evaluation ABI."""
        return self._library._co_bsim4_eval_vp

    def close(self) -> None:
        with self._lock:
            pointer = getattr(self, "_pointer", None)
            if pointer:
                # Make closure terminal before entering foreign code. A native
                # teardown exception leaves an unknown handle state, so retrying
                # it would risk either reuse-after-free or a double destroy.
                self._pointer = None
                self._library.co_bsim4_destroy(pointer)

    def __del__(self):  # pragma: no cover - deterministic cache eviction handles normal use
        try:
            self.close()
        except Exception:
            pass

    def evaluate(
        self,
        bias: Bsim4Bias,
        frequency_hz: float | None = None,
    ) -> Bsim4Evaluation:
        terminals = np.ascontiguousarray(bias.terminals, dtype=np.float64)
        currents = np.empty(4, dtype=np.float64)
        conductance = np.empty((4, 4), dtype=np.float64)
        charges = np.empty(4, dtype=np.float64)
        capacitance = np.empty((4, 4), dtype=np.float64)
        op = np.empty(8, dtype=np.float64)
        pointer = C.POINTER(C.c_double)
        with self._lock:
            if not self._pointer:
                raise Bsim4NativeError("BSIM4 native device is closed")
            status = self._library.co_bsim4_eval(
                self._pointer,
                terminals.ctypes.data_as(pointer),
                currents.ctypes.data_as(pointer),
                conductance.ctypes.data_as(pointer),
                charges.ctypes.data_as(pointer),
                capacitance.ctypes.data_as(pointer),
                op.ctypes.data_as(pointer),
            )
            _raise_status(status, "evaluation")
            noise = None
            if frequency_hz is not None:
                if not np.isfinite(frequency_hz) or frequency_hz <= 0:
                    raise Bsim4NativeError(
                        "BSIM4 noise frequency must be positive and finite")
                total_real = np.empty((4, 4), dtype=np.float64)
                total_imag = np.empty((4, 4), dtype=np.float64)
                flicker_real = np.empty((4, 4), dtype=np.float64)
                flicker_imag = np.empty((4, 4), dtype=np.float64)
                status = self._library.co_bsim4_noise(
                    self._pointer,
                    frequency_hz,
                    total_real.ctypes.data_as(pointer),
                    total_imag.ctypes.data_as(pointer),
                    flicker_real.ctypes.data_as(pointer),
                    flicker_imag.ctypes.data_as(pointer),
                )
                _raise_status(status, "noise evaluation")
                noise = Bsim4Noise.from_native(
                    total_real + 1j * total_imag, flicker_real + 1j * flicker_imag)
        _close_terminal_residuals(currents, conductance, charges, capacitance)
        ids, gm, gds, gmb, vth, vdsat, ueff, internal = op.tolist()
        return Bsim4Evaluation.from_native(
            currents, conductance, charges, capacitance,
            {"ids": ids, "gm": gm, "gds": gds, "gmb": gmb, "vth": vth,
             "vdsat": vdsat, "ueff": ueff, "internal_nodes": internal},
            noise=noise,
        )



def _close_terminal_residuals(currents, conductance, charges, capacitance):
    """Close BSIM's abstol/gmin-scale terminal residual at the bulk terminal.

    BSIM's cutoff-state load equations retain a small four-terminal remainder.
    Circuit simulators close it at the reference terminal; do the same before
    the public KCL contract, and fail on a genuinely broken reduction. Scalars
    go through Python floats and each matrix through one column-sum, since this
    runs on every scalar evaluation.
    """
    i = currents.tolist()
    current_error = i[0] + i[1] + i[2] + i[3]
    if abs(current_error) > max(1e-8 * max(map(abs, i), default=0.0), 1e-9):
        raise Bsim4NativeError(
            f"BSIM4 terminal-current reduction failed KCL: sum={current_error:.6g} A")
    currents[3] -= current_error
    q = charges.tolist()
    charge_error = q[0] + q[1] + q[2] + q[3]
    if abs(charge_error) > max(1e-8 * max(map(abs, q), default=0.0), 1e-18):
        raise Bsim4NativeError("BSIM4 terminal-charge reduction failed conservation")
    charges[3] -= charge_error
    for matrix, floor, label in ((conductance, 1e-9, "terminal-conductance reduction failed KCL"),
                                 (capacitance, 1e-18,
                                  "terminal-capacitance reduction failed conservation")):
        error = matrix.sum(axis=0)
        if abs(error).max() > max(1e-8 * abs(matrix).max(), floor):
            raise Bsim4NativeError(f"BSIM4 {label}")
        matrix[3, :] -= error

class _DeviceStore:
    """One namespace of leased native handles."""

    def __init__(self):
        # One immutable card can occur on several MOS instances in the same
        # circuit. Keep a pool of setup-complete mutable handles per card key;
        # ``devices`` remains the global LRU across all pools.
        self.devices: OrderedDict[int, _NativeDevice] = OrderedDict()
        self.device_keys: dict[int, tuple] = {}
        self.device_slots: dict[int, int] = {}
        self.available: dict[tuple, list[int]] = {}
        self.next_slot = 0
        self.active: dict[int, int] = {}
        self.lock = threading.RLock()

    def close(self) -> None:
        with self.lock:
            devices = tuple(self.devices.values())
            self.devices.clear()
            self.device_keys.clear()
            self.device_slots.clear()
            self.available.clear()
            self.active.clear()
        first_error = None
        for device in devices:
            try:
                device.close()
            except Exception as exc:  # pragma: no cover - native destroy is infallible today
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


# Backends live as per-PDK module globals; the isolation scope has to reach all
# of them, including any imported after it was entered.
_BACKENDS: weakref.WeakSet = weakref.WeakSet()
_SCOPE = threading.local()


def _current_scope_token():
    return getattr(_SCOPE, "token", None)


@contextmanager
def isolated_native_device_cache():
    """Lease native handles into a namespace private to the calling thread.

    A handle carries state between calls: a BSIM instance keeps its internal
    drain/source node solution as the next call's warm start and the ``state0``
    voltages the next load limits against. The backend gives overlapping leases
    independent handles, but ordinary sequential leases intentionally reuse an
    idle cached handle and its warm history.

    This stronger scope is for independent units such as signoff points: a unit
    leases from its own namespace, so it cannot inherit history even from a
    previously completed unit. Handles opened here are closed on exit; reuse
    *within* the unit is unaffected.
    """
    token = object()
    previous = _current_scope_token()
    _SCOPE.token = token
    try:
        yield
    finally:
        _SCOPE.token = previous
        for backend in list(_BACKENDS):
            backend._discard_scope(token)


class _NativeDeviceLease:
    """Own one native handle exclusively until the lease is released."""

    def __init__(self, backend, device, cached, store):
        self._backend = backend
        self.device = device
        self._cached = cached
        self._store = store

    def close(self):
        device = self.device
        if device is not None:
            self.device = None
            self._backend._release_device(device, self._cached, self._store)

    def __del__(self):  # pragma: no cover - CPython scope exit is the normal path
        try:
            self.close()
        except Exception:
            pass


class NativeBsim4Backend:
    """Berkeley BSIM4.5 evaluator hosted by CircuitOpt in the current process.

    ``_lock`` is held across a whole lease, including ``_NativeDevice``
    construction, and that breadth is load-bearing rather than lazy. Building a
    handle runs the vendored ``BSIM4v5setup``/``BSIM4v5temp`` path, which the
    Rust host guards only with a *per-device* mutex, so two threads building
    two different handles enter that vendored code concurrently. Narrowing the
    lock to the cache bookkeeping and letting construction run outside it was
    measured on the 45-point TSMC28HPC+ MDAC campaign: 90.0 s and 108.9 s at
    eight workers against 75.0 s and 70.4 s for this code, with an identical
    handle-construction count (838 per PVT point) and identical results, so the
    cost is contention inside the vendored setup path rather than anything the
    cache does. Re-serializing only the construction restored it (55.1 s, 58.4 s,
    63.4 s). If this lock is ever narrowed, the construction still has to be
    serialized against every other construction.
    """

    name = "berkeley-bsim4v5-native"
    version = "4.5.0"
    abi_version = _ABI_VERSION

    def __init__(self, *, cache_size: int | None = None):
        if cache_size is None:
            cache_size = int(os.environ.get("BSIM4_DEVICE_CACHE_SIZE", "128"))
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        self._cache_size = cache_size
        self._shared = _DeviceStore()
        self._scoped: dict[object, _DeviceStore] = {}
        self._lock = threading.RLock()
        self._active_leases = 0
        self._closed = False
        _BACKENDS.add(self)

    def _store(self) -> _DeviceStore:
        """The handle namespace this thread leases from."""
        with self._lock:
            if self._closed:
                raise Bsim4NativeError("BSIM4 native backend is closed")
            token = _current_scope_token()
            if token is None:
                return self._shared
            store = self._scoped.get(token)
            if store is None:
                store = _DeviceStore()
                self._scoped[token] = store
            return store

    def _discard_scope(self, token) -> None:
        with self._lock:
            store = self._scoped.pop(token, None)
        if store is not None:
            store.close()

    @staticmethod
    def _key(
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        temperature_k: float,
        backend: str,
    ) -> tuple:
        return (
            backend,
            model.polarity,
            model.version,
            model._parameter_items,
            instance._parameter_items,
            float(temperature_k),
        )

    def _evict_idle_locked(self, store: _DeviceStore) -> None:
        """Trim the LRU without closing a handle leased by another worker."""
        while len(store.devices) > self._cache_size:
            for slot, device in store.devices.items():
                if store.active.get(id(device), 0) == 0:
                    store.devices.pop(slot)
                    key = store.device_keys.pop(slot)
                    store.device_slots.pop(id(device), None)
                    available = store.available.get(key)
                    if available is not None:
                        try:
                            available.remove(slot)
                        except ValueError:
                            pass
                        if not available:
                            store.available.pop(key, None)
                    device.close()
                    break
            else:
                # All excess entries are in flight. They are trimmed when their
                # leases return instead of invalidating a live native pointer.
                return

    def _lease_device(
        self,
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        temperature_k: float,
        backend: str,
    ) -> tuple[_NativeDevice, bool, _DeviceStore | None]:
        with self._lock:
            if self._closed:
                raise Bsim4NativeError("BSIM4 native backend is closed")
            if self._cache_size == 0:
                device = _NativeDevice(
                    model, instance, temperature_k, backend=backend)
                self._active_leases += 1
                return device, False, None

            key = self._key(model, instance, temperature_k, backend)
            store = self._store()
            with store.lock:
                available = store.available.get(key)
                device = None
                slot = None
                while available:
                    candidate = available.pop()
                    cached = store.devices.get(candidate)
                    if cached is not None and store.active.get(id(cached), 0) == 0:
                        slot = candidate
                        device = cached
                        break
                if available is not None and not available:
                    store.available.pop(key, None)
                if device is not None:
                    store.devices.move_to_end(slot)
                    identity = id(device)
                    store.active[identity] = 1
                    self._evict_idle_locked(store)
                    self._active_leases += 1
                    return device, True, store

                # Every overlapping instance gets its own cached slot. This is
                # essential for circuits where several MOS share one W/L/card:
                # one slot cannot be reused until its whole trajectory returns.
                device = _NativeDevice(
                    model, instance, temperature_k, backend=backend)
                slot = store.next_slot
                store.next_slot += 1
                store.devices[slot] = device
                store.device_keys[slot] = key
                store.device_slots[id(device)] = slot
                store.active[id(device)] = 1
                self._evict_idle_locked(store)
                self._active_leases += 1
                return device, True, store

    def _release_device(
        self,
        device: _NativeDevice,
        cached: bool,
        store: _DeviceStore | None,
    ) -> None:
        with self._lock:
            try:
                if not cached or store is None:
                    device.close()
                    return
                with store.lock:
                    identity = id(device)
                    store.active.pop(identity, None)
                    slot = store.device_slots.get(identity)
                    if slot is not None:
                        key = store.device_keys[slot]
                        store.available.setdefault(key, []).append(slot)
                        store.devices.move_to_end(slot)
                    self._evict_idle_locked(store)
            finally:
                self._active_leases -= 1

    def evaluate(
        self,
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        bias: Bsim4Bias,
        *,
        frequency_hz: float | None = None,
    ) -> Bsim4Evaluation:
        # Backend is chosen per call (CIRCUIT_BSIM4_BACKEND), never at import.
        backend = _backend_choice()
        device, cached, store = self._lease_device(
            model, instance, bias.temperature_k, backend)
        try:
            return device.evaluate(bias, frequency_hz)
        finally:
            self._release_device(device, cached, store)

    def create_device(
        self,
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        temperature_k: float,
    ) -> _NativeDevice:
        """Create an independently owned handle for a compiled solver loop.

        Unlike the ordinary evaluator cache, the caller owns this handle and
        must close it. A dedicated handle avoids sharing mutable BSIM state
        between concurrent transient simulations.
        """
        with self._lock:
            if self._closed:
                raise Bsim4NativeError("BSIM4 native backend is closed")
            return _NativeDevice(
                model, instance, float(temperature_k), backend=_backend_choice())

    def lease_device(
        self,
        model: Bsim4ModelCard,
        instance: Bsim4InstanceCard,
        temperature_k: float,
    ) -> _NativeDeviceLease:
        """Lease an exclusive handle for one whole solver call.

        An idle cached handle is reused when available. If the matching cache
        entry is already leased, the overlapping caller receives a temporary
        independent handle so mutable BSIM history cannot cross trajectories.
        """
        device, cached, store = self._lease_device(
            model, instance, float(temperature_k), _backend_choice())
        return _NativeDeviceLease(self, device, cached, store)

    @staticmethod
    def handle_array(devices):
        """A ctypes ``void*`` array of the handles' pointers, for callers that
        evaluate the same handle set many times (pass it as ``handles=``)."""
        device_list = list(devices)
        return (C.c_void_p * len(device_list))(
            *(C.c_void_p(device.pointer) for device in device_list))

    @staticmethod
    def evaluate_batch(
        devices,
        terminals,
        *,
        handles=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate existing native handles through the stable C batch ABI.

        ``handles`` optionally supplies :meth:`handle_array` of ``devices``
        (or a prefix view of one) so a repeated batch skips rebuilding it.
        """
        device_list = list(devices)
        values = np.ascontiguousarray(terminals, dtype=np.float64)
        count = len(device_list)
        if values.shape != (count, 4):
            raise ValueError(
                f"terminals must have shape ({count}, 4), got {values.shape}")
        if count == 0:
            return (
                np.empty((0, 4)),
                np.empty((0, 4, 4)),
                np.empty((0, 4)),
                np.empty((0, 4, 4)),
            )
        library = device_list[0]._library
        if handles is None:
            if any(device._library is not library for device in device_list):
                raise ValueError("all BSIM4 batch handles must use the same native library")
            handles = NativeBsim4Backend.handle_array(device_list)
        elif len(handles) != count:
            raise ValueError("handles must match devices")
        currents = np.empty((count, 4), dtype=np.float64)
        conductance = np.empty((count, 4, 4), dtype=np.float64)
        charges = np.empty((count, 4), dtype=np.float64)
        capacitance = np.empty((count, 4, 4), dtype=np.float64)
        statuses = np.empty(count, dtype=np.int32)
        pointer = C.POINTER(C.c_double)
        status = library.co_bsim4_eval_batch(
            handles,
            count,
            values.ctypes.data_as(pointer),
            currents.ctypes.data_as(pointer),
            conductance.ctypes.data_as(pointer),
            charges.ctypes.data_as(pointer),
            capacitance.ctypes.data_as(pointer),
            statuses.ctypes.data_as(C.POINTER(C.c_int)),
        )
        if status:
            failed = int(np.flatnonzero(statuses)[0])
            _raise_status(
                int(statuses[failed]), f"batch evaluation at index {failed}")
        return currents, conductance, charges, capacitance

    @staticmethod
    def noise_batch(devices, frequencies, *, handles=None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate terminal-noise matrices for independent biased handles.

        The handles must already have been evaluated at their operating points.
        Rust-backed handles execute one frequency sweep per handle outside the
        GIL and distribute independent handles through Rayon.
        """
        device_list = list(devices)
        values = np.ascontiguousarray(frequencies, dtype=np.float64)
        count = len(device_list)
        if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("frequencies must be a finite positive 1D array")
        if count == 0:
            shape = (0, len(values), 4, 4)
            return np.empty(shape, dtype=complex), np.empty(shape, dtype=complex)
        library = device_list[0]._library
        if handles is None:
            pointers = [device.pointer for device in device_list]
            if len(set(pointers)) != count:
                raise ValueError("BSIM4 noise batch requires independent handles")
            if any(device._library is not library for device in device_list):
                raise ValueError("all BSIM4 noise handles must use the same native library")
            handles = NativeBsim4Backend.handle_array(device_list)
        elif len(handles) != count:
            raise ValueError("handles must match devices")
        shape = (count, len(values), 4, 4)
        total_real = np.empty(shape, dtype=np.float64)
        total_imag = np.empty(shape, dtype=np.float64)
        flicker_real = np.empty(shape, dtype=np.float64)
        flicker_imag = np.empty(shape, dtype=np.float64)
        statuses = np.empty(count, dtype=np.int32)
        pointer = C.POINTER(C.c_double)

        batch = getattr(library, "co_bsim4_noise_batch", None)
        if batch is not None:
            status = batch(
                handles,
                count,
                values.ctypes.data_as(pointer),
                len(values),
                total_real.ctypes.data_as(pointer),
                total_imag.ctypes.data_as(pointer),
                flicker_real.ctypes.data_as(pointer),
                flicker_imag.ctypes.data_as(pointer),
                statuses.ctypes.data_as(C.POINTER(C.c_int)),
            )
            if status:
                failed = int(np.flatnonzero(statuses)[0])
                _raise_status(int(statuses[failed]), f"noise batch at device {failed}")
        else:
            for device_index, device in enumerate(device_list):
                with device._lock:
                    for frequency_index, frequency in enumerate(values):
                        status = library.co_bsim4_noise(
                            device._pointer,
                            float(frequency),
                            total_real[device_index, frequency_index].ctypes.data_as(pointer),
                            total_imag[device_index, frequency_index].ctypes.data_as(pointer),
                            flicker_real[device_index, frequency_index].ctypes.data_as(pointer),
                            flicker_imag[device_index, frequency_index].ctypes.data_as(pointer),
                        )
                        _raise_status(status, "noise evaluation")
        return total_real + 1j * total_imag, flicker_real + 1j * flicker_imag

    def close(self) -> None:
        """Permanently close the backend and release every cached handle."""
        with self._lock:
            if self._closed:
                return
            if self._active_leases:
                raise Bsim4NativeError(
                    "cannot close BSIM4 backend while evaluations are active")
            # Seal the backend before invoking native destructors. If one of
            # those ever raises, callers must not be able to lease from a
            # partially destroyed cache.
            self._closed = True
            stores = (self._shared, *self._scoped.values())
            self._scoped.clear()
            _BACKENDS.discard(self)
        first_error = None
        for store in stores:
            try:
                store.close()
            except Exception as exc:  # pragma: no cover - native destroy is infallible today
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
