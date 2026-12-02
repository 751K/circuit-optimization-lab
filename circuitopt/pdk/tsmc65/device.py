"""TSMC65N registration of the shared native BSIM4 device wrapper."""
from __future__ import annotations

from typing import Any, Mapping

from ...circuit.device_model import register_pdk
from ...compact_models.bsim4 import NativeBsim4Backend
from .. import compiled as _compiled
from ..errors import Tsmc65ModelError
from ..native_device import NativeBsim4Fet


_BACKEND = NativeBsim4Backend()


def _normalize_voltage(voltage) -> str:
    import circuitopt_core

    return _compiled.call(Tsmc65ModelError,
                          circuitopt_core.pdk_tsmc65_normalize_voltage, str(voltage))


class _Tsmc65NativeCoreFet(NativeBsim4Fet):
    """TSMC65N core/IO MOS through the foundry ``*_mac`` macros. Extra
    keywords: ``mismatch``/``delvto`` (the macro's ``_delvto`` shift, volts)
    and ``voltage`` (the ``2.5V``/``3.3V`` deck family)."""

    PDK = "tsmc65"
    BINDING_PDK = "tsmc65n"
    LABEL = "TSMC65"
    DEFAULT_W = 1.0
    DEFAULT_L = 0.06
    DEFAULT_CORNER = "tt"
    _BACKEND = _BACKEND

    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        voltage = parameters.pop("voltage", "2.5V")
        mismatch_v = self._pop_delvto(parameters)
        self._reject_unsupported(parameters)
        return {"mismatch_v": mismatch_v, "voltage": voltage}

    def _resolve_extras(self, extras: dict[str, Any]) -> dict[str, Any]:
        self.voltage = _normalize_voltage(extras["voltage"])
        return {**extras, "voltage": self.voltage}

    def _compiled_pdk(self, extras: Mapping[str, Any]):
        return _compiled.compiled_pdk(self.PDK, voltage=extras["voltage"])


class Tsmc65NativeNfet(_Tsmc65NativeCoreFet):
    POLARITY = "nmos"
    TYPE = 1


class Tsmc65NativePfet(_Tsmc65NativeCoreFet):
    POLARITY = "pmos"
    TYPE = -1


def _registry() -> dict[str, type]:
    """Registry keys for every model name a circuit may bind.

    A netlist imported from Cadence names the foundry model it actually used
    (``nch_hvt``), not a polarity, and binding that to plain ``nmos`` would
    silently simulate a standard-Vt device in its place — an error worth tens of
    millivolts of Vt in a comparator.  So every flavour gets its own key; the
    class is chosen by the polarity the model resolves to, and the key travels
    on as the binding model.
    """
    devices: dict[str, type] = {
        "nmos": Tsmc65NativeNfet,
        "pmos": Tsmc65NativePfet,
    }
    for name in _compiled.constants("tsmc65")["supported_models"]:
        if name in devices:
            continue
        devices[name] = (
            Tsmc65NativeNfet if _compiled.normalize_model("tsmc65", name)[1] == "nmos"
            else Tsmc65NativePfet)
    return devices


register_pdk("tsmc65n", _registry(), default=False)
