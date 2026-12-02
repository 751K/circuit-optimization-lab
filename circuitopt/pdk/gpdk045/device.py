"""Cadence GPDK045 registration of the shared native BSIM4 device wrapper."""
from __future__ import annotations

from typing import Any

from ...circuit.device_model import register_pdk
from ...compact_models.bsim4 import NativeBsim4Backend
from .. import compiled as _compiled
from ..native_device import NativeBsim4Fet


_BACKEND = NativeBsim4Backend()


class _Gpdk045NativeFet(NativeBsim4Fet):
    """One GPDK045 MOS evaluated by the in-process BSIM4 backend.

    ``W``/``L`` are drawn sizes in micrometres. ``mismatch`` is the pair of
    standard-normal draws the deck calls ``misa1``/``misa2`` (Pelgrom-scaled
    inside the wrapper); ``process`` maps the deck's global ``random1`` ...
    ``random24`` draws and applies only with ``corner="mc"``. ``layout``
    picks the instance diffusion geometry: ``"virtuoso"`` (default) netlists
    what the Virtuoso CDF does, ``"wrapper"`` keeps the deck's defaults.
    """

    PDK = "gpdk045"
    BINDING_PDK = "gpdk045"
    LABEL = "GPDK045"
    DEFAULT_W = 1.0
    DEFAULT_L = 0.045
    DEFAULT_CORNER = "tt"
    _BACKEND = _BACKEND

    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        mismatch = parameters.pop("mismatch", (0.0, 0.0))
        process = parameters.pop("process", None)
        layout = parameters.pop("layout", "virtuoso")
        instance = parameters.pop("instance", None)
        self._reject_unsupported(parameters)
        return {
            "mismatch": (float(mismatch[0]), float(mismatch[1])),
            "process": None if process is None else {
                str(name): float(value) for name, value in process.items()},
            "layout": layout,
            "instance": instance,
        }

    def _check_binding_model(self, model: str) -> None:
        if _compiled.normalize_model(self.PDK, model)[1] != self.POLARITY:
            raise ValueError(
                f"GPDK045 model {model!r} is not a {self.POLARITY} device")


class Gpdk045NativeNfet(_Gpdk045NativeFet):
    POLARITY = "nmos"
    TYPE = 1


class Gpdk045NativePfet(_Gpdk045NativeFet):
    POLARITY = "pmos"
    TYPE = -1


def _registry() -> dict[str, type]:
    """One key per bindable name: short (``nmos_lvt``), Virtuoso cell
    (``nmos1v_lvt``) and Spectre wrapper (``g45n1lvt``) all resolve to the same
    flavour, so an imported netlist keeps the threshold flavour it used."""
    return {
        name: (Gpdk045NativeNfet
               if _compiled.normalize_model("gpdk045", name)[1] == "nmos"
               else Gpdk045NativePfet)
        for name in _compiled.constants("gpdk045")["supported_models"]
    }


register_pdk("gpdk045", _registry(), default=False)
