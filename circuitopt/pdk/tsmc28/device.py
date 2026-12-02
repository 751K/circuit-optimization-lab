"""TSMC28HPC+ core-MOS registration of the shared native BSIM4 device wrapper."""
from __future__ import annotations

from typing import Any

from ...circuit.device_model import register_pdk
from ...compact_models.bsim4 import NativeBsim4Backend
from ..native_device import NativeBsim4Fet


_BACKEND = NativeBsim4Backend()


class _Tsmc28NativeCoreFet(NativeBsim4Fet):
    """TSMC28HPC+ ``nch_mac``/``pch_mac`` core MOS. Extra keywords:
    ``mismatch``/``delvto`` (the macro's ``_delvto`` shift, volts),
    ``instance`` (explicit macro instance overrides) and ``layout``
    (``virtuoso`` CDF diffusion geometry, or the deck's ``macro`` defaults)."""

    PDK = "tsmc28"
    BINDING_PDK = "tsmc28hpcp"
    LABEL = "TSMC28"
    DEFAULT_W = 1.0
    DEFAULT_L = 0.03
    DEFAULT_CORNER = "tt"
    _BACKEND = _BACKEND

    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        mismatch_v = self._pop_delvto(parameters)
        instance = parameters.pop("instance", None)
        layout = parameters.pop("layout", "virtuoso")
        self._reject_unsupported(parameters)
        return {"mismatch_v": mismatch_v, "instance": instance, "layout": layout}

    def _after_card(self) -> None:
        # What the compiled campaign needs to rebuild this card at another geometry.
        self.macro_layout = self.card.layout
        self.macro_instance = self.card.instance_overrides


class Tsmc28NativeNfet(_Tsmc28NativeCoreFet):
    POLARITY = "nmos"
    TYPE = 1


class Tsmc28NativePfet(_Tsmc28NativeCoreFet):
    POLARITY = "pmos"
    TYPE = -1


register_pdk(
    "tsmc28hpcp",
    {"nmos": Tsmc28NativeNfet, "pmos": Tsmc28NativePfet},
    default=False,
)
