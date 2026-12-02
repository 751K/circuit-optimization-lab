"""SKY130 registration of the shared native BSIM4 device wrapper."""
from __future__ import annotations

from typing import Any

from ...circuit.device_model import register_pdk
from ...compact_models.bsim4 import NativeBsim4Backend
from ..native_device import NativeBsim4Fet


_BACKEND = NativeBsim4Backend()


class _Sky130NativeFet(NativeBsim4Fet):
    """SKY130 1.8 V MOS from a flat per-geometry card. Extra keywords:
    ``mismatch``/``delvto`` (threshold shift, volts), ``extract_w`` (the card
    is binned on this width, the instance keeps ``W``; class default
    ``EXTRACT_W``), and BSIM4 instance parameters passed through."""

    PDK = "sky130"
    BINDING_PDK = "sky130"
    LABEL = "SKY130"
    DEFAULT_W = 1.0
    DEFAULT_L = 0.15
    DEFAULT_CORNER = "tt"
    NORMALIZE_CORNER = True
    DEFAULT_SECTION = "inherit"
    EXTRACT_W: float | None = None
    _BACKEND = _BACKEND

    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        mismatch_v = self._pop_delvto(parameters)
        self.extract_w = parameters.pop("extract_w", None)
        reference_width = (
            self.extract_w if self.extract_w is not None else self.EXTRACT_W)
        instance_parameters = dict(parameters)
        parameters.clear()
        return {
            "mismatch_v": mismatch_v,
            "reference_width_um": (
                None if reference_width is None else float(reference_width)),
            "instance_parameters": instance_parameters,
        }


class Sky130Nfet(_Sky130NativeFet):
    POLARITY = "nmos"
    TYPE = 1


class Sky130Pfet(_Sky130NativeFet):
    POLARITY = "pmos"
    TYPE = -1


register_pdk(
    "sky130",
    {"nmos": Sky130Nfet, "pmos": Sky130Pfet},
    default=False,
)
