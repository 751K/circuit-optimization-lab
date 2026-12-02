"""FreePDK45 registration of the shared native BSIM4 device wrapper."""
from __future__ import annotations

from typing import Any

from ...circuit.device_model import register_pdk
from ...compact_models.bsim4 import NativeBsim4Backend
from ..native_device import NativeBsim4Fet


_BACKEND = NativeBsim4Backend()


class _Fp45NativeFet(NativeBsim4Fet):
    """FreePDK45 VTG/VTL MOS. Extra keywords: ``mismatch``/``delvto`` (a
    ``delvto`` threshold shift, volts), ``extract_w`` (accepted, unused), and
    any BSIM4 instance parameter passed through to the card."""

    PDK = "freepdk45"
    BINDING_PDK = "freepdk45"
    LABEL = "FreePDK45"
    DEFAULT_W = 0.09
    DEFAULT_L = 0.05
    DEFAULT_CORNER = "nom"
    NORMALIZE_CORNER = True
    DEFAULT_SECTION = "inherit"
    _BACKEND = _BACKEND

    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        mismatch_v = self._pop_delvto(parameters)
        self.extract_w = parameters.pop("extract_w", None)
        instance_parameters = dict(parameters)
        parameters.clear()
        return {"mismatch_v": mismatch_v, "instance_parameters": instance_parameters}


class Fp45Nfet(_Fp45NativeFet):
    POLARITY = "nmos"
    TYPE = 1


class Fp45Pfet(_Fp45NativeFet):
    POLARITY = "pmos"
    TYPE = -1


class Fp45NfetVtl(_Fp45NativeFet):
    POLARITY = "nmos_vtl"
    TYPE = 1


class Fp45PfetVtl(_Fp45NativeFet):
    POLARITY = "pmos_vtl"
    TYPE = -1


register_pdk(
    "freepdk45",
    {
        "nmos": Fp45Nfet,
        "pmos": Fp45Pfet,
        "nmos_vtl": Fp45NfetVtl,
        "pmos_vtl": Fp45PfetVtl,
    },
    default=False,
)
