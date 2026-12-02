"""Native TSMC65N BSIM4.5 support (cards compiled by ``co-pdk``)."""
from __future__ import annotations

from typing import NamedTuple

from .. import compiled as _compiled
from ..errors import Tsmc65ModelError
from .device import Tsmc65NativeNfet, Tsmc65NativePfet, _normalize_voltage

_CONSTANTS = _compiled.constants("tsmc65")
TSMC65_CORNERS: tuple[str, ...] = tuple(_CONSTANTS["corners"])
TSMC65_VOLTAGES: tuple[str, ...] = tuple(_CONSTANTS["voltages"])
TSMC65_MOS_FLAVOURS: tuple[str, ...] = tuple(_CONSTANTS["mos_flavours"])


class Tsmc65ModelName(NamedTuple):
    """A resolved binding: which macro, which polarity, which deck flavour."""

    macro: str
    polarity: str
    flavour: str


def normalize_voltage(voltage: str = "2.5V") -> str:
    """``2.5V``/``3.3V`` from any accepted spelling (``2.5``, ``2d5`` ...)."""
    return _normalize_voltage(voltage)


def normalize_corner(corner: str) -> str:
    return _compiled.normalize_corner("tsmc65", corner)


def normalize_polarity(polarity: str) -> str:
    return _compiled.normalize_polarity("tsmc65", polarity)


def supported_models() -> tuple[str, ...]:
    """Every model name a binding may name, both bare and ``_mac`` spellings."""
    return tuple(_CONSTANTS["supported_models"])


def normalize_model(model: str) -> Tsmc65ModelName:
    """Resolve a model binding (``nmos``, ``nch_hvt``, ``nch_hvt_mac`` ...) to
    its ``(macro, polarity, flavour)``; bare and ``_mac`` spellings land on the
    same foundry macro."""
    return Tsmc65ModelName(*_compiled.normalize_model("tsmc65", model))


__all__ = [
    "TSMC65_CORNERS",
    "TSMC65_MOS_FLAVOURS",
    "TSMC65_VOLTAGES",
    "Tsmc65ModelError",
    "Tsmc65ModelName",
    "Tsmc65NativeNfet",
    "Tsmc65NativePfet",
    "normalize_corner",
    "normalize_model",
    "normalize_polarity",
    "normalize_voltage",
    "supported_models",
]
