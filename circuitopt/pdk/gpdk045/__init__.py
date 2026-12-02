"""Native Cadence GPDK045 (Spectre deck) BSIM4 support (``co-pdk``)."""
from __future__ import annotations

from typing import NamedTuple

import circuitopt_core

from .. import compiled as _compiled
from ..errors import Gpdk045ModelError, Gpdk045PassiveError
from .device import Gpdk045NativeNfet, Gpdk045NativePfet
from .passive_expansion import ExpandedPassive, expand_passive

_CONSTANTS = _compiled.constants("gpdk045")
GPDK045_CORNERS: tuple[str, ...] = tuple(_CONSTANTS["corners"])
GPDK045_CORE_VDD = 1.1
GPDK045_LAYOUTS = ("virtuoso", "wrapper")
#: Bindable passive cells (junction-diode resistors excluded).
PASSIVE_MODELS: tuple[str, ...] = tuple(_CONSTANTS["passive_models"])


class Gpdk045Device(NamedTuple):
    """One supported GPDK045 MOS: wrapper subckt, polarity, section suffix."""

    subckt: str
    polarity: str
    suffix: str


def supported_models() -> tuple[str, ...]:
    """Every model name a binding may use (short, Virtuoso cell, Spectre subckt)."""
    return tuple(_CONSTANTS["supported_models"])


def normalize_model(model: str) -> Gpdk045Device:
    return Gpdk045Device(*_compiled.normalize_model("gpdk045", model))


def normalize_corner(corner: str) -> str:
    return _compiled.normalize_corner("gpdk045", corner)


def normalize_passive(model: str) -> tuple[str, str]:
    """Return ``(cell_or_subckt_name, subckt)`` for a passive binding name."""
    return _compiled.call(Gpdk045PassiveError,
                          circuitopt_core.pdk_gpdk045_normalize_passive, str(model))


def process_variables() -> tuple[str, ...]:
    """The deck's global process draws (``random1`` ...), in declaration order."""
    compiled = _compiled.compiled_pdk("gpdk045")
    return tuple(_compiled.call(Gpdk045ModelError, compiled.process_variables))


def passive_variables() -> tuple[frozenset[str], frozenset[str]]:
    """``(process, mismatch)`` statistics variables of the passive decks."""
    compiled = _compiled.compiled_pdk("gpdk045")
    process, mismatch = _compiled.call(Gpdk045PassiveError, compiled.passive_variables)
    return frozenset(process), frozenset(mismatch)


__all__ = [
    "ExpandedPassive",
    "GPDK045_CORE_VDD",
    "GPDK045_CORNERS",
    "GPDK045_LAYOUTS",
    "Gpdk045Device",
    "Gpdk045ModelError",
    "Gpdk045NativeNfet",
    "Gpdk045NativePfet",
    "Gpdk045PassiveError",
    "PASSIVE_MODELS",
    "expand_passive",
    "normalize_corner",
    "normalize_model",
    "normalize_passive",
    "passive_variables",
    "process_variables",
    "supported_models",
]
