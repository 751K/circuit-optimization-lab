"""Native FreePDK45 BSIM4 model-card support (cards compiled by ``co-pdk``)."""
from __future__ import annotations

import circuitopt_core

from ...toolchain import pdk_root
from .. import compiled as _compiled
from ..errors import Freepdk45ModelError
from .device import Fp45Nfet, Fp45NfetVtl, Fp45Pfet, Fp45PfetVtl

FREEPDK45_CORNERS: tuple[str, ...] = tuple(_compiled.constants("freepdk45")["corners"])


def normalize_corner(corner) -> str:
    """Return a validated, lower-case FreePDK45 process corner (``None``/``""``
    -> ``nom``)."""
    return _compiled.normalize_corner("freepdk45", corner)


def normalize_polarity(polarity: str) -> str:
    return _compiled.normalize_polarity("freepdk45", polarity)


def corner_card_dir(polarity: str, corner: str) -> str:
    """Return the per-polarity ``models_*`` suffix for a process corner."""
    return _compiled.call(
        Freepdk45ModelError, circuitopt_core.pdk_freepdk45_corner_card_dir,
        str(polarity), None if corner is None else str(corner))


def freepdk45_card_path(polarity: str, corner: str = "nom") -> str:
    """Resolve a FreePDK45 card without freezing ``PDK_ROOT`` at import."""
    return _compiled.call(
        Freepdk45ModelError, circuitopt_core.pdk_freepdk45_card_path,
        pdk_root(), str(polarity), None if corner is None else str(corner))


__all__ = [
    "FREEPDK45_CORNERS",
    "Fp45Nfet",
    "Fp45NfetVtl",
    "Fp45Pfet",
    "Fp45PfetVtl",
    "Freepdk45ModelError",
    "corner_card_dir",
    "freepdk45_card_path",
    "normalize_corner",
    "normalize_polarity",
]
