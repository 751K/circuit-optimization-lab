"""Native SKY130 BSIM4.5 support (cards compiled by ``co-pdk``)."""
from __future__ import annotations

from pathlib import Path

import circuitopt_core

from .. import compiled as _compiled
from ..compiled import sky130_card_dirs
from ..errors import Sky130ModelError
from .device import Sky130Nfet, Sky130Pfet

SKY130_CORNERS: tuple[str, ...] = tuple(_compiled.constants("sky130")["corners"])


def normalize_corner(corner: str | None) -> str:
    """Validated SKY130 corner (``None``/``""``/``nom`` -> ``tt``)."""
    return _compiled.normalize_corner("sky130", corner)


def normalize_polarity(polarity: str) -> str:
    return _compiled.normalize_polarity("sky130", polarity)


def sky130_card_filename(
    polarity: str,
    width_um: float,
    length_um: float,
    corner: str = "tt",
) -> str:
    return _compiled.call(
        Sky130ModelError, circuitopt_core.pdk_sky130_card_filename,
        str(polarity), float(width_um), float(length_um),
        None if corner is None else str(corner))


def sky130_card_path(
    polarity: str,
    width_um: float,
    length_um: float,
    corner: str = "tt",
) -> Path:
    """The first card directory (:func:`sky130_card_dirs`) holding the card."""
    filename = sky130_card_filename(polarity, width_um, length_um, corner)
    for directory in sky130_card_dirs():
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in sky130_card_dirs())
    raise Sky130ModelError(
        f"resolved SKY130 BSIM4 card {filename!r} was not found in {searched}. "
        "Use a bundled geometry, set SKY130_CARD_DIR, or explicitly generate an "
        "oracle card with circuitopt.oracle.sky130_model.extract_sky130_card().")


__all__ = [
    "SKY130_CORNERS",
    "Sky130ModelError",
    "Sky130Nfet",
    "Sky130Pfet",
    "normalize_corner",
    "normalize_polarity",
    "sky130_card_dirs",
    "sky130_card_filename",
    "sky130_card_path",
]
