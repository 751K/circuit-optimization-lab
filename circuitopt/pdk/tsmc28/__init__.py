"""Native TSMC28HPC+ core-MOS support (cards compiled by ``co-pdk``)."""
from __future__ import annotations

from typing import Mapping

from .. import compiled as _compiled
from ..errors import Tsmc28ModelError
from .device import Tsmc28NativeNfet, Tsmc28NativePfet

TSMC28_CORE_CORNERS: tuple[str, ...] = tuple(_compiled.constants("tsmc28")["corners"])
TSMC28_LAYOUTS = ("macro", "virtuoso")


def normalize_corner(corner: str) -> str:
    """Validated core corner (``nom`` -> ``tt``)."""
    return _compiled.normalize_corner("tsmc28", corner)


def normalize_polarity(polarity: str) -> str:
    return _compiled.normalize_polarity("tsmc28", polarity)


def macro_parameters(
    polarity: str,
    *,
    width_um: float,
    length_um: float,
    nf: int = 1,
    corner: str = "tt",
    temperature_c: float = 27.0,
    instance: Mapping[str, float | str] | None = None,
    layout: str = "virtuoso",
) -> dict[str, float]:
    """Numeric macro parameters an instance line must pass for this layout.

    The ``layout`` values (the Virtuoso CDF diffusion geometry for
    ``"virtuoso"``, none for ``"macro"``) with the binding's ``instance``
    overrides on top, each evaluated in the macro's scope. This lets an
    external simulator deck (the ngspice oracle) describe the same device the
    native card does; ``w``/``l``/``nf`` are not included.
    """
    compiled = _compiled.compiled_pdk("tsmc28")
    return _compiled.call(
        Tsmc28ModelError, compiled.macro_parameters, str(polarity),
        width_um=float(width_um), length_um=float(length_um), nf=int(nf),
        corner=str(corner), temperature_c=float(temperature_c),
        instance=instance, layout=str(layout))


__all__ = [
    "TSMC28_CORE_CORNERS",
    "TSMC28_LAYOUTS",
    "Tsmc28ModelError",
    "Tsmc28NativeNfet",
    "Tsmc28NativePfet",
    "macro_parameters",
    "normalize_corner",
    "normalize_polarity",
]
