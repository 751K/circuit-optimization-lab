"""The one bridge from Python to the compiled PDK core (``co-pdk``).

Every PDK card, macro-parameter set, passive expansion and helper lookup goes
through ``circuitopt_core``; this module only resolves the local delivery
paths (from the environment, at call time, exactly as the reference adapters
did), keeps one :class:`circuitopt_core.CompiledPdk` per ``(pdk, paths)`` so
its in-memory deck/program cache is shared by every caller, and re-raises the
core's plain ``ValueError`` as the per-PDK error class.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, TypeVar

import circuitopt_core

from ..toolchain import gpdk045_model_dir, pdk_root, tsmc28_model_dir, tsmc65_model_dir
from .errors import (
    Freepdk45ModelError,
    Gpdk045ModelError,
    Sky130ModelError,
    Tsmc28ModelError,
    Tsmc65ModelError,
)

T = TypeVar("T")

#: Per-PDK error class for core errors (keyed by the canonical PDK kind).
PDK_ERRORS: dict[str, type[ValueError]] = {
    "freepdk45": Freepdk45ModelError,
    "sky130": Sky130ModelError,
    "tsmc28": Tsmc28ModelError,
    "tsmc65": Tsmc65ModelError,
    "gpdk045": Gpdk045ModelError,
}

SKY130_BUNDLED_CARD_DIR = Path(__file__).with_name("sky130") / "cards"

_COMPILED: dict[tuple, circuitopt_core.CompiledPdk] = {}
_COMPILED_MAX = 16
_COMPILED_LOCK = threading.Lock()


def sky130_card_dirs() -> tuple[Path, ...]:
    """SKY130 card directories in lookup order: ``SKY130_CARD_DIR`` (when set),
    then the bundled cards."""
    paths = []
    override = os.environ.get("SKY130_CARD_DIR")
    if override:
        paths.append(Path(override).expanduser())
    paths.append(SKY130_BUNDLED_CARD_DIR)
    return tuple(paths)


def _paths(pdk: str, voltage: str | None) -> tuple:
    """The ``CompiledPdk`` constructor paths for ``pdk``, resolved now."""
    if pdk == "freepdk45":
        return (pdk_root(), (), ())
    if pdk == "sky130":
        return (None, tuple(str(path) for path in sky130_card_dirs()), ())
    if pdk == "tsmc28":
        return (tsmc28_model_dir(), (), ())
    if pdk == "tsmc65":
        # Only the requested voltage family is resolved (one directory search
        # per construction, as the reference did).
        return (None, (), ((voltage, tsmc65_model_dir(voltage)),))
    if pdk == "gpdk045":
        return (gpdk045_model_dir(), (), ())
    raise ValueError(f"unknown PDK {pdk!r}")


def compiled_pdk(pdk: str, *, voltage: str | None = None) -> circuitopt_core.CompiledPdk:
    """The shared compiler for ``pdk`` over the currently configured paths.

    ``voltage`` (normalized ``2.5V``/``3.3V``) selects the TSMC65 deck family.
    """
    root, search_dirs, voltage_dirs = _paths(pdk, voltage)
    key = (pdk, root, search_dirs, voltage_dirs)
    compiled = _COMPILED.get(key)
    if compiled is not None:
        return compiled
    with _COMPILED_LOCK:
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = circuitopt_core.CompiledPdk(
                pdk, root, search_dirs=list(search_dirs) or None,
                voltage_dirs=dict(voltage_dirs) or None)
            if len(_COMPILED) >= _COMPILED_MAX:
                _COMPILED.pop(next(iter(_COMPILED)))
            _COMPILED[key] = compiled
        return compiled


def call(error: type[ValueError], function: Callable[..., T], *args, **kwargs) -> T:
    """Run a core call, re-raising its plain ``ValueError`` as ``error``.

    Errors the core raises as a more specific class (the ``co-spice``
    expression/syntax errors, which the reference also let propagate) and
    ``TypeError`` pass through unchanged.
    """
    try:
        return function(*args, **kwargs)
    except ValueError as exc:
        if type(exc) is ValueError:
            raise error(str(exc)) from None
        raise


def constants(pdk: str) -> dict:
    """The PDK's constant tables (corners, models, voltages ...) from the core."""
    return dict(circuitopt_core.pdk_constants(pdk))


def normalize_corner(pdk: str, corner) -> str:
    """``normalize_corner`` of ``pdk`` (FreePDK45/SKY130 map ``None``/``""``
    to their default corner; the others normalize ``str(corner)``)."""
    if pdk in {"freepdk45", "sky130"}:
        value = None if corner is None else str(corner)
    else:
        value = str(corner)
    return call(PDK_ERRORS[pdk], circuitopt_core.pdk_normalize_corner, pdk, value)


def normalize_polarity(pdk: str, polarity) -> str:
    return call(PDK_ERRORS[pdk], circuitopt_core.pdk_normalize_polarity, pdk,
                str(polarity))


def normalize_model(pdk: str, model) -> tuple[str, str, str]:
    """TSMC65 ``(macro, polarity, flavour)`` / GPDK045 ``(subckt, polarity, suffix)``."""
    return tuple(call(PDK_ERRORS[pdk], circuitopt_core.pdk_normalize_model, pdk,
                      str(model)))


__all__ = [
    "PDK_ERRORS",
    "SKY130_BUNDLED_CARD_DIR",
    "call",
    "compiled_pdk",
    "constants",
    "normalize_corner",
    "normalize_model",
    "normalize_polarity",
    "sky130_card_dirs",
]
