"""Native Cadence GPDK045 (Spectre deck) BSIM4 support."""

from .device import Gpdk045NativeNfet, Gpdk045NativePfet
from .library import (
    GPDK045_CORE_VDD,
    GPDK045_CORNERS,
    Gpdk045Card,
    Gpdk045CardCacheInfo,
    Gpdk045Library,
    Gpdk045ModelError,
    load_gpdk045_library,
    normalize_corner,
    normalize_model,
    supported_models,
)

__all__ = [
    "GPDK045_CORE_VDD",
    "GPDK045_CORNERS",
    "Gpdk045Card",
    "Gpdk045CardCacheInfo",
    "Gpdk045Library",
    "Gpdk045ModelError",
    "Gpdk045NativeNfet",
    "Gpdk045NativePfet",
    "load_gpdk045_library",
    "normalize_corner",
    "normalize_model",
    "supported_models",
]
