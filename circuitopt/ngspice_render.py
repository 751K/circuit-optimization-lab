"""Deprecated alias of :mod:`circuitopt.oracle.ngspice_render` (moved after 2.7.0).

Import from ``circuitopt.oracle.ngspice_render`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before.
"""
import sys
import warnings

from .oracle import ngspice_render as _moved

warnings.warn(
    "circuitopt.ngspice_render is deprecated; import circuitopt.oracle.ngspice_render instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
