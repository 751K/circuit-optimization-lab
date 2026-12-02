"""Deprecated alias of :mod:`circuitopt.oracle.freepdk45_model` (moved after 2.7.0).

Import from ``circuitopt.oracle.freepdk45_model`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before.
"""
import sys
import warnings

from .oracle import freepdk45_model as _moved

warnings.warn(
    "circuitopt.freepdk45_model is deprecated; import circuitopt.oracle.freepdk45_model instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
