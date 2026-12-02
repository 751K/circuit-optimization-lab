"""Deprecated alias of :mod:`circuitopt.oracle.engine_crosscheck` (moved after 2.7.0).

Import from ``circuitopt.oracle.engine_crosscheck`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before.
"""
import sys
import warnings

from .oracle import engine_crosscheck as _moved

warnings.warn(
    "circuitopt.engine_crosscheck is deprecated; import circuitopt.oracle.engine_crosscheck instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
