"""Deprecated alias of :mod:`circuitopt.oracle.ngspice_process` (moved after 2.7.0).

Import from ``circuitopt.oracle.ngspice_process`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before.
"""
import sys
import warnings

from .oracle import ngspice_process as _moved

warnings.warn(
    "circuitopt.ngspice_process is deprecated; import circuitopt.oracle.ngspice_process instead",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = _moved
