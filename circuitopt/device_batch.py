"""Deprecated alias of :mod:`circuitopt.circuit.device_batch` (moved after 2.7.0).

Import from ``circuitopt.circuit.device_batch`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.device_batch`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.device_batch is deprecated; import circuitopt.circuit.device_batch instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.circuit.device_batch", run_name="__main__", alter_sys=True)
else:
    from .circuit import device_batch as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
