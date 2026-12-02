"""Deprecated alias of :mod:`circuitopt.circuit._device_batch` (moved after 2.7.0).

Import from ``circuitopt.circuit._device_batch`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt._device_batch`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt._device_batch is deprecated; import circuitopt.circuit._device_batch instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.circuit._device_batch", run_name="__main__", alter_sys=True)
else:
    from .circuit import _device_batch as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
