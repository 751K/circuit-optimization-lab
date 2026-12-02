"""Deprecated alias of :mod:`circuitopt.adc.sar_mc` (moved after 2.7.0).

Import from ``circuitopt.adc.sar_mc`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.sar_mc`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.sar_mc is deprecated; import circuitopt.adc.sar_mc instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.adc.sar_mc", run_name="__main__", alter_sys=True)
else:
    from .adc import sar_mc as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
