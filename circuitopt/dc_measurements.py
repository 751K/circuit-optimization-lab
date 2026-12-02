"""Deprecated alias of :mod:`circuitopt.analysis.dc_measurements` (moved after 2.7.0).

Import from ``circuitopt.analysis.dc_measurements`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.dc_measurements`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.dc_measurements is deprecated; import circuitopt.analysis.dc_measurements instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.dc_measurements", run_name="__main__", alter_sys=True)
else:
    from .analysis import dc_measurements as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
