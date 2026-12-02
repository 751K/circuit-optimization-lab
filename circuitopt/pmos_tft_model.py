"""Deprecated alias of :mod:`circuitopt.circuit.pmos_tft_model` (moved after 2.7.0).

Import from ``circuitopt.circuit.pmos_tft_model`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.pmos_tft_model`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.pmos_tft_model is deprecated; import circuitopt.circuit.pmos_tft_model instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.circuit.pmos_tft_model", run_name="__main__", alter_sys=True)
else:
    from .circuit import pmos_tft_model as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
