"""Deprecated alias of :mod:`circuitopt.circuit.passive_bom` (moved after 2.7.0).

Import from ``circuitopt.circuit.passive_bom`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.passive_bom`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.passive_bom is deprecated; import circuitopt.circuit.passive_bom instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.circuit.passive_bom", run_name="__main__", alter_sys=True)
else:
    from .circuit import passive_bom as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
