"""Deprecated alias of :mod:`circuitopt.analysis.periodic_discrete` (moved after 2.7.0).

Import from ``circuitopt.analysis.periodic_discrete`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.periodic_discrete`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.periodic_discrete is deprecated; import circuitopt.analysis.periodic_discrete instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.periodic_discrete", run_name="__main__", alter_sys=True)
else:
    from .analysis import periodic_discrete as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
