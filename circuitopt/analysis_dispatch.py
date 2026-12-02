"""Deprecated alias of :mod:`circuitopt.analysis.analysis_dispatch` (moved after 2.7.0).

Import from ``circuitopt.analysis.analysis_dispatch`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.analysis_dispatch`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.analysis_dispatch is deprecated; import circuitopt.analysis.analysis_dispatch instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.analysis_dispatch", run_name="__main__", alter_sys=True)
else:
    from .analysis import analysis_dispatch as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
