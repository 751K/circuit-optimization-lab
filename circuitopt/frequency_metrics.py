"""Deprecated alias of :mod:`circuitopt.analysis.frequency_metrics` (moved after 2.7.0).

Import from ``circuitopt.analysis.frequency_metrics`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.frequency_metrics`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.frequency_metrics is deprecated; import circuitopt.analysis.frequency_metrics instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.frequency_metrics", run_name="__main__", alter_sys=True)
else:
    from .analysis import frequency_metrics as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
