"""Deprecated alias of :mod:`circuitopt.analysis.transient_profile` (moved after 2.7.0).

Import from ``circuitopt.analysis.transient_profile`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.transient_profile`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.transient_profile is deprecated; import circuitopt.analysis.transient_profile instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.transient_profile", run_name="__main__", alter_sys=True)
else:
    from .analysis import transient_profile as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
