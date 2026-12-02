"""Deprecated alias of :mod:`circuitopt.campaign._rust_campaign` (moved after 2.7.0).

Import from ``circuitopt.campaign._rust_campaign`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt._rust_campaign`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt._rust_campaign is deprecated; import circuitopt.campaign._rust_campaign instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.campaign._rust_campaign", run_name="__main__", alter_sys=True)
else:
    from .campaign import _rust_campaign as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
