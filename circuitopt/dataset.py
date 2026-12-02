"""Deprecated alias of :mod:`circuitopt.campaign.dataset` (moved after 2.7.0).

Import from ``circuitopt.campaign.dataset`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.dataset`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.dataset is deprecated; import circuitopt.campaign.dataset instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.campaign.dataset", run_name="__main__", alter_sys=True)
else:
    from .campaign import dataset as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
