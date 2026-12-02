"""Deprecated alias of :mod:`circuitopt.campaign._campaign_sweep` (moved after 2.7.0).

Import from ``circuitopt.campaign._campaign_sweep`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt._campaign_sweep`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt._campaign_sweep is deprecated; import circuitopt.campaign._campaign_sweep instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.campaign._campaign_sweep", run_name="__main__", alter_sys=True)
else:
    from .campaign import _campaign_sweep as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
