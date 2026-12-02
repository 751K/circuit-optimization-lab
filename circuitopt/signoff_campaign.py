"""Deprecated alias of :mod:`circuitopt.campaign.signoff_campaign` (moved after 2.7.0).

Import from ``circuitopt.campaign.signoff_campaign`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.signoff_campaign`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.signoff_campaign is deprecated; import circuitopt.campaign.signoff_campaign instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.campaign.signoff_campaign", run_name="__main__", alter_sys=True)
else:
    from .campaign import signoff_campaign as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
