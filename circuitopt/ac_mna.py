"""Deprecated alias of :mod:`circuitopt.analysis.ac_mna` (moved after 2.7.0).

Import from ``circuitopt.analysis.ac_mna`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt.ac_mna`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt.ac_mna is deprecated; import circuitopt.analysis.ac_mna instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis.ac_mna", run_name="__main__", alter_sys=True)
else:
    from .analysis import ac_mna as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
