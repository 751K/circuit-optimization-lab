"""Deprecated alias of :mod:`circuitopt.analysis._rust_periodic` (moved after 2.7.0).

Import from ``circuitopt.analysis._rust_periodic`` instead; this shim is kept for one
version and binds this name to the moved module itself, so attribute access,
private helpers and monkeypatching behave exactly as before. Run as
``python -m circuitopt._rust_periodic`` it forwards to the moved module's CLI.
"""
import sys
import warnings

_MSG = "circuitopt._rust_periodic is deprecated; import circuitopt.analysis._rust_periodic instead"

if __name__ == "__main__":
    import runpy

    warnings.warn(_MSG, DeprecationWarning, stacklevel=1)
    runpy.run_module("circuitopt.analysis._rust_periodic", run_name="__main__", alter_sys=True)
else:
    from .analysis import _rust_periodic as _moved

    warnings.warn(_MSG, DeprecationWarning, stacklevel=2)
    sys.modules[__name__] = _moved
