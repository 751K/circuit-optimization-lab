"""The pre-``circuitopt.oracle`` top-level module names still import, and warn.

The ngspice reference / cross-check layer moved into :mod:`circuitopt.oracle`;
each old ``circuitopt.<name>`` is a one-version shim that binds itself to the
moved module and emits a ``DeprecationWarning``.  In-repo code imports only the
new paths, so these shims are exercised here and nowhere else.
"""
import importlib
import sys

import pytest

import circuitopt

_MOVED = (
    "engine_crosscheck",
    "freepdk45_model",
    "ngspice_ac",
    "ngspice_char",
    "ngspice_device",
    "ngspice_process",
    "ngspice_render",
    "ngspice_transient",
    "sky130_model",
    "tsmc28_model",
)


@pytest.mark.parametrize("name", _MOVED)
def test_old_name_is_the_moved_module_and_warns(name):
    old = f"circuitopt.{name}"
    moved = importlib.import_module(f"circuitopt.oracle.{name}")
    saved_mod = sys.modules.pop(old, None)
    saved_attr = circuitopt.__dict__.pop(name, None)
    try:
        with pytest.warns(DeprecationWarning, match=rf"circuitopt\.oracle\.{name}"):
            shim = importlib.import_module(old)
        # The shim aliases the module object itself, so private helpers and
        # monkeypatching through the old name reach the real module.
        assert shim is moved
        assert sys.modules[old] is moved
    finally:
        sys.modules.pop(old, None)
        circuitopt.__dict__.pop(name, None)
        if saved_mod is not None:
            sys.modules[old] = saved_mod
        if saved_attr is not None:
            setattr(circuitopt, name, saved_attr)
