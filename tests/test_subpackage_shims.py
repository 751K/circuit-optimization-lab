"""The pre-subpackage top-level module names still import, and warn.

The flat ``circuitopt/<name>.py`` modules were grouped into ``analysis/``,
``circuit/``, ``campaign/`` and ``adc/``; each old ``circuitopt.<name>`` is a
one-version shim that binds itself to the moved module and emits a
``DeprecationWarning`` (the same pattern as the ``circuitopt.oracle`` shims in
``test_oracle_shims.py``). In-repo code imports only the new paths, so these
shims are exercised here and nowhere else.
"""
import importlib
import subprocess
import sys

import pytest

import circuitopt

_MOVED = tuple(sorted(circuitopt._MOVED_MODULES.items()))


def _restore(old, name, saved_mod, saved_attr):
    sys.modules.pop(old, None)
    circuitopt.__dict__.pop(name, None)
    if saved_mod is not None:
        sys.modules[old] = saved_mod
    if saved_attr is not None:
        setattr(circuitopt, name, saved_attr)


def test_moved_table_matches_the_shim_files():
    root = circuitopt.__path__[0]
    for name, new in _MOVED:
        pkg = new.split(".")[0]
        assert importlib.util.find_spec(f"circuitopt.{new}").origin.startswith(
            f"{root}/{pkg}/"), new
        with open(f"{root}/{name}.py", encoding="utf-8") as fh:
            assert f"from .{pkg} import {name} as _moved" in fh.read()


@pytest.mark.parametrize(("name", "new"), _MOVED)
def test_old_name_is_the_moved_module_and_warns(name, new):
    old = f"circuitopt.{name}"
    moved = importlib.import_module(f"circuitopt.{new}")
    saved_mod = sys.modules.pop(old, None)
    saved_attr = circuitopt.__dict__.pop(name, None)
    try:
        with pytest.warns(DeprecationWarning, match=rf"circuitopt\.{new}\b"):
            shim = importlib.import_module(old)
        # The shim aliases the module object itself, so private helpers and
        # monkeypatching through the old name reach the real module.
        assert shim is moved
        assert sys.modules[old] is moved
    finally:
        _restore(old, name, saved_mod, saved_attr)


@pytest.mark.parametrize(("name", "new"), _MOVED)
def test_old_attribute_on_the_package_warns(name, new):
    old = f"circuitopt.{name}"
    moved = importlib.import_module(f"circuitopt.{new}")
    saved_mod = sys.modules.pop(old, None)
    saved_attr = circuitopt.__dict__.pop(name, None)
    try:
        assert name in dir(circuitopt)
        with pytest.warns(DeprecationWarning, match=rf"circuitopt\.{new}\b"):
            assert getattr(circuitopt, name) is moved
    finally:
        _restore(old, name, saved_mod, saved_attr)


def test_unknown_attribute_still_raises():
    with pytest.raises(AttributeError):
        circuitopt.no_such_module  # noqa: B018


def test_adc_package_keeps_the_old_module_api():
    import circuitopt.adc as adc
    from circuitopt.adc import metrics

    for name in adc.__all__:
        assert getattr(adc, name) is getattr(metrics, name)


def test_old_dash_m_entry_point_forwards_to_the_moved_cli():
    out = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-m", "circuitopt.explore",
         "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "usage" in out.stdout.lower()
    assert "circuitopt.campaign.explore" in out.stderr
