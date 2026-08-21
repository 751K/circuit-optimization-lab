"""Threshold-flavour model bindings (nch_hvt, pch_lvt, nch_25, ...).

A netlist exported from Cadence names the foundry model it actually used. If
``nch_hvt`` silently resolved to standard-Vt ``nch``, an imported comparator
would simulate with the wrong threshold — the assertions below pin the flavours
apart by Vt so that substitution cannot pass unnoticed.
"""
from __future__ import annotations

import os

import pytest

from circuitopt.pdk.tsmc65 import (
    TSMC65_VOLTAGES,
    Tsmc65ModelError,
    load_tsmc65_core_library,
    normalize_model,
    supported_models,
)
from circuitopt.toolchain import tsmc65_model_dir


def _path(voltage):
    name = (
        "crn65lp_2d5_lk_v1d7.l" if voltage == "2.5V"
        else "crn65lp_3d3_lk_v1d5.l"
    )
    return os.path.join(tsmc65_model_dir(voltage), name)


# ── name resolution (no model delivery needed) ──────────────────────────────

@pytest.mark.parametrize("model,macro,polarity,flavour", [
    ("nmos", "nch_mac", "nmos", ""),
    ("pmos", "pch_mac", "pmos", ""),
    ("n", "nch_mac", "nmos", ""),
    ("pfet", "pch_mac", "pmos", ""),
    ("nch", "nch_mac", "nmos", ""),
    ("nch_hvt", "nch_hvt_mac", "nmos", "_hvt"),
    ("pch_hvt", "pch_hvt_mac", "pmos", "_hvt"),
    ("nch_lvt", "nch_lvt_mac", "nmos", "_lvt"),
    ("nch_25", "nch_25_mac", "nmos", "_25"),
    ("pch_25od33", "pch_25od33_mac", "pmos", "_25od33"),
])
def test_bare_and_macro_spellings_resolve_to_the_same_macro(
    model, macro, polarity, flavour,
):
    assert normalize_model(model) == (macro, polarity, flavour)
    # The `_mac` spelling of the same device must land identically.
    assert normalize_model(macro) == (macro, polarity, flavour)


def test_resolution_is_case_and_whitespace_insensitive():
    assert normalize_model("  NCH_HVT  ").macro == "nch_hvt_mac"


@pytest.mark.parametrize("model", ["", "xch_hvt", "nch_bogus", "nch_hvt_extra"])
def test_an_unknown_model_is_rejected_with_the_supported_list(model):
    with pytest.raises(Tsmc65ModelError):
        normalize_model(model)


def test_every_supported_name_resolves():
    for name in supported_models():
        resolved = normalize_model(name)
        assert resolved.macro.endswith("_mac")
        assert resolved.polarity in {"nmos", "pmos"}


def test_supported_models_covers_the_masters_an_extracted_netlist_names():
    # The 65 nm SAR ADC export instantiates exactly these MOS masters.
    required = {
        "nch_hvt", "pch_hvt", "nch_25", "nch_mac", "pch_mac", "nch_hvt_mac",
        "pch_hvt_mac", "pch_lvt_mac", "nch_lvt_mac", "nch_lvt", "pch_lvt",
    }
    assert required <= set(supported_models())


# ── card building (needs the licensed delivery) ─────────────────────────────

pytestmark = pytest.mark.skipif(
    not all(os.path.isfile(_path(voltage)) for voltage in TSMC65_VOLTAGES),
    reason="licensed TSMC65N models are not installed",
)


def _vth0(model, polarity, *, length_um=0.06):
    card = load_tsmc65_core_library(voltage="2.5V").core_card(
        polarity, model=model, width_um=1.0, length_um=length_um,
        corner="tt", temperature_c=27,
    )
    return card, card.model_parameters["vth0"]


def test_hvt_and_lvt_are_distinct_devices_not_the_standard_one():
    _, standard = _vth0("nmos", "nmos")
    _, hvt = _vth0("nch_hvt", "nmos")
    _, lvt = _vth0("nch_lvt", "nmos")
    assert lvt < standard < hvt
    # Not a rounding difference: the flavours are tens of mV apart.
    assert hvt - standard > 0.02
    assert standard - lvt > 0.02


def test_pmos_flavours_order_by_magnitude_of_threshold():
    _, standard = _vth0("pmos", "pmos")
    _, hvt = _vth0("pch_hvt", "pmos")
    _, lvt = _vth0("pch_lvt", "pmos")
    assert abs(lvt) < abs(standard) < abs(hvt)


def test_the_selected_bin_belongs_to_the_requested_flavour():
    card, _ = _vth0("nch_hvt", "nmos")
    assert card.macro_name == "nch_hvt_mac"
    assert card.bin_name.startswith("nch_hvt.")
    assert card.model_parameters["level"] == 54
    assert card.model_parameters["version"] == pytest.approx(4.5)


def test_the_bare_name_and_the_mac_name_produce_the_same_card():
    bare, bare_vth = _vth0("nch_hvt", "nmos")
    macro, macro_vth = _vth0("nch_hvt_mac", "nmos")
    assert bare_vth == macro_vth
    assert bare.bin_name == macro.bin_name


def test_an_io_flavour_needs_its_own_geometry_and_says_so_when_it_does_not_fit():
    # A 2.5 V device has no 60 nm bin; the error names the geometry.
    with pytest.raises(Tsmc65ModelError, match="selects 0 bins"):
        _vth0("nch_25", "nmos")
    card, vth = _vth0("nch_25", "nmos", length_um=0.28)
    assert card.bin_name.startswith("nch_25.")
    assert vth > 0.5


def test_a_model_of_the_wrong_polarity_is_refused():
    with pytest.raises(Tsmc65ModelError, match="conflicts with polarity"):
        load_tsmc65_core_library(voltage="2.5V").core_card(
            "nmos", model="pch_hvt", width_um=1.0, length_um=0.06,
            corner="tt", temperature_c=27,
        )


def test_flavour_programs_are_cached_per_flavour_not_shared():
    library = load_tsmc65_core_library(voltage="2.5V")
    standard = library.core_card(
        "nmos", model="nmos", width_um=1.0, length_um=0.06,
        corner="tt", temperature_c=27)
    hvt = library.core_card(
        "nmos", model="nch_hvt", width_um=1.0, length_um=0.06,
        corner="tt", temperature_c=27)
    # Same library object, same geometry, genuinely different cards.
    assert standard.model_parameters["vth0"] != hvt.model_parameters["vth0"]
    assert standard.macro_name != hvt.macro_name
