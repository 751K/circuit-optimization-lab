"""Native, no-ngspice TSMC65N model-library elaboration."""
from __future__ import annotations

import os

import pytest

from circuitopt.pdk.tsmc65 import (
    TSMC65_CORNERS,
    TSMC65_VOLTAGES,
    Tsmc65ModelError,
    load_tsmc65_core_library,
)
from circuitopt.toolchain import tsmc65_model_dir


def _path(voltage):
    name = (
        "crn65lp_2d5_lk_v1d7.l" if voltage == "2.5V"
        else "crn65lp_3d3_lk_v1d5.l"
    )
    return os.path.join(tsmc65_model_dir(voltage), name)


pytestmark = pytest.mark.skipif(
    not all(os.path.isfile(_path(voltage)) for voltage in TSMC65_VOLTAGES),
    reason="licensed TSMC65N models are not installed",
)


@pytest.mark.parametrize("voltage,length_um", [("2.5V", 0.06), ("3.3V", 0.28)])
@pytest.mark.parametrize("corner", TSMC65_CORNERS)
@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_all_supported_cards_flatten_without_ngspice(
    monkeypatch, voltage, length_um, corner, polarity,
):
    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/ngspice")
    card = load_tsmc65_core_library(voltage=voltage).core_card(
        polarity,
        width_um=1.0 if polarity == "nmos" else 2.0,
        length_um=length_um,
        corner=corner,
        temperature_c=27,
    )
    assert card.voltage == voltage
    assert card.corner == corner
    assert card.model_type == polarity
    assert card.model_parameters["level"] == 54
    assert card.model_parameters["version"] == pytest.approx(4.5)
    assert len(card.model_parameters) > 300
    model, instance = card.to_bsim4_cards()
    assert model.polarity == (1 if polarity == "nmos" else -1)
    assert "level" not in model.parameters
    assert "mulu0" not in instance.parameters


def test_cache_and_invalid_requests():
    library = load_tsmc65_core_library(voltage="2.5V")
    library.clear_card_cache()
    first = library.device_cards(
        "nmos",
        pdk="tsmc65n",
        model="nmos",
        section="inherit",
        bin_selector="auto",
        width_um=1.0,
        length_um=0.06,
        nf=2,
        corner="tt",
        temperature_c=27.0,
    )
    second = library.device_cards(
        "nmos",
        pdk="tsmc65n",
        model="nmos",
        section="inherit",
        bin_selector="auto",
        width_um=1.0,
        length_um=0.06,
        nf=2,
        corner="tt",
        temperature_c=27.0,
    )
    assert all(left is right for left, right in zip(first, second, strict=True))
    assert library.card_cache_info().hits == 1
    with pytest.raises(Tsmc65ModelError, match="corner"):
        library.core_card("nmos", width_um=1, length_um=0.06, corner="bad")
    with pytest.raises(Tsmc65ModelError, match="positive"):
        library.core_card("nmos", width_um=0, length_um=0.06)
    with pytest.raises(Tsmc65ModelError, match="model"):
        library.core_card("nmos", model="pmos", width_um=1, length_um=0.06)
