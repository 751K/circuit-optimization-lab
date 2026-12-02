"""Native, no-ngspice TSMC65N model-library elaboration."""
from __future__ import annotations

import os

import pytest

from circuitopt.pdk import compiled as _compiled
from circuitopt.pdk.tsmc65 import (
    TSMC65_CORNERS,
    TSMC65_VOLTAGES,
    Tsmc65ModelError,
    Tsmc65NativeNfet,
    Tsmc65NativePfet,
    normalize_voltage,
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


def _card(polarity, voltage="2.5V", **kwargs) -> dict:
    pdk = _compiled.compiled_pdk("tsmc65", voltage=normalize_voltage(voltage))
    return _compiled.call(Tsmc65ModelError, pdk.device_card, polarity,
                          voltage=voltage, **kwargs)


@pytest.mark.parametrize("voltage,length_um", [("2.5V", 0.06), ("3.3V", 0.28)])
@pytest.mark.parametrize("corner", TSMC65_CORNERS)
@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_all_supported_cards_flatten_without_ngspice(
    monkeypatch, voltage, length_um, corner, polarity,
):
    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/ngspice")
    width_um = 1.0 if polarity == "nmos" else 2.0
    card = _card(polarity, voltage, width_um=width_um, length_um=length_um,
                 corner=corner, temperature_c=27)
    assert card["voltage"] == voltage
    assert card["corner"] == corner
    assert card["model_type"] == polarity
    assert card["model_parameters"]["level"] == 54
    assert card["model_parameters"]["version"] == pytest.approx(4.5)
    assert len(card["model_parameters"]) > 300
    cls = Tsmc65NativeNfet if polarity == "nmos" else Tsmc65NativePfet
    device = cls(W=width_um, L=length_um, corner=corner, voltage=voltage)
    assert device.model_card.polarity == (1 if polarity == "nmos" else -1)
    assert "level" not in device.model_card.parameters
    assert "mulu0" not in device.instance_card.parameters


@pytest.mark.parametrize("spelling", ["2.5", "2d5", "2.5v", "2.5V"])
def test_voltage_spellings_alias_one_deck_family(spelling):
    card = _card("nmos", spelling, width_um=1.0, length_um=0.06)
    assert card["voltage"] == "2.5V"
    assert Tsmc65NativeNfet(W=1.0, L=0.06, voltage=spelling).voltage == "2.5V"


def test_invalid_requests():
    with pytest.raises(Tsmc65ModelError, match="corner"):
        _card("nmos", width_um=1, length_um=0.06, corner="bad")
    with pytest.raises(Tsmc65ModelError, match="positive"):
        _card("nmos", width_um=0, length_um=0.06)
    with pytest.raises(Tsmc65ModelError, match="model"):
        _card("nmos", model="pmos", width_um=1, length_um=0.06)
    with pytest.raises(Tsmc65ModelError):
        normalize_voltage("1.8V")
