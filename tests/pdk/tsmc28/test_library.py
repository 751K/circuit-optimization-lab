"""Native, no-ngspice TSMC28 core-model card compilation (``co-pdk``)."""
from __future__ import annotations

import os

import pytest

from circuitopt.pdk import compiled as _compiled
from circuitopt.pdk.tsmc28 import (
    TSMC28_CORE_CORNERS,
    Tsmc28ModelError,
    Tsmc28NativeNfet,
    Tsmc28NativePfet,
)
from circuitopt.toolchain import tsmc28_model_dir


_PATH = os.path.join(
    tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")
pytestmark = pytest.mark.skipif(
    not os.path.isfile(_PATH),
    reason="licensed TSMC28HPC+ model is not installed",
)


def _card(polarity, **kwargs) -> dict:
    return _compiled.call(Tsmc28ModelError, _compiled.compiled_pdk("tsmc28").device_card,
                          polarity, **kwargs)


@pytest.mark.parametrize("corner", TSMC28_CORE_CORNERS)
@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_all_core_corners_flatten_without_ngspice(monkeypatch, corner, polarity):
    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/ngspice")
    card = _card(polarity, width_um=1.0, length_um=0.03, corner=corner, temperature_c=27)
    assert card["corner"] == corner
    assert card["model_type"] == polarity
    assert card["model_parameters"]["level"] == 54
    assert card["model_parameters"]["version"] == pytest.approx(4.5)
    assert len(card["model_parameters"]) > 300
    assert card["instance_parameters"]["l"] == pytest.approx(30e-9)
    assert "mulu0" not in card["instance_parameters"]
    cls = Tsmc28NativeNfet if polarity == "nmos" else Tsmc28NativePfet
    device = cls(W=1.0, L=0.03, corner=corner, temperature=300.15)
    assert device.model_card.polarity == (1 if polarity == "nmos" else -1)
    assert "level" not in device.model_card.parameters
    assert "mulu0" not in device.instance_card.parameters


@pytest.mark.parametrize(
    ("width_um", "length_um", "nf"),
    [
        (0.1, 0.03, 1),
        (1.0, 0.03, 4),
        (10.0, 0.10, 10),
        (300.0, 0.40, 200),
    ],
)
def test_representative_ota_geometries_select_one_bin(width_um, length_um, nf):
    card = _card("nmos", width_um=width_um, length_um=length_um, nf=nf)
    assert card["bin_name"].startswith("nch.")
    assert card["instance_parameters"]["nf"] == nf


def test_temperature_mismatch_and_multiplicity_reach_numeric_card():
    common = dict(width_um=2.0, length_um=0.04, mismatch_v=0.012, mult=3)
    cold = _card("pmos", temperature_c=-40, **common)
    hot = _card("pmos", temperature_c=125, **common)
    assert cold["instance_parameters"]["delvto"] == pytest.approx(0.012)
    assert cold["instance_parameters"]["m"] == pytest.approx(3)
    assert cold["temperature_c"] == -40
    assert hot["temperature_c"] == 125
    assert cold["model_parameters"] == hot["model_parameters"]


def test_invalid_requests_fail_loudly():
    with pytest.raises(Tsmc28ModelError, match="corner"):
        _card("nmos", width_um=1, length_um=0.03, corner="bad")
    with pytest.raises(Tsmc28ModelError, match="positive"):
        _card("nmos", width_um=0, length_um=0.03)
    with pytest.raises(Tsmc28ModelError, match="bins"):
        _card("nmos", width_um=1e9, length_um=0.03)
    with pytest.raises(Tsmc28ModelError, match="PDK"):
        _card("nmos", pdk="freepdk45", width_um=1, length_um=0.03)
    with pytest.raises(Tsmc28ModelError, match="model"):
        _card("nmos", model="pmos", width_um=1, length_um=0.03)
    with pytest.raises(Tsmc28ModelError, match="section"):
        _card("nmos", section="ss", corner="tt", width_um=1, length_um=0.03)
    with pytest.raises(Tsmc28ModelError, match="bin"):
        _card("nmos", bin_selector="not_a_bin", width_um=1, length_um=0.03)
    # The device wrapper raises the same class.
    with pytest.raises(Tsmc28ModelError, match="corner"):
        Tsmc28NativeNfet(W=1.0, L=0.03, corner="bad")
