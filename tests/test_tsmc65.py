"""TSMC65N native adapter semantics and licensed-PDK smoke tests."""
from __future__ import annotations

import os

import numpy as np
import pytest


def _inverter_spec():
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    return circuit_from_dict({
        "name": "tsmc65_inverter",
        "solved": ["OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "IN": 0.0},
        "devices": [
            {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND",
             "W": 1.0, "L": 0.06},
            {"name": "MP", "drain": "OUT", "gate": "IN", "source": "VDD",
             "W": 2.0, "L": 0.06},
        ],
        "models": {
            "MN": {"pdk": "tsmc65n", "model": "nmos",
                   "section": "inherit", "bin": "auto", "voltage": "2.5V"},
            "MP": {"pdk": "tsmc65n", "model": "pmos",
                   "section": "inherit", "bin": "auto", "voltage": "2.5V",
                   "vb": 2.5},
        },
        "bias": {"VDD": 2.5},
        "outputs": ["OUT"],
        "load_caps": [["OUT", "GND", 2e-15]],
        "transient_inputs": {"MN": "vin", "MP": "vin"},
        "dc_guesses": [{"OUT": 2.5}],
    })


def test_pdk_is_registered():
    from circuitopt import list_pdks, registered_models

    assert "tsmc65n" in list_pdks()
    assert {"tsmc65n.nmos", "tsmc65n.pmos"} <= set(registered_models())


def test_model_root_resolution_handles_project_local_payload(tmp_path, monkeypatch):
    # Hermetic: lay out the delivery under a stand-in project root instead of
    # relying on a licensed payload being present (CI has none).
    from circuitopt import toolchain

    hspice = tmp_path / "PDK" / "tsmc65n" / "models" / "online" / "2.5V" / "hspice"
    hspice.mkdir(parents=True)
    (hspice / "crn65lp_2d5_lk_v1d7.l").write_text("* stub\n")
    for name in ("TSMC65_MODEL_DIR", "TSMC65_PDK_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PDK_ROOT", str(tmp_path / "no-pdk-root"))
    monkeypatch.setattr(toolchain, "PROJECT_ROOT", str(tmp_path))

    assert toolchain.tsmc65_model_dir("2.5V") == str(hspice)


def test_real_tsmc65_inverter_transient_when_pdk_is_configured(monkeypatch):
    from circuitopt.toolchain import tsmc65_model_dir

    model = os.path.join(tsmc65_model_dir("2.5V"), "crn65lp_2d5_lk_v1d7.l")
    if not os.path.isfile(model):
        pytest.skip("set TSMC65_MODEL_DIR for licensed-PDK integration")

    from circuitopt.analysis.transient_solver import transient

    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/an/executable")
    spec = _inverter_spec()
    tgrid = np.linspace(0.0, 1.0e-9, 101)
    vin = np.where(tgrid < 0.2e-9, 0.0, 2.5)
    result = transient(
        spec.sizes, spec.bias, tgrid, binding=spec.binding(), inputs={"vin": vin},
        corner="tt", integration_method="gear2", max_step=2e-12)
    out = result["nodes"]["OUT"]
    assert result["backend"] == "bsim4_native"
    assert result["bsim4_native_transient"] is True
    assert result["bsim4_rust_transient"] is True
    assert result["nfail"] == 0
    assert out[0] > 2.4 and out[-1] < 0.05
    assert np.all(np.isfinite(out))
