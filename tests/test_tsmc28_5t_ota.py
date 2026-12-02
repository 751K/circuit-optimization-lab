"""TSMC28 native BSIM4 versus explicit ngspice oracle on a compact 5T OTA."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from circuitopt.oracle.ngspice_char import ngspice_binary
from circuitopt.toolchain import tsmc28_model_dir


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples" / "tsmc28hpcp_5t_ota.json"
MODEL = os.path.join(
    tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")
needs_model = pytest.mark.skipif(
    not os.path.isfile(MODEL), reason="TSMC28 model deck not configured")
needs_oracle = pytest.mark.skipif(
    not os.path.isfile(MODEL) or ngspice_binary() is None,
    reason="TSMC28 model deck or ngspice oracle unavailable",
)


def test_benchmark_is_a_native_five_transistor_ota():
    from circuitopt import load_circuit_json

    spec = load_circuit_json(CONFIG)
    assert len(spec.topology.devices) == 5
    assert set(spec.model_types.values()) == {
        "tsmc28hpcp.nmos",
        "tsmc28hpcp.pmos",
    }
    assert not spec.adc


@needs_model
def test_native_5t_ota_runs_without_ngspice(monkeypatch):
    from circuitopt import ac_solve, load_circuit_json, noise_analysis

    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/an/executable")
    spec = load_circuit_json(CONFIG)
    freqs = np.logspace(3, 10, 41)
    ac = ac_solve(
        spec.sizes, spec.bias, freqs, binding=spec.binding(), corner="tt")
    noise = noise_analysis(
        spec.sizes, spec.bias, freqs, binding=spec.binding(), corner="tt",
        ac_result=ac)
    assert ac is not None and noise is not None
    assert 30.0 < ac["Av_dc_dB"] < 40.0
    assert 0.4 < ac["dc_op"]["vout"] < 0.5
    assert np.all(np.isfinite(noise["out_psd"]))


@needs_model
def test_native_5t_ota_periodic_noise_uses_terminal_matrix_path():
    from circuitopt import ac_solve, load_circuit_json, noise_analysis
    from circuitopt.analysis.pnoise_solver import pnoise_solve

    spec = load_circuit_json(CONFIG)
    freqs = np.array([1e3, 1e5, 1e7])
    ac = ac_solve(
        spec.sizes, spec.bias, freqs,
        binding=spec.binding(), corner="tt")
    noise = noise_analysis(
        spec.sizes, spec.bias, freqs,
        binding=spec.binding(), corner="tt", ac_result=ac)
    # PNoise solves on the orbit's own steps, so the "orbit" grid has to
    # resolve the highest noise frequency (10 MHz): 1.25 ps steps.
    period = 1e-11
    t = np.linspace(0.0, period, 9)
    dc_vector = np.array([
        ac["dc_op"][name] for name in spec.topology.solved])
    pss = {
        "topology": spec.topology,
        "t": t,
        "period": period,
        "nodes": {
            name: np.full(len(t), ac["dc_op"][name])
            for name in spec.topology.solved
        },
        "inputs": {},
        "bias": spec.bias,
        "model_types": spec.model_types,
        "device_kwargs": spec.device_kwargs,
        "all_sizes": spec.sizes,
        "all_nf": spec.nf,
        "x0": dc_vector,
        "corner": "tt",
    }
    pnoise = pnoise_solve(
        spec.sizes,
        spec.bias,
        freqs,
        pss_result=pss,
        nf=spec.nf,
        corner="tt",
        max_sideband=0,
        gains=np.ones_like(freqs),
        lti_fast_path=False,
        cache_linearization=False,
    )
    assert pnoise["pnoise_terminal_noise_source_count"] == 5
    # Terminal-noise sources fold in Python by design (the compiled fold takes
    # node-index adjoints only); the retired numba fold key is gone (R7).
    assert "pnoise_numba_fold_used" not in pnoise
    assert pnoise["pnoise_rust_fold_used"] is False
    # The periodic path linearizes the engine's own re-run of the orbit. This
    # static "orbit" is ac_solve's DC point, which the engine's DC accepts on a
    # KCL residual below 1e-10 A; the high-impedance output then sits ~1e-6 V
    # from the exact equilibrium the re-run settles to.
    np.testing.assert_allclose(
        pnoise["out_psd"], noise["out_psd"], rtol=2e-5)


@pytest.mark.ngspice_oracle
@needs_oracle
def test_native_5t_ota_matches_ngspice_ac_and_noise():
    from circuitopt import ac_solve, load_circuit_json, noise_analysis
    from circuitopt.oracle.engine_crosscheck import ensure_oracle_registered
    from circuitopt.oracle.ngspice_ac import ac_ngspice, ac_response, noise_ngspice

    spec = load_circuit_json(CONFIG)
    # The oracle deck instantiates the macros with w/l/nf only (the deck's own
    # defaults), so the native side is pinned to the same macro layout.
    for kwargs in spec.device_kwargs.values():
        kwargs["layout"] = "macro"
    # The tsmc28hpcp_ngspice classes register on import of circuitopt.oracle.tsmc28_model
    # and nothing in the import graph pulls it in; renaming the models without
    # this leaves them unregistered and the deck falls through to the FreePDK45
    # renderer.
    ensure_oracle_registered("tsmc28hpcp")
    oracle_models = {
        name: model.replace("tsmc28hpcp.", "tsmc28hpcp_ngspice.")
        for name, model in spec.model_types.items()
    }
    shared = dict(
        topo=spec.topology,
        nf=spec.nf,
        model_types=oracle_models,
        device_kwargs=spec.device_kwargs,
        corner="tt",
        x0_guess=spec.topology.dc_guesses[0],
    )
    oracle_ac = ac_ngspice(
        spec.sizes, spec.bias,
        acmag={"vinp": (0.5, 0.0), "vinn": (0.5, 180.0)},
        fstart=1e3, fstop=1e10, points=8, out_nodes=["vout"], **shared)
    native_ac = ac_solve(
        spec.sizes, spec.bias, oracle_ac["freq"],
        binding=spec.binding(), corner="tt")
    native_h = native_ac["response"]
    oracle_h = ac_response(oracle_ac, "vout", vin=1.0)
    np.testing.assert_allclose(
        np.abs(native_h), np.abs(oracle_h), rtol=0.01, atol=1e-8)

    oracle_noise = noise_ngspice(
        spec.sizes, spec.bias, out="vout", src="vinp",
        fstart=1e3, fstop=1e10, points=8, band=(1e3, 1e10), **shared)
    native_noise = noise_analysis(
        spec.sizes, spec.bias, oracle_noise["freq"],
        binding=spec.binding(), corner="tt")
    native_rms = np.sqrt(np.trapezoid(
        native_noise["out_psd"], oracle_noise["freq"]))
    assert native_rms == pytest.approx(oracle_noise["onoise_rms"], rel=0.02)


def _single_device(polarity, nf, layout=None, instance=None):
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    model = {"pdk": "tsmc28hpcp", "model": polarity, "section": "inherit", "bin": "auto"}
    if layout:
        model["layout"] = layout
    if instance:
        model["instance"] = instance
    if polarity == "nmos":
        device = {"name": "M1", "drain": "OUT", "gate": "GATE", "source": "GND"}
        load, vg = ["RLOAD", "VDD", "OUT", 5e3], 0.5
    else:
        model["vb"] = 0.9
        device = {"name": "M1", "drain": "OUT", "gate": "GATE", "source": "VDD"}
        load, vg = ["RLOAD", "OUT", "GND", 5e3], 0.4
    device.update({"W": 2.0, "L": 0.05, "NF": nf})
    return circuit_from_dict({
        "name": "t28_single", "solved": ["OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "GATE": "VG"},
        "devices": [device], "models": {"M1": model},
        "bias": {"VDD": 0.9, "VG": vg}, "outputs": ["OUT"],
        "resistors": [load], "capacitors": [["CL", "OUT", "GND", 1e-13]],
        "dc_guesses": [{"OUT": 0.45}]})


@needs_oracle
@pytest.mark.parametrize("polarity,nf,layout,instance", [
    ("nmos", 4, None, None),
    # Single-finger Virtuoso PMOS: the pch_mac LOD term with a negative pwr()
    # base, which plain ngspice evaluated without its sign (+4.4 mV).
    ("pmos", 1, None, None),
    ("nmos", 2, "macro", {"sa": 2e-7, "sb": 2e-7}),
])
def test_ngspice_oracle_dc_matches_native_layout(polarity, nf, layout, instance):
    """The oracle deck carries the same layout/instance parameters as the native
    card (default Virtuoso LDE), so the two engines agree on the DC point."""
    from circuitopt.analysis.ac_solver import ac_solve
    from circuitopt.oracle.engine_crosscheck import ensure_oracle_registered
    from circuitopt.analysis.transient_solver import transient

    ensure_oracle_registered("tsmc28hpcp")
    spec = _single_device(polarity, nf, layout, instance)
    binding = spec.binding()
    native = ac_solve(spec.sizes, spec.bias, np.array([1.0]),
                      binding=binding)["dc_op"]["OUT"]
    oracle_types = {name: kind.replace("tsmc28hpcp.", "tsmc28hpcp_ngspice.")
                    for name, kind in binding.model_types.items()}
    deck = transient(spec.sizes, spec.bias, np.linspace(0.0, 1e-9, 3),
                     binding=binding, model_types=oracle_types)["nodes"]["OUT"][-1]
    assert deck == pytest.approx(native, abs=1e-4)


@needs_model
def test_macro_parameters_follow_layout():
    from circuitopt.pdk import tsmc28 as lib

    assert lib.macro_parameters("pmos", width_um=2.0, length_um=0.05,
                                layout="macro") == {}
    virtuoso = lib.macro_parameters("pmos", width_um=2.0, length_um=0.05, nf=1)
    # Every value is numeric, including the CDF's sapb expression.
    assert virtuoso["sa"] == pytest.approx(75e-9)
    assert isinstance(virtuoso["sapb"], float) and virtuoso["sapb"] > 0
    override = lib.macro_parameters("nmos", width_um=1.0, length_um=0.1,
                                    layout="macro", instance={"sa": 2e-7})
    assert override == {"sa": pytest.approx(2e-7)}


def test_oracle_preamble_redefines_pwr_with_hspice_sign():
    from circuitopt.oracle.tsmc28_model import _HSPICE_PWR, _param_text

    assert _HSPICE_PWR.startswith(".func pwr(x,y)")
    assert _param_text({"sb": 1e-7, "sa": 2e-7}) == " sa=1.9999999999999999e-07 sb=9.9999999999999995e-08"
