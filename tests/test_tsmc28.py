"""TSMC28HPC+ adapter semantics and optional licensed-PDK integration."""
from __future__ import annotations

import os
import numpy as np
import pytest


def _inverter_spec(*, oracle=False):
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    if oracle:
        import circuitopt.oracle.tsmc28_model  # noqa: F401 - registers oracle adapter
    prefix = "tsmc28hpcp_ngspice" if oracle else "tsmc28hpcp"
    # The oracle render tests run against a one-line fake deck, which cannot
    # elaborate the Virtuoso layout values; "macro" layout needs no deck.
    layout = {"layout": "macro"} if oracle else {}
    return circuit_from_dict({
        "name": "tsmc28_inverter",
        "solved": ["OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "IN": 0.0},
        "devices": [
            {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND",
             "W": 1.0, "L": 0.03},
            {"name": "MP", "drain": "OUT", "gate": "IN", "source": "VDD",
             "W": 2.0, "L": 0.03},
        ],
        "models": {
            "MN": {"pdk": prefix, "model": "nmos",
                   "section": "inherit", "bin": "auto", **layout},
            "MP": {"pdk": prefix, "model": "pmos",
                   "section": "inherit", "bin": "auto", "vb": 0.9, **layout},
        },
        "bias": {"VDD": 0.9},
        "outputs": ["OUT"],
        "load_caps": [["OUT", "GND", 2e-15]],
        "transient_inputs": {"MN": "vin", "MP": "vin"},
        "dc_guesses": [{"OUT": 0.9}],
    })


def _fake_model_dir(tmp_path, monkeypatch):
    model_dir = tmp_path / "models" / "hspice"
    model_dir.mkdir(parents=True)
    (model_dir / "cln28hpcp_1d8_elk_v1d0_2p2.l").write_text("* fake\n", encoding="ascii")
    monkeypatch.setenv("TSMC28_MODEL_DIR", str(model_dir))
    return model_dir


def test_pdk_is_registered():
    from circuitopt import list_pdks, registered_models

    assert "tsmc28hpcp" in list_pdks()
    assert {"tsmc28hpcp.nmos", "tsmc28hpcp.pmos"} <= set(registered_models())


def test_model_root_resolution_handles_outer_delivery(tmp_path, monkeypatch):
    from circuitopt.toolchain import tsmc28_model_dir

    monkeypatch.delenv("TSMC28_MODEL_DIR", raising=False)
    root = tmp_path / "delivery"
    model_dir = root / "iPDK_version" / "models" / "hspice"
    model_dir.mkdir(parents=True)
    (model_dir / "cln28hpcp_1d8_elk_v1d0_2p2.l").write_text("* fake\n", encoding="ascii")
    monkeypatch.setenv("TSMC28_PDK_ROOT", str(root))
    assert tsmc28_model_dir() == str(model_dir)


@pytest.mark.ngspice_oracle
def test_adapter_renders_library_closure_and_macro_instances(tmp_path, monkeypatch):
    _fake_model_dir(tmp_path, monkeypatch)
    from circuitopt.oracle.ngspice_transient import render_ngspice_transient_netlist

    spec = _inverter_spec(oracle=True)
    rendered = render_ngspice_transient_netlist(
        spec.sizes, spec.bias, np.array([0.0, 1e-9]), topo=spec.topology,
        output_path=str(tmp_path / "wave.dat"), nf={"MN": 2, "MP": 4},
        inputs={"vin": np.array([0.0, 0.9])}, corner="SF",
        model_types=spec.model_types, device_kwargs=spec.device_kwargs,
        mismatch={"MN": 0.01}, op_devices=("MN", "MP"),
    )
    deck = rendered.netlist
    assert [line.rsplit(" ", 1)[-1] for line in deck.splitlines() if line.startswith(".lib")] == [
        "setup", "sf", "global", "total", "stat"]
    assert "XMN n_OUT n_gate_MN 0 0 nch_mac w=1u l=0.029999999999999999u nf=2 _delvto=0.01" in deck
    assert "XMP n_OUT n_gate_MP n_VDD n_VDD pch_mac" in deck
    assert rendered.command_args == ("-D", "ngbehavior=hsa")
    assert rendered.process == "TSMC28HPC+"
    assert rendered.op_vectors == tuple(
        (name, variable)
        for name in ("MN", "MP")
        for variable in ("vds", "vgs", "vdsat", "id", "gm", "gds")
    )
    assert "@m.xmn.main[vds]" in deck
    assert "@m.xmp.main[gds]" in deck


@pytest.mark.ngspice_oracle
def test_device_multiplicity_renders_m_parameter(tmp_path, monkeypatch):
    """A device dict "M" field must reach the deck as ``m=<int>`` (via
    Topology.device_mult -> render_devices), and M=1/absent must stay
    byte-identical to a deck that never heard of multiplicity."""
    _fake_model_dir(tmp_path, monkeypatch)
    from circuitopt.circuit.circuit_loader import circuit_from_dict
    from circuitopt.oracle.ngspice_transient import render_ngspice_transient_netlist

    def render(with_m):
        raw = {
            "name": "tsmc28_mult", "solved": ["OUT"],
            "rails": {"VDD": "VDD", "GND": 0.0, "IN": 0.0},
            "devices": [
                {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND",
                 "W": 1.0, "L": 0.03, **({"M": 3} if with_m else {})},
                {"name": "MP", "drain": "OUT", "gate": "IN", "source": "VDD",
                 "W": 2.0, "L": 0.03, **({"M": 1} if with_m else {})},
            ],
            # "macro": the fake deck cannot elaborate Virtuoso layout values.
            "models": {"MN": {"pdk": "tsmc28hpcp_ngspice", "model": "nmos", "section": "inherit", "bin": "auto", "layout": "macro"},
                       "MP": {"pdk": "tsmc28hpcp_ngspice", "model": "pmos", "section": "inherit", "bin": "auto", "vb": 0.9, "layout": "macro"}},
            "bias": {"VDD": 0.9}, "outputs": ["OUT"],
            "load_caps": [["OUT", "GND", 2e-15]],
            "transient_inputs": {"MN": "vin", "MP": "vin"},
            "dc_guesses": [{"OUT": 0.9}],
        }
        spec = circuit_from_dict(raw)
        return render_ngspice_transient_netlist(
            spec.sizes, spec.bias, np.array([0.0, 1e-9]), topo=spec.topology,
            output_path=str(tmp_path / "wave.dat"),
            inputs={"vin": np.array([0.0, 0.9])},
            model_types=spec.model_types, device_kwargs=spec.device_kwargs,
        ).netlist

    with_m, without_m = render(True), render(False)
    assert "XMN n_OUT n_gate_MN 0 0 nch_mac w=1u l=0.029999999999999999u nf=1 m=3" in with_m
    mp_lines = [ln for ln in with_m.splitlines() if ln.startswith("XMP")]
    assert mp_lines and " m=" not in mp_lines[0]          # M=1 renders bare
    assert without_m == with_m.replace(" m=3", "")        # only delta is the m=


@pytest.mark.ngspice_oracle
def test_transient_rejects_unknown_operating_point_device(tmp_path, monkeypatch):
    _fake_model_dir(tmp_path, monkeypatch)
    from circuitopt.oracle.ngspice_transient import render_ngspice_transient_netlist

    spec = _inverter_spec(oracle=True)
    with pytest.raises(ValueError, match="op_devices references unknown devices: MISSING"):
        render_ngspice_transient_netlist(
            spec.sizes, spec.bias, np.array([0.0, 1e-9]), topo=spec.topology,
            output_path=str(tmp_path / "wave.dat"),
            inputs={"vin": np.array([0.0, 0.9])}, model_types=spec.model_types,
            device_kwargs=spec.device_kwargs, op_devices=("MISSING",),
        )


@pytest.mark.ngspice_oracle
def test_transient_uic_renders_initial_conditions(tmp_path, monkeypatch):
    _fake_model_dir(tmp_path, monkeypatch)
    from circuitopt.oracle.ngspice_transient import render_ngspice_transient_netlist

    spec = _inverter_spec(oracle=True)
    rendered = render_ngspice_transient_netlist(
        spec.sizes, spec.bias, np.array([0.0, 1e-9]), topo=spec.topology,
        output_path=str(tmp_path / "wave.dat"),
        inputs={"vin": np.array([0.0, 0.9])}, model_types=spec.model_types,
        device_kwargs=spec.device_kwargs, V0=np.array([0.3]), uic=True,
    )
    assert ".ic v(n_OUT)=0.29999999999999999" in rendered.netlist
    assert " uic\n" in rendered.netlist
    assert ".nodeset " not in rendered.netlist


@pytest.mark.ngspice_oracle
def test_adapter_rejects_mixed_process_deck(tmp_path, monkeypatch):
    _fake_model_dir(tmp_path, monkeypatch)
    from circuitopt.oracle.ngspice_transient import render_ngspice_transient_netlist

    spec = _inverter_spec(oracle=True)
    models = dict(spec.model_types)
    models["MP"] = "freepdk45.pmos"
    with pytest.raises(NotImplementedError, match="one ngspice process adapter"):
        render_ngspice_transient_netlist(
            spec.sizes, spec.bias, np.array([0.0, 1e-9]), topo=spec.topology,
            output_path=str(tmp_path / "wave.dat"), inputs={"vin": np.array([0.0, 0.9])},
            model_types=models, device_kwargs=spec.device_kwargs)


@pytest.mark.ngspice_oracle
def test_tsmc_capacitance_signs_are_normalized():
    from circuitopt.oracle.tsmc28_model import TSMC28HPCP_ADAPTER

    raw = np.array([-2e-16, 3e-17])
    np.testing.assert_array_equal(
        TSMC28HPCP_ADAPTER.normalize_op_data("cgd", raw),
        np.array([-2e-16, -3e-17]))


def test_real_tsmc28_inverter_transient_when_pdk_is_configured(monkeypatch):
    from circuitopt.toolchain import tsmc28_model_dir

    model = os.path.join(tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")
    if not os.path.isfile(model):
        pytest.skip("set TSMC28_MODEL_DIR for licensed-PDK integration")

    from circuitopt.analysis.transient_solver import transient

    monkeypatch.setenv("NGSPICE_BIN", "/definitely/not/an/executable")
    spec = _inverter_spec()
    tgrid = np.linspace(0.0, 0.4e-9, 81)
    vin = np.where(tgrid < 0.1e-9, 0.0, 0.9)
    result = transient(
        spec.sizes, spec.bias, tgrid, binding=spec.binding(), inputs={"vin": vin},
        corner="tt", integration_method="gear2", max_step=1e-12)
    out = result["nodes"]["OUT"]
    assert result["backend"] == "bsim4_native"
    assert result["bsim4_native_transient"] is True
    # v2.0.0 (R7): rust is the only engine; the retired numba flags are gone.
    assert "numba_grid_solver" not in result
    assert "bsim4_numba_transient" not in result
    assert result["bsim4_rust_transient"] is True
    assert result["nfail"] == 0
    assert out[0] > 0.85 and out[-1] < 0.05
    assert np.all(np.isfinite(out))


# Layout-dependent parameters a Virtuoso schematic (TSMC N28 HPC+ PDK) netlisted
# for an nch_mac l=30n w=500n nf=1 instance.
_VIRTUOSO_NCH_500N = {
    "sd": "100n", "ad": 3.75e-14, "as": 3.75e-14, "pd": "1.15u", "ps": "1.15u",
    "nrd": 0.662935, "nrs": 0.662935, "sa": "75.0n", "sb": "75.0n",
    "sa1": "75.0n", "sa2": "75.0n", "sa3": "75.0n", "sa4": "75.0n",
    "sb1": "75.0n", "sb2": "75.0n", "sb3": "75.0n", "spa": "100n",
    "spa1": "100n", "spa2": "100n", "spa3": "100n", "sap": "91.9776n",
    "sapb": "114.444n", "spba": "115.715n", "spba1": "117.043n", "dfm_flag": 0,
    "spmt": 1.11111e15, "spomt": 0, "spomt1": 1.11111e60, "spmb": 1.11111e15,
    "spomb": 0, "spomb1": 1.11111e60,
}


def test_real_tsmc28_instance_overrides_pass_netlisted_lde_through():
    from circuitopt.toolchain import tsmc28_model_dir

    if not os.path.isfile(os.path.join(tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")):
        pytest.skip("set TSMC28_MODEL_DIR for licensed-PDK integration")
    from circuitopt.pdk.tsmc28 import Tsmc28ModelError, Tsmc28NativeNfet

    default = Tsmc28NativeNfet(W=0.5, L=0.03, layout="macro")
    virtuoso = Tsmc28NativeNfet(W=0.5, L=0.03, layout="macro",
                                instance=_VIRTUOSO_NCH_500N)
    plain, passed = default.instance_card.parameters, virtuoso.instance_card.parameters
    assert passed["sa"] < plain["sa"]      # 75 nm vs saref
    assert passed["sd"] > plain["sd"]      # 100 nm vs 2*dmcg
    assert dict(virtuoso.card.instance_overrides)["sa"] == pytest.approx(75e-9)
    ratio = virtuoso.get_Idc(0.0, 0.45, 0.45) / default.get_Idc(0.0, 0.45, 0.45)
    # sa = 75 nm (vs saref) and spa = 100 nm cut the current by ~19 %.
    assert ratio == pytest.approx(0.814, abs=0.01)
    numeric = {k: (float(v[:-1]) * 1e-9 if isinstance(v, str) and v.endswith("n")
                   else float(v[:-1]) * 1e-6 if isinstance(v, str) else v)
               for k, v in _VIRTUOSO_NCH_500N.items()}
    same = Tsmc28NativeNfet(W=0.5, L=0.03, layout="macro", instance=numeric)
    assert same.get_Idc(0.0, 0.45, 0.45) == pytest.approx(virtuoso.get_Idc(0.0, 0.45, 0.45))
    # The generated (default) layout lands within the nrd/nrs gap (~0.6 %).
    generated = Tsmc28NativeNfet(W=0.5, L=0.03)
    assert generated.get_Idc(0.0, 0.45, 0.45) == pytest.approx(
        virtuoso.get_Idc(0.0, 0.45, 0.45), rel=0.01)
    with pytest.raises(Tsmc28ModelError, match="not a parameter"):
        Tsmc28NativeNfet(W=0.5, L=0.03, instance={"saa": 1e-7})
    with pytest.raises(Tsmc28ModelError, match="W/L/NF"):
        Tsmc28NativeNfet(W=0.5, L=0.03, instance={"nf": 2})


# (finger width nm, nf) -> values a TSMC N28 HPC+ Virtuoso schematic netlisted
# for core nch_mac/pch_mac at L = 30 nm (they do not depend on the flavour).
_VIRTUOSO_LDE = {
    (500, 1): dict(sa=75e-9, sa1=75e-9, sa2=75e-9, sa3=75e-9, sa4=75e-9,
                   sap=91.9776e-9, sapb=114.444e-9, **{"as": 3.75e-14},
                   ad=3.75e-14, ps=1.15e-6, pd=1.15e-6),
    (500, 2): dict(sa=112.742e-9, sa1=93.6047e-9, sa2=112.078e-9, sa3=163.715e-9,
                   sa4=110.059e-9, sap=104.359e-9, sapb=125.813e-9, **{"as": 7.5e-14},
                   ad=5e-14, ps=2.3e-6, pd=1.2e-6),
    (250, 6): dict(sa=239.369e-9, sa1=135.441e-9, sa2=227.889e-9, sa3=422.265e-9,
                   sa4=228.196e-9, sap=132.843e-9, sapb=150.777e-9, **{"as": 8.75e-14},
                   ad=7.5e-14, ps=2.7e-6, pd=2.1e-6),
    (500, 10): dict(sa=349.754e-9, sa1=161.047e-9, sa2=316.499e-9, sa3=575.493e-9,
                    sa4=331.707e-9, sap=150.407e-9, sapb=165.494e-9, **{"as": 2.75e-13},
                    ad=2.5e-13, ps=7.1e-6, pd=6e-6),
    (500, 40): dict(sa=1038.54e-9, sa1=257.328e-9, sa2=718.772e-9, sa3=1056.25e-9,
                    sa4=982.7e-9, sap=215.859e-9, sapb=216.999e-9, **{"as": 1.025e-12},
                    ad=1e-12, ps=25.1e-6, pd=24e-6),
}


def test_virtuoso_layout_reproduces_netlisted_values():
    """The Virtuoso layout generator (pure geometry, ``co-pdk``'s
    ``virtuoso_lde``; its full table is a Rust unit test) feeds the macro
    exactly the values a Virtuoso schematic netlists."""
    from circuitopt.toolchain import tsmc28_model_dir

    if not os.path.isfile(os.path.join(tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")):
        pytest.skip("set TSMC28_MODEL_DIR for licensed-PDK integration")
    from circuitopt.pdk.tsmc28 import macro_parameters

    for (fw_nm, nf), expected in sorted(_VIRTUOSO_LDE.items()):
        got = macro_parameters("nmos", width_um=fw_nm * 1e-3 * nf, length_um=0.03, nf=nf)
        for name in ("sa", "sa1", "sa2", "sa3", "sa4", "as", "ad", "ps", "pd"):
            assert got[name] == pytest.approx(expected[name], rel=1e-5), name
        assert got["sb"] == got["sa"] and got["sb3"] == got["sa3"]
        assert got["sd"] == pytest.approx(100e-9)
        # sapb is the CDF's own expression, evaluated in the macro scope.
        assert got["sapb"] == pytest.approx(expected["sapb"], rel=1e-5)
    assert macro_parameters("nmos", width_um=0.5, length_um=0.03, layout="macro") == {}


def test_real_tsmc28_virtuoso_layout_matches_the_macro_with_netlisted_values():
    """sap/sapb are left to the macro (sapb via the CDF's own expression); the
    whole card must equal the one built from the netlisted values."""
    from circuitopt.toolchain import tsmc28_model_dir

    if not os.path.isfile(os.path.join(tsmc28_model_dir(), "cln28hpcp_1d8_elk_v1d0_2p2.l")):
        pytest.skip("set TSMC28_MODEL_DIR for licensed-PDK integration")
    from circuitopt.pdk.tsmc28 import Tsmc28ModelError, Tsmc28NativeNfet, Tsmc28NativePfet

    # The generated layout lands on the BSIM instance exactly as the
    # netlisted values do (the macro passes its diffusion geometry through).
    for (fw_nm, nf), expected in sorted(_VIRTUOSO_LDE.items()):
        params = Tsmc28NativeNfet(W=fw_nm * 1e-3 * nf, L=0.03, NF=nf).instance_card.parameters
        for name in ("sa", "as", "ad", "ps", "pd"):
            if name in params:
                assert params[name] == pytest.approx(expected[name], rel=1e-5), name
        assert params["sa"] == pytest.approx(expected["sa"], rel=1e-5)
    card = Tsmc28NativePfet(W=3.0, L=0.03, NF=6, layout="virtuoso").instance_card
    plain = Tsmc28NativePfet(W=3.0, L=0.03, NF=6, layout="macro").instance_card
    assert card.parameters["sa"] != plain.parameters["sa"]
    with pytest.raises(Tsmc28ModelError, match="layout"):
        Tsmc28NativeNfet(W=0.5, L=0.03, layout="wrapper")
