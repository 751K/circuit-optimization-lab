"""Mapping a parsed Spectre netlist onto a CircuitOpt circuit dict."""
from __future__ import annotations

import pytest

from circuitopt.spice.spectre_import import (
    SpectreImportError,
    infer_rails,
    net_path,
    select_block,
    spectre_to_circuit,
)
from circuitopt.spice.spectre_netlist import parse_spectre_netlist


def _netlist(text: str):
    return parse_spectre_netlist(text, path="unit.scs")


SIMPLE = """
simulator lang=spectre
global 0
m1 (OUT IN 0 0) nch_hvt l=6e-08 w=6e-07 nf=1 m=1 ad=6e-14 sa=9.55e-07
m2 (OUT IN VDD VDD) pch_hvt l=6e-08 w=1.2e-06 nf=1 m=1
r1 (OUT LOAD) resistor r=189.924
c1 (LOAD 0) capacitor c=1e-14
"""


def test_geometry_is_converted_from_metres_to_micrometres():
    circuit = spectre_to_circuit(_netlist(SIMPLE), name="inv").circuit
    nmos = next(d for d in circuit["devices"] if d["name"] == "m1")
    assert nmos["W"] == pytest.approx(0.6)
    assert nmos["L"] == pytest.approx(0.06)


def test_terminals_map_as_drain_gate_source_with_bulk_becoming_a_rail():
    circuit = spectre_to_circuit(_netlist(SIMPLE), name="inv").circuit
    pmos = next(d for d in circuit["devices"] if d["name"] == "m2")
    assert (pmos["drain"], pmos["gate"], pmos["source"]) == ("OUT", "IN", "VDD")
    assert "bulk" not in pmos
    assert circuit["models"]["m2"]["bulk_rail"] == "VDD"


def test_the_foundry_model_name_is_carried_through_not_flattened_to_polarity():
    # An ADC comparator built from HVT devices must not silently become
    # standard-Vt; the binding keeps the master the netlist actually named.
    circuit = spectre_to_circuit(_netlist(SIMPLE), name="inv").circuit
    assert circuit["models"]["m1"]["model"] == "nch_hvt"
    assert circuit["models"]["m2"]["model"] == "pch_hvt"


def test_rails_are_inferred_by_name_and_ground_gets_zero_volts():
    netlist = _netlist(SIMPLE)
    assert infer_rails(netlist) == ("0", "VDD")
    circuit = spectre_to_circuit(netlist, name="inv", supply_v=1.2).circuit
    assert circuit["rails"] == {"0": 0.0, "VDD": 1.2}
    assert set(circuit["solved"]) == {"OUT", "IN", "LOAD"}


def test_a_quiet_signal_net_is_not_mistaken_for_a_rail():
    # VREF and VCM are signals to a converter, however quiet they look.
    netlist = _netlist(
        "m1 (OUT VREF 0 0) nch_hvt l=6e-08 w=6e-07\n"
        "c1 (VCM 0) capacitor c=1e-15\n"
    )
    assert infer_rails(netlist) == ("0",)


def test_explicit_rails_override_the_inference():
    circuit = spectre_to_circuit(
        _netlist(SIMPLE), name="inv", rails={"0": 0.0, "VDD": 1.05}
    ).circuit
    assert circuit["rails"] == {"0": 0.0, "VDD": 1.05}


def test_passives_carry_their_names_and_values():
    circuit = spectre_to_circuit(_netlist(SIMPLE), name="inv").circuit
    assert circuit["resistors"] == [
        {"name": "r1", "a": "OUT", "b": "LOAD", "R": pytest.approx(189.924)}]
    assert circuit["capacitors"] == [
        {"name": "c1", "a": "LOAD", "b": "0", "C": pytest.approx(1e-14)}]


def test_pruning_drops_small_couplings_and_accounts_for_every_femtofarad():
    netlist = _netlist(
        "c1 (a b) capacitor c=1e-15\n"
        "c2 (a b) capacitor c=1e-18\n"
        "c3 (b 0) capacitor c=2e-18\n"
        "m1 (a b 0 0) nch_hvt l=6e-08 w=6e-07\n"
    )
    result = spectre_to_circuit(netlist, name="rc", min_cap=1e-16)
    assert len(result.circuit["capacitors"]) == 1
    assert result.report.capacitors_pruned == 2
    assert result.report.capacitance_pruned_F == pytest.approx(3e-18)
    # The denominator is every capacitor seen, pruned ones included.
    assert result.report.capacitance_total_F == pytest.approx(1.003e-15)


def test_a_capacitor_shorting_a_net_to_itself_is_dropped_and_counted():
    netlist = _netlist(
        "c1 (a a) capacitor c=1e-15\nm1 (a b 0 0) nch_hvt l=6e-08 w=6e-07\n")
    result = spectre_to_circuit(netlist, name="rc")
    assert result.circuit.get("capacitors") is None
    assert result.report.shorted_capacitors == 1


def test_unmapped_masters_are_counted_never_silently_discarded():
    netlist = _netlist(
        "C0 (VSS net11 VSS) crtmom nv=12 nh=12 w=1e-07\n"
        "m1 (a b 0 0) nch_hvt l=6e-08 w=6e-07\n"
    )
    result = spectre_to_circuit(netlist, name="x")
    assert result.report.skipped == {"crtmom": 1}


def test_dropped_foundry_parameters_are_reported_by_name():
    result = spectre_to_circuit(_netlist(SIMPLE), name="inv")
    assert result.report.dropped_params["ad"] == 1
    assert result.report.dropped_params["sa"] == 1
    assert "ad" in result.report.summary()


def test_a_floating_bulk_is_pinned_but_warns():
    netlist = _netlist("m1 (d g s TOP2) nch_hvt l=6e-08 w=6e-07\n")
    result = spectre_to_circuit(netlist, name="x", rails={"0": 0.0})
    assert result.circuit["models"]["m1"]["vb"] == 0.0
    assert any("TOP2" in w for w in result.report.warnings)


def test_multiplicity_accepts_both_m_and_the_tsmc_multi_spelling():
    netlist = _netlist(
        "m1 (a b 0 0) nch_hvt l=6e-08 w=6e-07 m=4\n"
        "m2 (a b 0 0) nch_hvt l=6e-08 w=6e-07 multi=3\n"
    )
    devices = {d["name"]: d for d in spectre_to_circuit(netlist, name="x").circuit["devices"]}
    assert devices["m1"]["M"] == 4
    assert devices["m2"]["M"] == 3


def test_a_missing_geometry_parameter_names_the_instance_and_line():
    netlist = _netlist("m1 (a b 0 0) nch_hvt l=6e-08\n")
    with pytest.raises(SpectreImportError, match=r"m1 \(line 1\).*'w'"):
        spectre_to_circuit(netlist, name="x")


def test_a_netlist_that_is_all_rails_is_rejected_rather_than_emitted_empty():
    netlist = _netlist("c1 (VDD 0) capacitor c=1e-15\n")
    with pytest.raises(SpectreImportError, match="nothing left to solve"):
        spectre_to_circuit(netlist, name="x")


# ── block extraction ────────────────────────────────────────────────────────

BLOCK = """
simulator lang=spectre
global 0
A|M1 (A|out A|in 0 0) nch_hvt l=6e-08 w=6e-07
A|M2 (A|out A|in VDD VDD) pch_hvt l=6e-08 w=1.2e-06
B|M1 (B|out A|out 0 0) nch_hvt l=6e-08 w=6e-07
c1 (A|out A|in) capacitor c=1e-15
c2 (4:A|out B|out) capacitor c=2e-15
c3 (B|out 0) capacitor c=3e-15
r1 (A|out TOPNET) resistor r=100
"""


def test_a_block_is_selected_by_net_membership_not_instance_name():
    # Extracted parasitics are named flat (`c1`), so an instance-name filter
    # would take every transistor and not one coupling capacitor.
    selection = select_block(_netlist(BLOCK), "A")
    kept = {i.name for i in selection.netlist.instances}
    assert {"A|M1", "A|M2"} <= kept
    assert "B|M1" not in kept
    assert {"c1", "c2", "r1"} <= kept   # c2/r1 straddle, c1 is internal
    assert "c3" not in kept             # entirely inside B
    assert selection.devices == 2


def test_rcx_segment_prefixes_do_not_hide_a_net_from_its_block():
    # `4:A|out` is a segment of `A|out` and belongs to block A.
    assert net_path("4:I11|I0|net32") == "I11|I0|net32"
    selection = select_block(_netlist(BLOCK), "A")
    assert "4:A|out" in selection.internal_nets


def test_boundary_nets_are_the_ports_the_rest_of_the_chip_drove():
    selection = select_block(_netlist(BLOCK), "A")
    assert set(selection.boundary_nets) == {"0", "VDD", "B|out", "TOPNET"}
    assert selection.straddling_parasitics == 2   # c2 and r1


def test_selecting_an_absent_block_is_an_error_not_an_empty_circuit():
    with pytest.raises(SpectreImportError, match="no net belongs to block"):
        select_block(_netlist(BLOCK), "NOPE")
    with pytest.raises(SpectreImportError, match="must be non-empty"):
        select_block(_netlist(BLOCK), "  ")


def test_importing_a_block_warns_that_its_boundary_would_float():
    result = spectre_to_circuit(_netlist(BLOCK), name="a", block="A")
    assert result.report.block == "A"
    assert len(result.report.boundary_nets) == 4
    assert any("float" in w for w in result.report.warnings)


def test_boundary_v_pins_the_ports_and_rails_still_win_per_net():
    result = spectre_to_circuit(
        _netlist(BLOCK), name="a", block="A",
        rails={"0": 0.0, "VDD": 1.2}, boundary_v=0.6,
    )
    rails = result.circuit["rails"]
    assert rails["VDD"] == 1.2          # explicit rail is not overwritten
    assert rails["0"] == 0.0
    assert rails["B|out"] == 0.6        # boundary port pinned
    assert rails["TOPNET"] == 0.6
    assert "A|out" in result.circuit["solved"]


def test_a_bulk_on_a_rail_emits_both_the_rail_name_and_its_voltage():
    # The solver cross-checks `bulk_rail` against `vb`; emitting one without
    # the other is rejected as an invalid bulk supply.
    result = spectre_to_circuit(
        _netlist(BLOCK), name="a", block="A",
        rails={"0": 0.0, "VDD": 1.2}, boundary_v=0.6,
    )
    binding = result.circuit["models"]["A|M2"]
    assert binding["bulk_rail"] == "VDD"
    assert binding["vb"] == 1.2
