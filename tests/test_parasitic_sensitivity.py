"""Adjoint parasitic-capacitance sensitivities and the pre-layout error band."""
import os
from pathlib import Path

import numpy as np
import pytest

from circuitopt.analysis.ac_solver import ac_solve
from circuitopt.analysis.frequency_metrics import phase_margin, unity_gain_freq
from circuitopt.analysis.parasitic_sensitivity import (cap_sensitivity, default_budget,
                                              node_terminal_counts,
                                              parasitic_band, resolve_with_caps)
from circuitopt.circuit.topology import Topology

FREQS = np.geomspace(1.0, 1e10, 401)
BIAS = {"VDD": 1.0, "VCTRL": 0.0}


def _two_stage(extra=None):
    caps = [("C1", "N1", "GND", 1e-12), ("C2", "OUT", "GND", 1e-12)]
    if extra:
        caps.append(extra)
    return Topology(
        solved=["N1", "OUT"], devices=[],
        rails={"VDD": "VDD", "GND": 0.0, "CTRL": "VCTRL"},
        vccs=[("G1", "N1", "GND", "CTRL", "GND", 1e-3),
              ("G2", "OUT", "GND", "N1", "GND", 1e-3)],
        resistors=[("R1", "N1", "GND", 1e4), ("R2", "OUT", "GND", 1e5)],
        capacitors=caps, ac_drives={"CTRL": 1.0}, outputs=("OUT",))


@pytest.mark.parametrize("node", ["N1", "OUT"])
def test_adjoint_sensitivity_matches_finite_difference(node):
    ac = ac_solve({}, BIAS, FREQS, topo=_two_stage())
    sens = cap_sensitivity(ac)["per_node"][node]
    dc = 2e-15
    ac2 = ac_solve({}, BIAS, FREQS, topo=_two_stage(("CX", node, "GND", dc)))
    fd_fu = np.log(unity_gain_freq(FREQS, ac2["response"])
                   / unity_gain_freq(FREQS, ac["response"])) / 2
    fd_bw = np.log(ac2["bw_Hz"] / ac["bw_Hz"]) / 2
    fd_pm = (phase_margin(FREQS, ac2["response"])
             - phase_margin(FREQS, ac["response"])) / 2
    assert sens["f_unity_rel"] == pytest.approx(fd_fu, rel=0.02)
    assert sens["bw_rel"] == pytest.approx(fd_bw, rel=0.05)
    assert sens["pm_deg"] == pytest.approx(fd_pm, rel=0.05)
    assert abs(sens["Av_dc_dB"]) < 1e-9


def test_dominant_pole_sensitivity_is_closed_form():
    # The -3 dB bandwidth is close to the OUT pole 1/(R2 C2): d ln f / dC = -1/C2
    # (the N1 pole a decade higher pulls the -3 dB point ~2 % off the pole).
    ac = ac_solve({}, BIAS, FREQS, topo=_two_stage())
    sens = cap_sensitivity(ac, nodes=["OUT"])["per_node"]["OUT"]
    assert sens["bw_rel"] == pytest.approx(-1e-15 / 1e-12, rel=0.03)


def test_resolve_with_caps_equals_a_fresh_ac_solve():
    ac = ac_solve({}, BIAS, FREQS, topo=_two_stage())
    ref = ac_solve({}, BIAS, FREQS, topo=_two_stage(("CX", "N1", "GND", 50e-15)))
    out = resolve_with_caps(ac, {"N1": 50e-15})
    assert np.allclose(out["response"], ref["response"], rtol=1e-12)


def test_band_brackets_the_exact_resolve():
    topo = _two_stage()
    ac = ac_solve({}, BIAS, FREQS, topo=topo)
    assert node_terminal_counts(topo) == {"N1": 2, "OUT": 2}
    budget = default_budget(topo)
    band = parasitic_band(ac, budget)
    for metric in ("bw_Hz", "f_unity_Hz", "pm_deg"):
        row = band[metric]
        lo, hi = row["first_order"]
        for exact in (row["exact_at_min"], row["exact_at_max"]):
            assert lo - 1e-3 * abs(lo) <= exact <= hi + 1e-3 * abs(hi)
    assert band["bw_Hz"]["top_nodes"][0]["node"] == "OUT"


ROOT = Path(__file__).resolve().parents[1]


def test_tsmc28_5t_ota_mirror_node_sets_phase_margin_sensitivity():
    from circuitopt import load_circuit_json
    from circuitopt.toolchain import tsmc28_model_dir

    if not os.path.isfile(os.path.join(tsmc28_model_dir(),
                                       "cln28hpcp_1d8_elk_v1d0_2p2.l")):
        pytest.skip("TSMC28 model deck not configured")
    spec = load_circuit_json(ROOT / "examples" / "tsmc28hpcp_5t_ota.json")
    freqs = np.logspace(2, 11, 181)
    ac = ac_solve(spec.sizes, spec.bias, freqs, binding=spec.binding())
    sens = cap_sensitivity(ac)["per_node"]
    worst_pm = min(sens, key=lambda n: sens[n]["pm_deg"])
    worst_fu = min(sens, key=lambda n: sens[n]["f_unity_rel"])
    assert worst_pm == "n1" and worst_fu == "vout"
    band = parasitic_band(ac, default_budget(spec.binding().topo))
    row = band["f_unity_Hz"]
    assert row["first_order"][0] == pytest.approx(row["exact_at_max"], rel=2e-3)
