"""Pole/zero analysis on circuits with closed-form roots."""
import math

import numpy as np
import pytest

from circuitopt.analysis.ac_solver import ac_solve
from circuitopt.analysis.pole_zero import phase_budget, pole_zero, response_from_roots
from circuitopt.circuit.topology import Topology

FREQS = np.geomspace(1.0, 1e10, 201)


def _two_stage(gm2=1e-3):
    """CTRL -gm1-> N1 (R1||C1) -gm2-> OUT (R2||C2), plus Cff from N1 to OUT."""
    return Topology(
        solved=["N1", "OUT"], devices=[],
        rails={"VDD": "VDD", "GND": 0.0, "CTRL": "VCTRL"},
        vccs=[("G1", "N1", "GND", "CTRL", "GND", 1e-3),
              ("G2", "OUT", "GND", "N1", "GND", gm2)],
        resistors=[("R1", "N1", "GND", 1e4), ("R2", "OUT", "GND", 1e5)],
        capacitors=[("C1", "N1", "GND", 1e-12), ("C2", "OUT", "GND", 1e-12)],
        ac_drives={"CTRL": 1.0},
        outputs=("OUT",),
    )


def test_cascaded_rc_poles_and_node_attribution():
    ac = ac_solve({}, {"VDD": 1.0, "VCTRL": 0.0}, FREQS, topo=_two_stage())
    pz = pole_zero(ac)
    f = sorted(r["f_hz"] for r in pz["poles"])
    assert f == pytest.approx([1 / (2 * math.pi * 1e5 * 1e-12),
                               1 / (2 * math.pi * 1e4 * 1e-12)], rel=1e-9)
    assert pz["zeros"] == []
    by_freq = {round(r["f_hz"]): r for r in pz["poles"]}
    low, high = by_freq[min(by_freq)], by_freq[max(by_freq)]
    assert low["nodes"][0][0] == "OUT" and low["nodes"][0][1] == pytest.approx(1.0)
    assert high["nodes"][0][0] == "N1" and high["nodes"][0][1] == pytest.approx(1.0)
    assert np.allclose(response_from_roots(pz, FREQS), ac["response"], rtol=1e-8)


def test_feedforward_capacitor_gives_rhp_zero_and_exact_phase_budget():
    """An inverting stage (VCCS sinks gm*Vc from OUT) with a bridging cap: zero at +gm/Cff (right half plane)."""
    topo = Topology(
        solved=["OUT"], devices=[],
        rails={"VDD": "VDD", "GND": 0.0, "CTRL": "VCTRL"},
        vccs=[("G1", "OUT", "GND", "CTRL", "GND", 2e-3)],
        resistors=[("RL", "OUT", "GND", 1e4)],
        capacitors=[("CL", "OUT", "GND", 1e-12), ("CF", "CTRL", "OUT", 1e-13)],
        ac_drives={"CTRL": 1.0},
        outputs=("OUT",),
    )
    ac = ac_solve({}, {"VDD": 1.0, "VCTRL": 0.0}, FREQS, topo=topo)
    pz = pole_zero(ac)
    (pole,), (zero,) = pz["poles"], pz["zeros"]
    assert pole["f_hz"] == pytest.approx(1 / (2 * math.pi * 1e4 * 1.1e-12), rel=1e-9)
    assert zero["rhp"] and zero["f_hz"] == pytest.approx(2e-3 / 1e-13 / (2 * math.pi), rel=1e-9)
    assert np.allclose(response_from_roots(pz, FREQS), ac["response"], rtol=1e-8)
    f = 1e9
    h = ac["response"]
    phase_drop = -math.degrees(np.unwrap(np.angle(h))[np.searchsorted(FREQS, f)]
                               - np.angle(h[0]))
    budget = phase_budget(pz, FREQS[np.searchsorted(FREQS, f)])
    assert sum(r["lag_deg"] for r in budget) == pytest.approx(phase_drop, abs=1e-3)


def test_pole_zero_needs_in_process_result():
    with pytest.raises(ValueError, match="in-process AC result"):
        pole_zero({"freqs": FREQS})
