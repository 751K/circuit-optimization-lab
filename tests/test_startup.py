"""circuitopt.analysis.startup.power_up on an RC divider (closed form, no PDK)."""
import pytest

from circuitopt.analysis.startup import power_up


def divider(c_out=1e-12):
    return {
        "name": "rc_divider", "solved": ["OUT"], "rails": {"VDD": "VDD", "GND": 0.0},
        "devices": [], "bias": {"VDD": 1.2}, "outputs": ["OUT"],
        "resistors": [["RT", "VDD", "OUT", 1e4], ["RB", "OUT", "GND", 1e4]],
        "capacitors": [["CO", "OUT", "GND", c_out]],
    }


def test_divider_settles_to_its_dc_point():
    r = power_up(divider(), nodes=["OUT"], t_ramp=1e-9, t_stop=200e-9, n_points=401)
    assert r["dc"]["OUT"] == pytest.approx(0.6, rel=1e-6)
    assert r["final"]["OUT"] == pytest.approx(0.6, abs=1e-4)
    assert r["started"]
    assert r["nodes"]["OUT"][0] == pytest.approx(0.0, abs=1e-9)   # starts from all-off


def test_a_run_shorter_than_the_settling_time_is_not_started():
    # tau = 5 kOhm x 1 nF = 5 us >> 200 ns
    r = power_up(divider(c_out=1e-9), nodes=["OUT"], t_ramp=1e-9, t_stop=200e-9,
                 n_points=201)
    assert not r["started"] and r["error"]["OUT"] > 0.1
