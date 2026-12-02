"""integrated_rms / noise_contributions / device_op_table."""
import math

import numpy as np
import pytest

from circuitopt.analysis.dc_measurements import device_op_table
from circuitopt.analysis.frequency_metrics import integrated_rms, noise_contributions


def test_integrated_rms_matches_closed_form_and_ignores_the_grid():
    f = np.geomspace(1.0, 1e6, 61)
    white = np.full_like(f, 4e-18)                      # 2 nV/rtHz
    expected = math.sqrt(4e-18 * (3.3e5 - 17.0))
    assert integrated_rms(f, white, 17.0, 3.3e5) == pytest.approx(expected, rel=1e-12)
    flicker = 1e-12 / f                                 # 1/f: integral = K ln(f_hi / f_lo)
    exact = math.sqrt(1e-12 * math.log(3.3e5 / 17.0))
    coarse = integrated_rms(f, flicker, 17.0, 3.3e5)
    fine = integrated_rms(np.geomspace(1.0, 1e6, 2001), 1e-12 / np.geomspace(1.0, 1e6, 2001),
                          17.0, 3.3e5)
    assert fine == pytest.approx(exact, rel=1e-4)
    assert coarse == pytest.approx(exact, rel=3e-2)
    with pytest.raises(ValueError):
        integrated_rms(f, white, 10.0, 10.0)


def test_noise_contributions_shares_sum_to_one():
    f = np.geomspace(1.0, 1e8, 201)
    gain = np.full_like(f, 100.0)
    dev = {"M1": 3e-12 * np.ones_like(f), "M2": 1e-12 * np.ones_like(f)}
    noise = {"freqs": f, "Hmag": gain, "dev_psd": dev,
             "irn_psd": (dev["M1"] + dev["M2"]) / gain**2}
    out = noise_contributions(noise, 1.0, 1e6)
    assert list(out["shares"]) == ["M1", "M2"]
    assert out["shares"]["M1"] == pytest.approx(0.75)
    assert out["irn_rms"] == pytest.approx(math.sqrt(4e-16 * (1e6 - 1.0)), rel=1e-9)


def test_device_op_table_from_an_ac_result():
    ac = {"ss": {"M1": {"gm": 2e-4, "gds": 4e-6, "gmb": 3e-5, "Cgs": 1e-14,
                        "Cgd": 2e-16, "Ich": 1e-5}},
          "operating_regions": {"M1": {"status": "valid", "saturated": True, "vds_v": 0.3,
                                       "vdsat_v": 0.12, "headroom_v": 0.18}}}
    row = device_op_table(ac)["M1"]
    assert row["gm_id"] == pytest.approx(20.0) and row["gm_gds"] == pytest.approx(50.0)
    assert row["headroom"] == pytest.approx(0.18) and row["saturated"] is True
    ac["operating_regions"] = {}
    assert math.isnan(device_op_table(ac)["M1"]["headroom"])


_AFE_SIZES = {
    "M6": (3000, 150), "M7": (25000, 150), "M8": (25000, 150),
    "M9": (12000, 500), "M10": (12000, 500), "M11": (300, 100),
    "M12": (500, 80), "M13": (500, 80), "M14": (2000, 500), "M15": (2000, 500),
}
_AFE_BIAS = {"VDD": 40.0, "VCM": 32.0, "VB": 20.0, "VC": 26.0}


def test_otft_ss_and_regions_are_the_engine_device_at_its_solved_state():
    """``ss`` and ``operating_regions`` of a Verilog-A OTFT come from the
    engine's own evaluation reduced onto the device terminals -- the device
    every analysis solves -- not from a second (condensed) model."""
    from circuitopt.analysis.ac_solver import ac_solve
    from circuitopt.analysis.dc_measurements import operating_regions
    from circuitopt.circuit.topology import AFE_TOPO

    r = ac_solve(_AFE_SIZES, _AFE_BIAS, np.logspace(-2, 4, 20))
    engine = r._engine_small_signal
    bare = operating_regions(AFE_TOPO, _AFE_BIAS, r["dc_op"], r._devices)
    for name, ss in r["ss"].items():
        assert ss == engine.small_signal_params(name)
        # The condensed model solves the same branch equations without the
        # Rleak / gate-leak paths, so it agrees to those (pA/V-class) terms:
        # an independent check of the Schur reduction's signs and terms.
        dev = r._devices[name]
        _, d, g, s = next(t for t in AFE_TOPO.devices if t[0] == name)
        vs, vd, vg = (AFE_TOPO.node_v(n, r["dc_op"], _AFE_BIAS) for n in (s, d, g))
        old = dev.get_ss_params(vs, vd, vg)
        assert ss["gm"] == pytest.approx(old["gm"], rel=1e-4)
        assert ss["Cgs"] == pytest.approx(old["Cgs"], rel=1e-6)
        assert ss["Cgd"] == pytest.approx(old["Cgd"], rel=1e-6)
        assert ss["gds"] == pytest.approx(old["gds"], rel=1e-3, abs=1e-11)
        assert ss["Ich"] == pytest.approx(old["Ich"], rel=2e-3)
        row = r["operating_regions"][name]
        assert row["status"] == "valid"
        assert row["vds_v"] <= 0.0 and row["vdsat_v"] <= 0.0
        assert row["saturated"] == (row["headroom_v"] >= 0.0)
        # Node voltages alone rebuild the same engine state.
        assert bare[name]["vds_v"] == pytest.approx(row["vds_v"], abs=1e-6)
        assert bare[name]["saturated"] == row["saturated"]
    # The load pair is in saturation; M6 (a near-zero-Vds tail) is not.
    assert r["operating_regions"]["M7"]["saturated"] is True
    assert r["operating_regions"]["M6"]["saturated"] is False
