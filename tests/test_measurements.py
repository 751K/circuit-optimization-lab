"""integrated_rms / noise_contributions / device_op_table."""
import math

import numpy as np
import pytest

from circuitopt.dc_measurements import device_op_table
from circuitopt.frequency_metrics import integrated_rms, noise_contributions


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
