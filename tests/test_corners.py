"""Lock the corner / mismatch / latch tooling (circuitopt.campaign.corners).

On the Verilog-A device neither the drawn nor the re-sized AFE has a latched
equilibrium under mismatch: the worst-case latch_screen and the mismatch MC both
return to the kicked operating point from a split seed.
"""
import numpy as np
import pytest

import circuitopt.campaign.corners as corners_mod
from circuitopt.campaign.corners import (
    AFE_PAIRS,
    CORNERS,
    corner_table,
    corner_table_from_dict,
    latch_kick_corner,
    latch_screen,
    metrics,
    mismatch_mc,
)
from circuitopt.circuit.device_factory import dev_corner

# fast coarse grid for the test (the tools accept a freqs override)
FREQS = np.logspace(-2, 4, 41)

# latch-prone drawn layout + retuned bias
DRAWN = dict(
    sizes={"M6": (4819, 63), "M7": (65426, 42), "M8": (65426, 42),
           "M9": (2876, 333), "M10": (2876, 333), "M11": (739, 50),
           "M12": (505, 134), "M13": (505, 134), "M14": (4553, 48), "M15": (4553, 48)},
    nf={"M6": 4, "M7": 128, "M8": 128, "M9": 6, "M10": 6, "M11": 1, "M12": 2,
        "M13": 2, "M14": 10, "M15": 10},
    bias={"VDD": 40.0, "VCM": 32.0, "VB": 7.5, "VC": 16.0})

# robust re-size (weak cross-coupled feedback)
ROBUST = dict(
    sizes={"M6": (30000, 73), "M7": (67000, 32), "M8": (67000, 32),
           "M9": (10500, 470), "M10": (10500, 470), "M11": (1060, 50),
           "M12": (320, 350), "M13": (320, 350), "M14": (6000, 70), "M15": (6000, 70)},
    nf={"M7": 224, "M8": 224},
    bias={"VDD": 40.0, "VCM": 33.8, "VB": 11.0, "VC": 17.5})


def test_corner_constants():
    assert CORNERS["typical"] == {"pvt0": 0.0, "pbeta0": 0.0}
    assert CORNERS["slow"] == {"pvt0": -0.2259, "pbeta0": -0.54}
    assert CORNERS["fast"] == {"pvt0": +0.2259, "pbeta0": +0.54}


def test_named_corner_resolves_at_device_boundary():
    assert dev_corner("slow", "M7") == CORNERS["slow"]
    assert dev_corner("typical", "M7") == CORNERS["typical"]


def test_metrics_reports_latch_dv():
    m = metrics(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                corner=CORNERS["slow"], freqs=FREQS)
    assert m is not None
    for key in ("gain_peak_dB", "bw_Hz", "irn_uV", "latch_dV", "dc_op"):
        assert key in m
    assert m["latch_dV"] < 2.0                       # symmetric op at nominal slow


def test_corner_table_spans_corners():
    t = corner_table(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"], freqs=FREQS)
    assert set(t) == {"typical", "slow", "fast"}
    assert t["slow"]["gain_peak_dB"] > 24.0          # robust design meets ~25 dB at slow


def test_corner_table_workers_match_serial():
    serial = corner_table(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                          freqs=FREQS, include_noise=False, workers=1)
    parallel = corner_table(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                            freqs=FREQS, include_noise=False, workers=3)
    for corner in serial:
        for key in ("gain_peak_dB", "bw_Hz", "latch_dV"):
            assert parallel[corner][key] == serial[corner][key]
        assert parallel[corner]["dc_op"] == serial[corner]["dc_op"]
        assert np.isnan(parallel[corner]["irn_uV"])
        assert np.isnan(serial[corner]["irn_uV"])


def test_corner_table_rejects_invalid_workers():
    with pytest.raises(ValueError, match="workers"):
        corner_table(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                     freqs=FREQS, workers=0)


def test_corner_table_progress_hook_leaves_the_table_untouched():
    # The hook exists for a background job's progress bar. It runs after a slice is
    # already computed, so supplying one must not move a single number.
    kwargs = dict(nf=ROBUST["nf"], freqs=FREQS, include_noise=False)
    plain = corner_table(ROBUST["sizes"], ROBUST["bias"], **kwargs)

    calls = []
    hooked = corner_table(ROBUST["sizes"], ROBUST["bias"],
                          progress=lambda done, total: calls.append((done, total)),
                          **kwargs)
    assert calls == [(1, 1)]                # a sweep with no PVT axis is one slice
    for corner in plain:
        for key in ("gain_peak_dB", "bw_Hz", "latch_dV"):
            assert hooked[corner][key] == plain[corner][key]
        assert hooked[corner]["dc_op"] == plain[corner]["dc_op"]


def test_corner_table_survives_a_broken_progress_hook():
    # A reporting callback belongs to the caller's transport. If a client
    # disconnects mid-sweep and the hook raises, the computed table must still be
    # returned -- losing a finished numerical result to a dead socket is not a
    # trade anyone would accept.
    def boom(done, total):
        raise RuntimeError("websocket closed")

    table = corner_table(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                         freqs=FREQS, include_noise=False, progress=boom)
    assert set(table) == {"typical", "slow", "fast"}
    assert table["typical"]["gain_peak_dB"] > 0.0


def test_corner_table_from_dict_picks_each_familys_own_corner_names():
    # The one thing that must not drift between `circuit-opt corners` and the
    # service's PVT job: which corner names a circuit sweeps. The OTFT process
    # names and the silicon card corners are disjoint, so picking from the wrong
    # space yields corners that cannot resolve, not merely different ones.
    import json
    from pathlib import Path

    from circuitopt.campaign.corners import circuit_corner_names

    examples = Path(__file__).resolve().parent.parent / "examples"
    otft = json.loads((examples / "afe_explore.json").read_text())
    silicon = json.loads((examples / "sky130_fd_ota.json").read_text())

    otft_names, otft_silicon = circuit_corner_names(otft)
    assert otft_names == ("typical", "slow", "fast")
    assert otft_silicon is False

    si_names, si_silicon = circuit_corner_names(silicon)
    assert si_silicon is True
    assert set(si_names).issubset({"tt", "ss", "ff", "sf", "fs"})
    assert not set(si_names) & set(otft_names)

    # And the sweep actually keys on them.
    table = corner_table_from_dict(otft, freqs=FREQS, include_noise=False)
    assert set(table) == set(otft_names)


def test_corner_table_from_dict_rejects_a_pvt_axis_an_otft_circuit_lacks():
    # `corner_table` guards the axis too, so matching on "all-silicon" alone would
    # pass with this guard deleted. The distinct claim is that the rejection comes
    # from the *shared* wording -- the one both the CLI and the service quote --
    # which says "circuit" where the numerical layer says "binding".
    import json
    from pathlib import Path

    from circuitopt.campaign.corners import pvt_axes_error

    examples = Path(__file__).resolve().parent.parent / "examples"
    otft = json.loads((examples / "afe_explore.json").read_text())
    with pytest.raises(ValueError) as excinfo:
        corner_table_from_dict(otft, freqs=FREQS, temps=[0.0, 85.0])
    assert str(excinfo.value) == pvt_axes_error(silicon=False)
    assert "all-silicon circuit" in str(excinfo.value)


def test_pvt_axes_error_is_the_single_wording_both_surfaces_quote():
    # The CLI raises SystemExit and the service raises a 422; the sentence a user
    # reads must not depend on which one they happened to be using.
    from circuitopt.campaign.corners import pvt_axes_error

    assert pvt_axes_error(silicon=True) is None
    message = pvt_axes_error(silicon=False)
    assert "--temps/--vdd-scale" in message      # names the CLI flags
    assert "all-silicon circuit" in message


def test_latch_screen_runs_clean_and_finds_no_second_equilibrium(monkeypatch):
    # The screen never evaluates noise.
    monkeypatch.setattr(
        corners_mod, "noise_analysis",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("latch_screen should not evaluate noise")))
    drawn_dv = latch_screen(DRAWN["sizes"], DRAWN["bias"], nf=DRAWN["nf"], freqs=FREQS)
    robust_dv = latch_screen(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"], freqs=FREQS)
    # Every kicked and split-seeded solve converges (a failed solve would be the
    # conservative +inf). latch_dV is |VOP - VON| in volts: under a 3-sigma kick
    # it is the amplified offset, a few volts, well inside the 40 V rails.
    for dv in (drawn_dv, robust_dv):
        assert np.isfinite(dv) and 0.0 <= dv < 10.0

    # Neither design has a latched equilibrium on the Verilog-A device: a seed
    # with the outputs pulled half a rail apart returns to the kicked op. (The
    # condensed model's "latched" roots had a feedback node 18-22 V below
    # ground and do not exist once the R_cap2 gate leakage is modelled.)
    split = 0.5 * max(abs(v) for v in DRAWN["bias"].values())
    kick = latch_kick_corner("slow", AFE_PAIRS, 3.0, (1, -1, 1, 1))
    m = metrics(DRAWN["sizes"], DRAWN["bias"], nf=DRAWN["nf"], corner=kick,
                freqs=FREQS, include_noise=False)
    op = m["dc_op"]
    for sgn in (1.0, -1.0):
        seeded = {**op, "VOP": op["VOP"] + sgn * split, "VON": op["VON"] - sgn * split}
        m2 = metrics(DRAWN["sizes"], DRAWN["bias"], nf=DRAWN["nf"], corner=kick,
                     x0_guess=seeded, freqs=FREQS, include_noise=False)
        assert m2 is not None
        for node, value in op.items():
            assert m2["dc_op"][node] == pytest.approx(value, rel=1e-6, abs=1e-6), node


def test_mismatch_mc_latch_rates():
    drawn = mismatch_mc(DRAWN["sizes"], DRAWN["bias"], nf=DRAWN["nf"], base="slow",
                        n=40, seed=0, freqs=FREQS)
    robust = mismatch_mc(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"], base="slow",
                         n=40, seed=0, freqs=FREQS)
    # Neither latches on the Verilog-A device. The condensed model, which
    # dropped the R_cap2 gate leakage, found "latched" roots for the drawn
    # design with a feedback node 18-22 V below ground; with the leakage path
    # that equilibrium does not exist, and every in-rail seed returns to the
    # balanced root. The drawn design is still the more mismatch-sensitive.
    assert drawn["summary"]["latch_rate"] == 0.0
    assert robust["summary"]["latch_rate"] == 0.0
    assert (np.median(drawn["arrays"]["latch_dV"])
            > np.median(robust["arrays"]["latch_dV"]))
    assert robust["summary"]["gain_peak_dB"]["p5"] > 24.0
    assert drawn["summary"]["noise_evaluated"] <= (
        drawn["summary"]["n"] - drawn["summary"]["latched"])
    assert robust["summary"]["noise_evaluated"] == robust["summary"]["n"]


def test_mismatch_mc_workers_are_seed_deterministic():
    kwargs = dict(nf=ROBUST["nf"], base="typical", n=8, seed=17,
                  freqs=FREQS, include_noise=False)
    serial = mismatch_mc(ROBUST["sizes"], ROBUST["bias"], workers=1, **kwargs)
    calls = []
    parallel = mismatch_mc(
        ROBUST["sizes"], ROBUST["bias"], workers=3,
        progress=lambda done, total, partial: calls.append((done, total, partial["n"])),
        **kwargs)
    for key in serial["arrays"]:
        assert np.array_equal(serial["arrays"][key], parallel["arrays"][key],
                              equal_nan=True)
    assert parallel["summary"].keys() == serial["summary"].keys()
    assert parallel["summary"]["n"] == serial["summary"]["n"]
    assert parallel["summary"]["latched"] == serial["summary"]["latched"]
    assert parallel["summary"]["latch_rate"] == serial["summary"]["latch_rate"]
    assert parallel["summary"]["noise_evaluated"] == 0
    for metric in ("gain_peak_dB", "bw_Hz", "irn_uV"):
        for stat in ("mean", "std", "p5", "p95"):
            assert np.allclose(parallel["summary"][metric][stat],
                               serial["summary"][metric][stat], equal_nan=True)
    assert [done for done, _, _ in calls] == list(range(1, 9))
    assert all(total == 8 for _, total, _ in calls)


def test_mismatch_mc_rejects_invalid_workers():
    with pytest.raises(ValueError, match="workers"):
        mismatch_mc(ROBUST["sizes"], ROBUST["bias"], nf=ROBUST["nf"],
                    n=1, freqs=FREQS, workers=0)
