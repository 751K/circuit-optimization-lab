"""Transient noise: synthesized source currents and their circuit response."""
import numpy as np
import pytest
from scipy.signal import welch

from circuitopt.analysis.noise_solver import _KB, _TEMP, noise_analysis, noise_sources
from circuitopt.circuit.topology import Topology
from circuitopt.analysis.transient_noise import TransientNoise, synthesize
from circuitopt.analysis.transient_solver import transient


def _band_ratio(f, measured, target, lo, hi):
    mask = (f >= lo) & (f < hi)
    return np.trapezoid(measured[mask], f[mask]) / np.trapezoid(target[mask], f[mask])


def _rc(R=1e3, C=1e-12):
    return Topology(solved=["OUT"], devices=[], rails={"GND": 0.0}, outputs=("OUT",),
                    resistors=[("R1", "OUT", "GND", R)],
                    capacitors=[("C1", "OUT", "GND", C)])


# --- synthesis ------------------------------------------------------------------
def test_synthesized_sequence_follows_white_plus_flicker_psd():
    n_fft, dt = 2 ** 18, 1e-9
    f = np.arange(n_fft // 2 + 1) / (n_fft * dt)
    target = np.zeros_like(f)
    target[1:] = 1e-20 + 1e-14 / f[1:]          # corner at 1 MHz
    x = synthesize(target[:, None, None].astype(complex), n_fft, dt,
                   np.random.default_rng(0))[0]
    fw, P = welch(x, fs=1 / dt, nperseg=2 ** 14)
    ref = np.interp(fw, f, target)
    for lo, hi in ((2e5, 1e6), (1e6, 1e7), (1e7, 1e8), (1e8, 4e8)):
        assert _band_ratio(fw, P, ref, lo, hi) == pytest.approx(1.0, rel=0.06)


def test_synthesized_ports_keep_their_cross_correlation():
    n_fft, dt, rho = 2 ** 17, 1e-9, 0.6
    S = np.zeros((n_fft // 2 + 1, 2, 2), dtype=complex)
    S[1:] = 1e-20 * np.array([[1.0, rho], [rho, 4.0]])
    x = synthesize(S, n_fft, dt, np.random.default_rng(1))
    # Variance is S * fmax per port; correlation coefficient is rho / sqrt(4).
    assert np.var(x[0]) == pytest.approx(1e-20 / (2 * dt), rel=0.03)
    assert np.var(x[1]) == pytest.approx(4e-20 / (2 * dt), rel=0.03)
    assert np.corrcoef(x)[0, 1] == pytest.approx(rho / 2.0, abs=0.02)


def test_options_are_validated():
    with pytest.raises(ValueError, match="fmax"):
        TransientNoise.coerce({"seed": 1})
    with pytest.raises(ValueError, match="Unknown transient noise"):
        TransientNoise.coerce({"fmax": 1e9, "fmaxx": 2e9})
    with pytest.raises(ValueError, match="fmin < fmax"):
        TransientNoise.coerce({"fmax": 1e9, "fmin": 2e9})
    t = np.linspace(0, 1e-7, 5)
    with pytest.raises(ValueError, match="fixed time grid"):
        transient({}, {}, t, topo=_rc(), V0=np.array([0.0]), adaptive=True,
                  integration_method="gear2", noise={"fmax": 1e10})
    with pytest.raises(ValueError, match="raise fmin"):
        transient({}, {}, t, topo=_rc(), V0=np.array([0.0]),
                  noise={"fmax": 1e10, "fmin": 1.0})
    with pytest.raises(ValueError, match="not noise sources"):
        transient({}, {}, t, topo=_rc(), V0=np.array([0.0]),
                  noise={"fmax": 1e10, "sources": ["R9"]})


# --- circuits --------------------------------------------------------------------
def test_rc_output_variance_is_kt_over_c():
    R, C = 1e3, 1e-12
    t = np.linspace(0, 2e-6, 11)
    var = []
    for seed in range(6):
        r = transient({}, {}, t, topo=_rc(R, C), V0=np.array([0.0]),
                      noise={"fmax": 4e10, "seed": seed})
        assert r["nfail"] == 0 and r["noise"]["sources"] == ["R1"]
        v = np.asarray(r["output"])
        var.append(np.var(v[np.asarray(r["t"]) > 20e-9]))
    # fmax = 250x the RC corner: band truncation and BE damping cost ~1.5%.
    assert np.mean(var) / (_KB * _TEMP / C) == pytest.approx(1.0, rel=0.04)


def test_seed_reproduces_and_zero_scale_is_noiseless():
    t = np.linspace(0, 2e-7, 5)
    kw = dict(topo=_rc(), V0=np.array([0.0]))
    a = transient({}, {}, t, noise={"fmax": 1e10, "seed": 7}, **kw)
    b = transient({}, {}, t, noise={"fmax": 1e10, "seed": 7}, **kw)
    c = transient({}, {}, t, noise={"fmax": 1e10, "seed": 7, "scale": 0.0}, **kw)
    assert np.array_equal(a["output"], b["output"])
    assert np.std(a["output"]) > 0 and np.all(np.asarray(c["output"]) == 0.0)
    # The caller's points survive on the refined grid, spaced 1/(2 fmax).
    assert np.all(np.isin(t, a["t"]))
    assert np.max(np.diff(a["t"])) == pytest.approx(0.5e-10, rel=1e-6)


def test_existing_current_inputs_and_waveforms_are_kept():
    R, C, I = 1e6, 1e-9, 2e-6
    topo = Topology(solved=["OUT"], devices=[], rails={"VDD": "VDD", "GND": 0.0},
                    outputs=("OUT",), resistors=[("R1", "OUT", "GND", R)],
                    capacitors=[("C1", "OUT", "GND", C)])
    tg = np.linspace(0, 1e-2, 400)
    r = transient({}, {"VDD": 10.0}, tg, topo=topo, V0=np.array([0.0]),
                  inputs={"iin": np.full_like(tg, I)},
                  current_inputs=[("VDD", "OUT", "iin")],
                  noise={"fmax": 1e6, "seed": 0})
    assert r["output"][-1] == pytest.approx(I * R, rel=2e-3)


def test_noise_sources_match_noise_analysis_split():
    R = 1e3
    fr = np.array([1.0, 1e3])
    found = noise_sources({}, {}, fr, topo=_rc(R))
    (src,) = found["sources"]
    assert src.kind == "resistor" and src.ports == (("OUT", None),)
    assert src.psd[:, 0, 0].real == pytest.approx(4 * _KB * _TEMP / R)
    nz = noise_analysis({}, {}, fr, topo=_rc(R))
    assert set(nz["dev_psd"]) == {"R1"}


def test_json_transient_accepts_a_noise_block():
    from circuitopt.analysis.analysis_dispatch import run_analysis_suite
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    spec = circuit_from_dict({
        "name": "rc_noise", "solved": ["OUT"], "rails": {"GND": 0.0}, "devices": [],
        "outputs": ["OUT"],
        "resistors": [["R1", "OUT", "GND", 1e3]],
        "capacitors": [["C1", "OUT", "GND", 1e-12]],
        "analyses": {"transient": {"tstop": 1e-7, "n_points": 11,
                                   "noise": {"fmax": 1e10, "seed": 3}}},
    })
    tr = run_analysis_suite(spec)["transient"]
    assert tr["noise"]["seed"] == 3 and len(tr["t"]) == 2001
    with pytest.raises(ValueError):
        run_analysis_suite(spec, {"transient": {
            "tstop": 1e-7, "noise": {"fmax": 1e10, "sed": 3}}})


def test_gpdk045_cs_amp_output_psd_matches_noise_analysis():
    """BSIM4 terminal noise (correlated d/g/s) through the native backend,
    started from a waveform-driven source: the noise must be evaluated at the
    t0 operating point, not with the source at 0 V."""
    from test_gpdk045 import _cs_amp, _real_model_path

    _real_model_path()
    driven, fixed = _cs_amp(vin="vin"), _cs_amp(vin=0.5)
    fr = np.logspace(6, 11, 151)
    ref = noise_analysis(fixed.sizes, fixed.bias, fr, topo=fixed.topology,
                         model_types=fixed.model_types,
                         device_kwargs=fixed.device_kwargs)["out_psd"]
    t = np.linspace(0, 1e-6, 11)
    psd = []
    for seed in range(2):
        r = transient(driven.sizes, driven.bias, t, topo=driven.topology,
                      model_types=driven.model_types,
                      device_kwargs=driven.device_kwargs,
                      inputs={"vin": np.full_like(t, 0.5)},
                      integration_method="gear2",
                      noise={"fmax": 5e10, "seed": seed})
        assert r["nfail"] == 0
        assert r["noise"]["op_mismatch_V"] < 1e-6
        assert r["noise"]["sources"] == ["M1", "M2", "RS"]
        v = np.asarray(r["vout"])
        f, P = welch(v - v.mean(), fs=1 / r["noise"]["dt"], nperseg=16384)
        psd.append(P)
    P = np.mean(psd, axis=0)
    target = np.interp(np.log(f[1:]), np.log(fr), ref)
    for lo, hi in ((3e7, 3e8), (3e8, 1e9), (1e9, 3e9)):
        assert _band_ratio(f[1:], P[1:], target, lo, hi) == pytest.approx(1.0, rel=0.10)
