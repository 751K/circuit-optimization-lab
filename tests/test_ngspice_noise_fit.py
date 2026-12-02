"""ngspice-characterised drain noise: the S_id = A + B/f**ef fit and its device view."""
import numpy as np
import pytest

from circuitopt.oracle.ngspice_char import fit_drain_noise


def _spectrum(A, B, ef):
    f = np.logspace(0, 11, 45)                 # the ngspice deck: dec 4, 1 Hz..100 GHz
    return f, A + B / f ** ef


@pytest.mark.parametrize("ef", [0.88, 1.0, 1.12])
def test_fit_recovers_white_floor_flicker_and_slope(ef):
    # TSMC28 nch_mac numbers: a white floor ~1e7 below the 1 Hz value. The old
    # unweighted A + B/f fit returned A ~ 3e-19 here (70 000x the real floor).
    A, B = 4.8e-24, 1.0e-16
    f, s = _spectrum(A, B, ef)
    a, b, e = fit_drain_noise(f, s)
    assert a == pytest.approx(A, rel=0.02)
    assert b == pytest.approx(B, rel=0.05)
    assert e == pytest.approx(ef, abs=0.006)
    assert np.max(np.abs((a + b / f ** e) / s - 1.0)) < 0.05


def test_fit_handles_white_only_noise():
    f, s = _spectrum(2e-23, 0.0, 1.0)
    a, b, _ = fit_drain_noise(f, s)
    assert a == pytest.approx(2e-23, rel=1e-6) and b < 1e-30


def test_terminal_noise_matches_two_number_psd_on_cached_grid():
    """Cached FreePDK45 grids (incl. the old 1/f-fit ones) load with ef=1, and
    the terminal-noise view the solvers use is drain-source noise of that PSD.
    The grids are local ngspice caches (not in git), so this skips without them."""
    from circuitopt.oracle.engine_crosscheck import ensure_oracle_registered
    from circuitopt.circuit.device_model import create_device

    ensure_oracle_registered("freepdk45")
    try:
        dev = create_device("freepdk45_ngspice.nmos", W=1.0, L=0.1, corner="nom")
        s_th, s_fl = dev.get_noise_psd(0.0, 0.5, 0.6, 1.0)
    except Exception as exc:      # no cached grid and no cards on this machine
        pytest.skip(f"FreePDK45 ngspice grid unavailable: {exc}")
    assert dev.HAS_TERMINAL_NOISE
    noise = dev.get_terminal_noise(0.0, 0.5, 0.6, 10.0)
    S = noise.spectral_density
    assert S[0, 0].real == pytest.approx(s_th + s_fl / 10.0, rel=1e-6)
    assert S[2, 2] == S[0, 0] and S[0, 2] == -S[0, 0]
    assert np.all(S[1] == 0) and np.all(S[3] == 0)
    assert noise.components["white"][0, 0].real == pytest.approx(s_th, rel=1e-12)
