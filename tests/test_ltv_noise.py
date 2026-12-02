"""LTV transient noise (circuitopt.analysis.ltv_noise, Rust kernel) against closed forms
and a dense reference propagation."""
import math

import numpy as np
import pytest

pytest.importorskip("circuitopt_core")
from circuitopt.analysis.ltv_noise import LtvNoise, flicker_taus  # noqa: E402

KT = 1.380649e-23 * 300.0


def _rc(steps=400, h=0.02e-9, r=1e5, c=2e-15):
    t = np.arange(steps) * h
    G = np.full((steps, 1, 1), 1.0 / r)
    C = np.full((steps, 1, 1), c)
    Sw = np.full((1, steps), 4 * KT / r)
    return LtvNoise(t, G, C, [[1.0]], Sw, labels=["N"]), h / (r * c), c


def test_rc_backward_euler_ktc_exact_and_monte_carlo():
    sys, h_over_rc, c = _rc()
    expect = KT / c * 2 / (2 + h_over_rc)
    var = sys.probe_variance(["N"])[:, 0]
    assert var[-1] == pytest.approx(expect, rel=1e-9)
    assert var[0] == 0.0
    mc = sys.monte_carlo({"end": sys.t[-1]}, ["N"], n_mc=6000, seed=4)["N"]["end"]
    assert np.var(mc) == pytest.approx(expect, rel=0.06)
    again = sys.monte_carlo({"end": sys.t[-1]}, ["N"], n_mc=6000, seed=4)["N"]["end"]
    assert np.array_equal(mc, again)


def _dense_reference(sys, terms, e, white=True, flicker=True):
    """Augmented-state covariance propagation, the definition the kernel shortcuts."""
    t, n = sys.t, sys.n
    taus, dln = sys.taus, sys.dln
    nf = sys.K.shape[0] if flicker else 0
    nt = len(taus)
    m = nf * nt
    coef = {}
    for ts, cc in terms:
        k = sys.step_index(ts)
        coef[k] = coef.get(k, 0.0) + cc
    nz = n + m + 1
    P = np.zeros((nz, nz))
    P[n:n + m, n:n + m] = np.eye(m) * dln
    Sw = sys.Sw if white else np.zeros_like(sys.Sw)
    for k in range(1, len(t)):
        h = t[k] - t[k - 1]
        Ainv = np.linalg.inv(sys.C[k] / h + sys.G[k])
        M = np.eye(nz)
        M[:n, :n] = Ainv @ sys.C[k - 1] / h
        Q = np.zeros((nz, nz))
        Q[:n, :n] = Ainv @ (sys.B * (Sw[:, k] / (2 * h))) @ sys.B.T @ Ainv.T
        if nf:
            a = np.exp(-h / taus)
            F = np.kron(np.eye(nf), np.diag(a))
            S = np.kron(np.eye(nf), np.diag(dln * (1 - a ** 2)))
            Ssum = np.kron(np.diag(np.sqrt(sys.K[:, k])), np.ones((1, nt)))
            L = Ainv @ sys.Bf @ Ssum
            M[:n, n:n + m] = L @ F
            M[n:n + m, n:n + m] = F
            Q[:n, :n] += L @ S @ L.T
            Q[:n, n:n + m] = L @ S
            Q[n:n + m, :n] = S @ L.T
            Q[n:n + m, n:n + m] = S
        P = M @ P @ M.T + Q
        c = coef.get(k)
        if c:
            T = np.eye(nz)
            T[-1, :n] += c * e
            P = T @ P @ T.T
    return P[-1, -1]


def _random_switched_system(seed=0, steps=300, n=4):
    rng = np.random.default_rng(seed)
    t = np.cumsum(np.r_[0.0, rng.uniform(0.5e-9, 2e-9, steps - 1)])
    G = np.empty((steps, n, n))
    C = np.empty((steps, n, n))
    on = (np.arange(steps) // 50) % 2 == 0          # a switch toggling every 50 steps
    for k in range(steps):
        g = np.diag(rng.uniform(1e-6, 1e-5, n))
        g[0, 1] = g[1, 0] = -2e-6
        g[0, 0] += 2e-6
        g[1, 1] += 2e-6
        if on[k]:
            g[2, 2] += 1e-4
            g[2, 3] = g[3, 2] = -1e-4
            g[3, 3] += 1e-4
        G[k] = g
        C[k] = np.diag(rng.uniform(5e-15, 2e-14, n))
    B = np.array([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    Sw = rng.uniform(1e-25, 1e-24, (3, steps)) * np.where(on, 1.0, 0.1)
    Bf = B[:, :2]
    K = rng.uniform(1e-20, 1e-19, (2, steps)) * np.where(on, 1.0, 0.0)
    return LtvNoise(t, G, C, B, Sw, Bf=Bf, K=K, labels=list("abcd"),
                    tau_min=1e-9, tau_max=1e-5, per_decade=2)


@pytest.mark.parametrize("white,flicker", [(True, True), (True, False), (False, True)])
def test_functional_matches_dense_augmented_propagation(white, flicker):
    sys = _random_switched_system()
    terms = [(sys.t[40], -1.0), (sys.t[160], 0.5), (sys.t[290], 1.0)]
    e = sys.probe_vector({"a": 1.0, "c": -0.5})
    ref = _dense_reference(sys, terms, e, white, flicker)
    got = sys.variance(terms, {"a": 1.0, "c": -0.5}, white=white, flicker=flicker)
    assert got == pytest.approx(ref, rel=1e-10)


def test_components_add_and_cov_is_consistent():
    sys = _random_switched_system(seed=2)
    f1 = [(sys.t[60], -1.0), (sys.t[200], 1.0)]
    f2 = [(sys.t[120], 1.0)]
    cov = sys.functional_cov([f1, f2], "b")
    assert cov[0, 1] == pytest.approx(cov[1, 0], rel=1e-12)
    assert cov[0, 0] == pytest.approx(sys.variance(f1, "b"), rel=1e-12)
    vw, vf = sys.components(f1, "b")
    assert vw + vf == pytest.approx(cov[0, 0], rel=1e-9)


def test_monte_carlo_matches_exact_functional():
    sys = _random_switched_system(seed=3)
    ta, tb = sys.t[80], sys.t[260]
    exact = sys.variance([(ta, -1.0), (tb, 1.0)], "a")
    mc = sys.monte_carlo({"r": ta, "s": tb}, ["a"], n_mc=8000, seed=11)["a"]
    assert np.var(mc["s"] - mc["r"]) == pytest.approx(exact, rel=0.06)


def test_flicker_taus_spacing():
    taus, dln = flicker_taus(1e-8, 1.0, 3)
    assert len(taus) == 25 and dln == pytest.approx(math.log(10) / 3)


def test_singular_step_is_reported():
    t = np.arange(3) * 1e-9
    G = np.zeros((3, 1, 1))
    C = np.zeros((3, 1, 1))
    sys = LtvNoise(t, G, C, [[1.0]], np.zeros((1, 3)))
    with pytest.raises(RuntimeError, match="singular"):
        sys.probe_variance([[1.0]])
