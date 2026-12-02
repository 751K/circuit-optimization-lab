"""Parity and ABI tests for the compiled periodic kernels.

History: R4 established these against the Python/numba ``_impl`` periodic
kernels; those were removed in v2.0.0 (R7). The tests now carry *independent
in-test referees*: the HB conversion and fold-PSD checks reimplement the
published definitions directly in numpy. The orbit's G(t)/C(t) now come from
the transient engine's record (tested with the engine); the golden corpus
pins the full-circuit numbers.
"""
from __future__ import annotations

import numpy as np
import pytest


try:
    import circuitopt_core
except ImportError:  # pragma: no cover - optional compiled wheel
    circuitopt_core = None


requires_rust_periodic = pytest.mark.skipif(
    circuitopt_core is None
    or not hasattr(circuitopt_core, "periodic_hb_blocks"),
    reason="circuitopt_core periodic extension is not installed",
)


def _hb_blocks_reference(Gf, Cf, K, fundamental, charge_caps):
    """Direct numpy statement of the dense HB conversion blocks.

    Row sideband kr, column sideband kc couple through harmonic (kr-kc) mod N;
    the jω term uses the row sideband for charge caps and the column sideband
    for admittance caps."""
    N, n, _ = Gf.shape
    nb = 2 * K + 1
    size = nb * n
    Y = np.zeros((size, size), dtype=np.complex128)
    C = np.zeros((size, size), dtype=np.complex128)
    for kr_i in range(nb):
        kr = kr_i - K
        for kc_i in range(nb):
            kc = kc_i - K
            sideband = kr if charge_caps else kc
            jw = 2.0j * np.pi * sideband * fundamental
            blk = (kr - kc) % N
            r0, c0 = kr_i * n, kc_i * n
            Y[r0:r0 + n, c0:c0 + n] = Gf[blk] + jw * Cf[blk]
            C[r0:r0 + n, c0:c0 + n] = Cf[blk]
    return Y, C


@requires_rust_periodic
@pytest.mark.parametrize("charge_caps", [False, True])
def test_hb_blocks_match_reference_exactly(charge_caps):
    rng = np.random.default_rng(1404)
    gf = rng.normal(size=(7, 3, 3)) + 1j * rng.normal(size=(7, 3, 3))
    cf = rng.normal(size=(7, 3, 3)) + 1j * rng.normal(size=(7, 3, 3))
    got = circuitopt_core.periodic_hb_blocks(
        gf, cf, 2, 3.2e6, charge_caps)
    expected = _hb_blocks_reference(gf, cf, 2, 3.2e6, charge_caps)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


def _fold_psd_reference(adjs, freqs, K, fundamental, p_idx, q_idx,
                        sth, mfl):
    """Direct numpy statement of the cyclostationary fold.

    Thermal: Z^H S_th Z with the Toeplitz power-harmonic matrix. Flicker:
    sum_a |sum_r Z_r M_{r-a}|^2 / nu_a with nu_a = max(|f + a*f0|, 1e-9)."""
    nfreq = len(freqs)
    nsrc = p_idx.shape[0]
    nb = 2 * K + 1
    out = np.zeros(nfreq)
    dev = np.zeros((nsrc, nfreq))
    for fi, freq in enumerate(freqs):
        nu = np.abs(freq + (np.arange(nb) - K) * fundamental)
        inv_nu = 1.0 / np.maximum(nu, 1e-9)
        adj = adjs[fi]
        for si in range(nsrc):
            Z = np.zeros(nb, dtype=complex)
            for r in range(nb):
                if p_idx[si, r] >= 0:
                    Z[r] += adj[p_idx[si, r]]
                if q_idx[si, r] >= 0:
                    Z[r] -= adj[q_idx[si, r]]
            contrib = float(np.real(Z @ sth[si] @ Z.conj()))
            for a in range(nb):
                u = complex(Z @ mfl[si][2 * K - a:2 * K - a + nb])
                contrib += (u.real ** 2 + u.imag ** 2) * inv_nu[a]
            contrib = max(contrib, 0.0)
            dev[si, fi] = contrib
            out[fi] += contrib
    return out, dev


@requires_rust_periodic
def test_fold_psd_matches_reference_and_rejects_bad_indices():
    rng = np.random.default_rng(1405)
    K, n, nf, ns = 2, 3, 5, 4
    nb = 2 * K + 1
    adjs = rng.normal(size=(nf, nb * n)) + 1j * rng.normal(size=(nf, nb * n))
    freqs = np.geomspace(1.0, 1e5, nf)
    p = rng.integers(-1, nb * n, size=(ns, nb), dtype=np.int64)
    q = rng.integers(-1, nb * n, size=(ns, nb), dtype=np.int64)
    thermal = rng.normal(size=(ns, nb, nb)) + 1j * rng.normal(size=(ns, nb, nb))
    flicker = rng.normal(size=(ns, 4 * K + 1)) + 1j * rng.normal(
        size=(ns, 4 * K + 1))
    got = circuitopt_core.periodic_fold_psd(
        adjs, freqs, K, 3.2e6, p, q, thermal, flicker)
    expected = _fold_psd_reference(
        adjs, freqs, K, 3.2e6, p, q, thermal, flicker)
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got[1], expected[1], rtol=1e-13, atol=1e-13)

    bad = p.copy()
    bad[0, 0] = adjs.shape[1]
    with pytest.raises(ValueError, match="invalid periodic noise"):
        circuitopt_core.periodic_fold_psd(
            adjs, freqs, K, 3.2e6, bad, q, thermal, flicker)
    with pytest.raises(ValueError, match="C-contiguous"):
        circuitopt_core.periodic_hb_blocks(
            np.asfortranarray(thermal[:3]),
            np.asfortranarray(thermal[:3]), 1, 1.0, False)


# ---------------------------------------------------------------------------
# Discrete orbit operator (co_core::periodic_orbit): PAC, PNoise adjoint,
# source harmonics and the PSS shooting monodromy against a dense numpy
# statement of the same periodic discrete system.

requires_discrete_orbit = pytest.mark.skipif(
    circuitopt_core is None
    or not hasattr(circuitopt_core, "DiscreteOrbitOperator"),
    reason="circuitopt_core discrete orbit operator is not installed",
)


def _orbit_record(seed=7, steps=12):
    """A small time-varying record: nodes 0, 1; a device's private internal
    unknowns 2, 3 hanging off node 1; a voltage-source branch 4 on node 0;
    non-uniform grid, backward-Euler first step then variable-step gear2."""
    rng = np.random.default_rng(seed)
    S, n, internal = 5, 2, 2
    period = 1e-3
    h = rng.uniform(0.5, 1.5, steps)
    tau = np.concatenate([[0.0], np.cumsum(h)])
    tau *= period / tau[-1]
    M = len(tau)
    coef = np.zeros((M, 3))
    coef[1] = [1.0, -1.0, 0.0]
    coef[1] /= tau[1] - tau[0]
    for k in range(2, M):
        h1, h0 = tau[k] - tau[k - 1], tau[k - 1] - tau[k - 2]
        rho = h1 / h0
        coef[k] = [(1 + 2 * rho) / (1 + rho) / h1, -(1 + rho) / h1,
                   rho * rho / (1 + rho) / h1]
    G = np.zeros((M, S, S))
    C = np.zeros((M, S, S))
    for k in range(M):
        ph = 2 * np.pi * tau[k] / period
        g = 1e-3 * (1.2 + np.sin(ph))                    # a chopping switch
        G[k, 0, 0] += g + 1e-4
        G[k, 0, 1] -= g
        G[k, 1, 0] -= g
        G[k, 1, 1] += g + 3e-4
        dev = rng.uniform(0.2, 1.0, (3, 3)) * 1e-3 + np.diag([2e-3] * 3)
        idx = [1, 2, 3]
        G[k][np.ix_(idx, idx)] += dev                    # node 1 + internals
        G[k, 4, 0] = G[k, 0, 4] = 1.0                    # source branch
        C[k, 0, 0] = 1e-7
        C[k, 1, 1] = 2e-7 * (1 + 0.4 * np.cos(ph))
        C[k, 2, 2] = 3e-8
        C[k, 2, 1] = C[k, 1, 2] = -1e-8
    Gin = np.zeros((M, S, 1))
    Cin = np.zeros((M, S, 1))
    Gin[:, 4, 0] = -1.0                                  # x0 - u = 0
    Cin[:, 1, 0] = 1e-8 * (1 + 0.5 * np.sin(2 * np.pi * tau / period))
    return dict(tau=tau, period=period, coef=coef, G=G, C=C, Gin=Gin,
                Cin=Cin, n=n, internal=internal)


def _dense_response(rec, w, gin, cin, f_in, f_out):
    """Sideband response by one dense solve of every step and the boundary.

    Unknowns: the start node perturbation xi and dx_1..dx_{M-1}; the start's
    internals settle from the nodes; q_k = C_k dx_k + cin_k u_k; step rows
    G_k dx_k + gin_k u_k + a0 q_k + a1 q_{k-1} + a2 q_{k-2} = 0; boundary
    dx_{M-1}[:n] = exp(j w_in T) xi; output sum_k (wq_k/T) e^{-j w_out t_k} w.dx_k.
    """
    tau, T, coef = rec["tau"], rec["period"], rec["coef"]
    G, C, n, ni = rec["G"], rec["C"], rec["n"], rec["internal"]
    M, S = G.shape[0], G.shape[1]
    u = np.exp(2j * np.pi * f_in * tau)
    N = n + (M - 1) * S
    A = np.zeros((N, N), complex)
    b = np.zeros(N, complex)
    internal = np.arange(n, n + ni)
    P = np.zeros((S, n))
    P[:n] = np.eye(n)
    G0 = G[0]
    P[internal] = -np.linalg.solve(G0[np.ix_(internal, internal)], G0[np.ix_(internal, np.arange(n))])
    r0 = np.zeros(S, complex)
    r0[internal] = -np.linalg.solve(G0[np.ix_(internal, internal)], gin[0][internal]) * u[0]

    def col(k):            # column block of dx_k (k >= 1)
        return slice(n + (k - 1) * S, n + k * S)

    for k in range(1, M):
        rows = slice((k - 1) * S, k * S)
        a0, a1, a2 = coef[k]
        A[rows, col(k)] += G[k] + a0 * C[k]
        rhs = -(gin[k] + a0 * cin[k]) * u[k]
        for lag, a in ((1, a1), (2, a2)):
            j = k - lag
            if a == 0.0 or j < 0:
                continue
            rhs = rhs - a * cin[j] * u[j]
            if j == 0:
                A[rows, :n] += a * C[0] @ P
                rhs = rhs - a * C[0] @ r0
            else:
                A[rows, col(j)] += a * C[j]
        b[rows] = rhs
    brow = slice((M - 1) * S, N)
    A[brow, n + (M - 2) * S: n + (M - 2) * S + n] = np.eye(n)
    A[brow, :n] = -np.exp(2j * np.pi * f_in * T) * np.eye(n)
    z = np.linalg.solve(A, b)
    h = np.diff(tau)
    wq = np.empty(M - 1)
    wq[:-1] = 0.5 * (h[:-1] + h[1:])
    wq[-1] = 0.5 * (h[-1] + h[0])
    wq *= T / wq.sum()
    y = np.array([w @ z[col(k)] for k in range(1, M)])
    return np.sum(wq / T * np.exp(-2j * np.pi * f_out * tau[1:]) * y)


@requires_discrete_orbit
def test_discrete_orbit_operator_matches_dense_periodic_solve():
    from circuitopt.analysis._rust_periodic import discrete_orbit_operator
    from circuitopt.analysis.ltv_noise import PackedMatrices

    rec = _orbit_record()
    M, S, n = rec["G"].shape[0], rec["G"].shape[1], rec["n"]
    w = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    packed = PackedMatrices.from_dense
    amp = 0.7 - 0.2j
    op = discrete_orbit_operator(
        rec["tau"], rec["period"], rec["coef"], packed(rec["G"]),
        packed(rec["C"]), n, rec["internal"], w,
        (packed(rec["Gin"]), packed(rec["Cin"]), np.array([amp])))
    assert (op.nodes, op.size, op.samples, op.internal) == (n, S, M, 2)
    freqs = np.array([3.0, 410.0, 2500.0])
    gin = rec["Gin"][:, :, 0] * amp
    cin = rec["Cin"][:, :, 0] * amp
    want = [_dense_response(rec, w, gin, cin, f, f) for f in freqs]
    np.testing.assert_allclose(op.pac(freqs), want, rtol=1e-10)

    # Adjoint: Z_r[p] is the sideband-0 response to a unit current injected
    # into node p at w + r w0 (a residual coupling of -1).
    K, f0 = 2, 1.0 / rec["period"]
    Z = op.adjoint(freqs, K, f0)
    assert Z.shape == (len(freqs), 2 * K + 1, n)
    zero = np.zeros((M, S))
    for p in range(n):
        inj = np.zeros((M, S))
        inj[:, p] = -1.0
        for i, f in enumerate(freqs):
            for r in (-K, 0, 1):
                ref = _dense_response(rec, w, inj, zero, f + r * f0, f)
                assert abs(Z[i, r + K, p] - ref) <= 1e-9 * max(abs(ref), 1e-30)

    # Harmonics: the exact periodic quadrature of per-step samples.
    vals = np.random.default_rng(3).normal(size=(M - 1, 4)) + 0j
    count = 6
    got = op.harmonics(vals, count, f0)
    tau, T = rec["tau"], rec["period"]
    h = np.diff(tau)
    wq = np.r_[0.5 * (h[:-1] + h[1:]), 0.5 * (h[-1] + h[0])]
    wq *= T / wq.sum()
    for d in (-2, -1, 0, 1, 2):
        ref = (wq / T * np.exp(-2j * np.pi * d * f0 * tau[1:])) @ vals
        np.testing.assert_allclose(got[d % count], ref, rtol=1e-12, atol=1e-14)
    assert np.all(got[3] == 0)


@requires_discrete_orbit
def test_shooting_monodromy_matches_the_full_state_recurrence():
    from circuitopt.analysis._rust_periodic import shooting_monodromy

    rec = _orbit_record(seed=11, steps=20)
    G, C, coef, n, ni = rec["G"], rec["C"], rec["coef"], rec["n"], rec["internal"]
    S = G.shape[1]
    internal = np.arange(n, n + ni)
    P = np.zeros((S, n))
    P[:n] = np.eye(n)
    P[internal] = -np.linalg.solve(G[0][np.ix_(internal, internal)],
                                   G[0][np.ix_(internal, np.arange(n))])
    q = [C[0] @ P, np.zeros_like(C[0] @ P)]
    for k in range(1, len(G)):
        a0, a1, a2 = coef[k]
        P = np.linalg.solve(G[k] + a0 * C[k], -(a1 * q[0] + a2 * q[1]))
        q = [C[k] @ P, q[0]]
    got = shooting_monodromy(rec["tau"], rec["period"], coef, G, C, n, ni)
    np.testing.assert_allclose(got, P[:n], rtol=1e-10, atol=1e-14)
