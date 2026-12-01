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
