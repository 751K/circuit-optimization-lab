"""Generic PSS-based periodic-noise solver.

This module contains the topology-independent PNoise conversion machinery:
the default exact-discrete adjoint on the engine's own discretization of the
orbit (:mod:`circuitopt.periodic_discrete`), and the resampled comparison
paths -- harmonic balance and the uniform-grid time-domain Floquet adjoint.
Wrappers such as the PMOS chopper only provide a PSS orbit, optional PAC
gains, and device-specific noise policy.
"""
from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

try:
    from scipy import linalg as _la
    from scipy import sparse as _sp
    from scipy.sparse import linalg as _spla
except Exception:  # pragma: no cover - scipy is a project dependency
    _la = None
    _sp = None
    _spla = None

from .ac_mna import branch_incidence
from ._device_batch import open_orbit_batch
from .device_factory import (
    apply_silicon_corner,
    build_devices,
    dev_corner,
    dev_nf,
    get_ss_params,
    resolve_binding,
)
from .noise_solver import band_rms, noise_analysis
from .run_contract import ModelEvaluationError, SimulationInvalid
from .pac_solver import (
    _engine_orbit_linearization,
    _freeze_kwargs,
    _freeze_nf,
    _freeze_sizes,
    _is_constant_wave,
    pac_solve,
)
from . import diagnostics

if TYPE_CHECKING:
    from .device_factory import CircuitBinding


_KB = 1.380649e-23
_TEMP = 300.15
_HB_SOLVERS = {"auto", "dense", "sparse", "iterative"}


def _psd_matrix_sqrt(matrix):
    """Hermitian PSD square root used to modulate correlated 1/f noise.

    Accepts a single 4x4 matrix or any stack of them; ``eigh`` is applied to the
    whole stack in one call, which is what makes the orbit-wide version cheap
    (a 9984-matrix orbit: 73.5 ms one at a time, 15.5 ms stacked, identical to
    the last bit).
    """
    matrix = np.asarray(matrix, dtype=complex)
    adjoint = np.conjugate(np.swapaxes(matrix, -1, -2))
    values, vectors = np.linalg.eigh(0.5 * (matrix + adjoint))
    root = np.sqrt(np.maximum(values.real, 0.0))
    return (vectors * root[..., None, :]) @ np.conjugate(
        np.swapaxes(vectors, -1, -2))


#: 1/f reference and slope-probe frequencies. The exponent is read off the two
#: as a log-log slope; both come back from one noise call per orbit sample.
_FLICKER_REFERENCE_HZ = 1.0
_FLICKER_PROBE_HZ = 10.0


def _flicker_exponent(reference, probe):
    """Log-log 1/f slope between the reference and probe flicker matrices.

    Accepts single 4x4 matrices or any stack of them, and returns the matching
    array of slopes. Entries where either trace is non-positive -- the device
    has no resolvable 1/f content at that sample -- come back as ``nan``, which
    callers drop rather than average in.
    """
    ref_power = np.maximum(np.real(np.trace(reference, axis1=-2, axis2=-1)), 0.0)
    probe_power = np.maximum(np.real(np.trace(probe, axis1=-2, axis2=-1)), 0.0)
    resolvable = (ref_power > 0.0) & (probe_power > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(resolvable, probe_power / ref_power, np.nan)
        exponent = -np.log(ratio) / np.log(
            _FLICKER_PROBE_HZ / _FLICKER_REFERENCE_HZ)
    return np.where(resolvable, exponent, np.nan)


def _batched_terminal_noise(batch, entries, n_samples, term_value):
    """Terminal-noise grids for ``entries``, one orbit sample per backend call.

    ``entries`` is ``[(row, name, drain, gate, source), ...]`` aligned with the
    handles inside ``batch``. Each sample costs one compiled-backend evaluation
    plus one noise call for the whole device set, in place of three scalar
    compact-model solves per device.

    Returns freshly allocated ``(white, flicker_factor, exponents)`` keyed by
    row. Nothing is written into the caller's grids, so a batch that dies
    mid-orbit leaves no half-filled state behind and the caller can simply fall
    back to evaluating the same devices one at a time. That matters most for
    the exponent lists, which are appended to rather than indexed: a partial
    batch followed by a full scalar pass would shift their median.
    """
    frequencies = np.array([_FLICKER_REFERENCE_HZ, _FLICKER_PROBE_HZ], float)
    rows = [row for row, *_rest in entries]
    white_grid = {row: np.zeros((n_samples, 4, 4), dtype=complex) for row in rows}
    flicker_grid = {row: np.zeros((n_samples, 4, 4), dtype=complex) for row in rows}
    exponents = {row: [[] for _ in range(n_samples)] for row in rows}
    count = len(entries)
    width = batch.samples_per_call
    vs = np.empty((width, count))
    vd = np.empty((width, count))
    vg = np.empty((width, count))
    for start in range(0, n_samples, width):
        block = min(width, n_samples - start)
        for offset in range(block):
            m = start + offset
            for position, (_row, _name, d, g, s) in enumerate(entries):
                vs[offset, position] = term_value(s, m)
                vd[offset, position] = term_value(d, m)
                vg[offset, position] = term_value(g, m)
        batch.evaluate(vs[:block], vd[:block], vg[:block])
        _total, white, flicker = batch.noise(frequencies)
        white = white.reshape(block, count, 2, 4, 4)
        flicker = flicker.reshape(block, count, 2, 4, 4)
        reference = white[:, :, 0]
        window = slice(start, start + block)
        hermitian = 0.5 * (
            reference + np.conjugate(np.swapaxes(reference, -1, -2)))
        roots = _psd_matrix_sqrt(flicker[:, :, 0])
        slopes = _flicker_exponent(flicker[:, :, 0], flicker[:, :, 1])
        for position, row in enumerate(rows):
            white_grid[row][window] = hermitian[:, position]
            flicker_grid[row][window] = roots[:, position]
            for offset in range(block):
                slope = slopes[offset, position]
                if np.isfinite(slope):
                    exponents[row][start + offset].append(float(slope))
    return (white_grid, flicker_grid,
            {row: [value for bucket in buckets for value in bucket]
             for row, buckets in exponents.items()})


def _fold_terminal_noise_source(
        adj, terminal_indices, white_grid, flicker_vector,
        frequency, ks, fundamental, max_sideband, flicker_exponent=1.0):
    """Fold one correlated multi-terminal cyclostationary noise source."""
    nb = len(ks)
    zterm = np.zeros((nb, len(terminal_indices)), dtype=complex)
    for terminal, indices in enumerate(terminal_indices):
        if indices is not None:
            zterm[:, terminal] = adj[indices]

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        contribution = float(np.real(np.einsum(
            "ra,rlab,lb->",
            zterm,
            white_grid,
            np.conj(zterm),
            optimize=True,
        )))
        nu = np.abs(float(frequency) + ks * float(fundamental))
        nu[nu < 1e-9] = 1e-9
        # Each sideband reads a window of the flicker harmonics that slides by
        # one row. Contracting them one sideband at a time recomputes einsum's
        # contraction path nb times over 4x4 operands, which costs far more than
        # the arithmetic; gathering the windows and contracting once is 33.3 ms
        # -> 4.3 ms over a whole PNoise fold. two_k - sideband is never negative
        # (sideband <= 2 * max_sideband), so the gather reproduces the slices.
        two_k = 2 * int(max_sideband)
        offsets = np.arange(nb)
        windows = flicker_vector[(two_k - offsets)[:, None] + offsets[None, :]]
        modulated = np.einsum("rt,srtq->sq", zterm, windows, optimize=True)
        contribution += float(np.sum(
            (modulated.real ** 2 + modulated.imag ** 2)
            / (nu ** float(flicker_exponent))[:, None]
        ))
    return max(contribution, 0.0)


def _merge_sizes_and_nf(sizes, nf, pss_result):
    all_sizes = dict(pss_result.get("all_sizes", sizes))
    all_sizes.update(pss_result.get("switch_sizes", {}))

    if "all_nf" in pss_result and nf is None:
        all_nf = pss_result["all_nf"]
    else:
        if isinstance(nf, dict):
            all_nf = dict(nf)
        elif nf is None:
            all_nf = {}
        else:
            all_nf = {"__global__": nf}
        if "__global__" in all_nf:
            global_nf = all_nf.pop("__global__")
            all_nf = {name: global_nf for name in all_sizes}
        all_nf.update(pss_result.get("switch_nf", {}))
    if not all_nf:
        all_nf = None
    return all_sizes, all_nf



def _periodic_interp(t_src, y_src, t_dst, period):
    return np.interp(t_dst, t_src, np.asarray(y_src, float), period=period)


def _static_bias_from_pss(topo, tbias, pss_result):
    if pss_result.get("current_inputs"):
        return None
    if any(not _is_constant_wave(v) for v in pss_result.get("inputs", {}).values()):
        return None
    if any(not _is_constant_wave(pss_result["nodes"][node]) for node in topo.solved):
        return None

    out = dict(tbias)
    inputs = pss_result.get("inputs", {})
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})
    for node, key in node_inputs.items():
        if key not in inputs or node not in topo.rails:
            return None
        value = float(np.asarray(inputs[key], float)[0])
        ref = topo.rails[node]
        if isinstance(ref, str):
            out[ref] = value
        elif abs(float(ref) - value) > 1e-9 * max(1.0, abs(value)):
            return None

    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in getattr(topo, "transient_inputs", {}).items():
        if key not in inputs or dev not in dev_by_name:
            return None
        gate = dev_by_name[dev][1]
        if gate in topo.idx or gate not in topo.rails:
            return None
        value = float(np.asarray(inputs[key], float)[0])
        ref = topo.rails[gate]
        if isinstance(ref, str):
            out[ref] = value
        elif abs(float(ref) - value) > 1e-9 * max(1.0, abs(value)):
            return None
    return out


def _try_lti_noise_fast_path(sizes, bias, freqs, *, pss_result, nf, corner,
                             band, gains, pac_result, input_drive,
                             noise_devices, gds_noise_devices,
                             model_types=None, device_kwargs=None):
    if noise_devices is not None or gds_noise_devices:
        return None
    topo = pss_result["topology"]
    tbias = _static_bias_from_pss(topo, dict(pss_result.get("bias", bias)), pss_result)
    if tbias is None:
        return None
    x0_guess = dict(zip(topo.solved, np.asarray(pss_result["x0"], float)))
    noise = noise_analysis(
        sizes, tbias, freqs, corner=corner, x0_guess=x0_guess, topo=topo, nf=nf,
        model_types=model_types, device_kwargs=device_kwargs,
    )
    if noise is None:
        return None
    if gains is None:
        if pac_result is None:
            if input_drive is None:
                raise ValueError("gains, pac_result, or input_drive is required")
            pac_result = pac_solve(
                sizes, tbias, freqs, pss_result=pss_result,
                input_drive=input_drive, nf=nf, corner=corner,
            )
        gains = pac_result["gains"]
    gains = np.asarray(gains, float)
    out_psd = np.asarray(noise["out_psd"], float)
    irn_psd = out_psd / np.maximum(gains ** 2, 1e-300)
    return {
        "freqs": np.asarray(freqs, float),
        "f_chop": 1.0 / float(pss_result.get("period", 1.0)),
        "fundamental": 1.0 / float(pss_result.get("period", 1.0)),
        "out_psd": out_psd,
        "out_asd": np.sqrt(out_psd),
        "dev_psd": noise.get("dev_psd", {}),
        "gains": gains,
        "irn_psd": irn_psd,
        "irn_uV_band": band_rms(freqs, irn_psd, band[0], band[1]) * 1e6,
        "out_uV_band": band_rms(freqs, out_psd, band[0], band[1]) * 1e6,
        "max_sideband": 0,
        "n_period_samples": 0,
        "pss": pss_result,
        "pac": pac_result,
        "noise": noise,
        "method": "lti_noise_fast_path",
        "pnoise_linearization_cache_hit": False,
        "pnoise_hb_cache_hit": False,
        "pnoise_adjoint_cache_hits": 0,
        "pnoise_cache_enabled": False,
        "pnoise_hb_size": 0,
        "pnoise_hb_solve_count": 0,
        "pnoise_noise_source_count": len(noise.get("dev_psd", {})),
        "pnoise_rust_hb_used": False,
        "pnoise_rust_fold_used": False,
    }


def _hb_blocks(Gf, Cf, K, N, n, fundamental, *, charge_caps=False):
    """Dense HB conversion blocks (compiled kernel)."""
    from ._rust_periodic import hb_blocks

    return hb_blocks(Gf, Cf, K, fundamental, charge_caps)


def _hb_blocks_sparse(Gf, Cf, K, N, n, fundamental, drop_tol=0.0,
                      *, charge_caps=False):
    if _sp is None:
        raise RuntimeError("scipy.sparse is required for sparse PNoise HB")
    nb = 2 * K + 1
    size = nb * n
    y_rows = []
    y_cols = []
    y_data = []
    c_rows = []
    c_cols = []
    c_data = []
    for kr_i in range(nb):
        kr = kr_i - K
        br = kr_i * n
        for kc_i in range(nb):
            kc = kc_i - K
            sideband = kr if charge_caps else kc
            sideband_omega = 2.0j * np.pi * sideband * fundamental
            bc = kc_i * n
            coeff_idx = (kr - kc) % N
            c_block = Cf[coeff_idx]
            y_block = Gf[coeff_idx] + sideband_omega * c_block
            if drop_tol > 0.0:
                y_nz = np.nonzero(np.abs(y_block) > drop_tol)
                c_nz = np.nonzero(np.abs(c_block) > drop_tol)
            else:
                y_nz = np.nonzero(y_block)
                c_nz = np.nonzero(c_block)
            if len(y_nz[0]):
                y_rows.extend((br + y_nz[0]).tolist())
                y_cols.extend((bc + y_nz[1]).tolist())
                y_data.extend(y_block[y_nz].tolist())
            if len(c_nz[0]):
                c_rows.extend((br + c_nz[0]).tolist())
                c_cols.extend((bc + c_nz[1]).tolist())
                c_data.extend(c_block[c_nz].tolist())
    Y_base = _sp.csc_matrix((y_data, (y_rows, y_cols)), shape=(size, size),
                            dtype=np.complex128)
    C_block = _sp.csc_matrix((c_data, (c_rows, c_cols)), shape=(size, size),
                             dtype=np.complex128)
    Y_base.sum_duplicates()
    C_block.sum_duplicates()
    Y_base.eliminate_zeros()
    C_block.eliminate_zeros()
    return Y_base, C_block


def _to_sparse_hb(Y_base, C_block):
    if _sp is None:
        raise RuntimeError("scipy.sparse is required for sparse PNoise HB")
    Y_sparse = _sp.csc_matrix(Y_base)
    C_sparse = _sp.csc_matrix(C_block)
    Y_sparse.eliminate_zeros()
    C_sparse.eliminate_zeros()
    return Y_sparse, C_sparse


def _sparse_density(mat):
    if mat is None:
        return 1.0
    total = mat.shape[0] * mat.shape[1]
    return 0.0 if total == 0 else float(mat.nnz) / float(total)


def _estimate_hb_sparse_density(Gf, Cf, K, N, n, drop_tol=0.0):
    nb = 2 * K + 1
    counts = np.zeros(N, dtype=float)
    for k in range(N):
        if drop_tol > 0.0:
            mask = (np.abs(Gf[k]) > drop_tol) | (np.abs(Cf[k]) > drop_tol)
        else:
            mask = (Gf[k] != 0.0) | (Cf[k] != 0.0)
        counts[k] = float(np.count_nonzero(mask))
    total = 0.0
    for kr in range(-K, K + 1):
        for kc in range(-K, K + 1):
            total += counts[(kr - kc) % N]
    denom = float(nb * nb * n * n)
    return 0.0 if denom == 0.0 else total / denom


def _resolve_hb_solver(requested, hb_size, sparse_density,
                       sparse_min_size, sparse_max_density):
    solver = str(requested or "auto").lower()
    if solver not in _HB_SOLVERS:
        raise ValueError(f"hb_solver must be one of {sorted(_HB_SOLVERS)}")
    if solver != "auto":
        if solver in {"sparse", "iterative"} and (_sp is None or _spla is None):
            return "dense"
        return solver
    if (_sp is not None and _spla is not None and
            int(hb_size) >= int(sparse_min_size) and
            float(sparse_density) <= float(sparse_max_density)):
        return "sparse"
    return "dense"


def _block_jacobi_preconditioner(Gf, Cf, K, n, fundamental, freq):
    if _spla is None:
        return None
    nb = 2 * K + 1
    G0 = np.asarray(Gf[0], dtype=np.complex128)
    C0 = np.asarray(Cf[0], dtype=np.complex128)
    factors = []
    for ki in range(nb):
        kh = ki - K
        block = (G0 + (2.0j * np.pi * (float(freq) + kh * fundamental)) * C0).T
        if _la is not None:
            try:
                factors.append(("lu", _la.lu_factor(block)))
                continue
            except Exception as exc:
                diagnostics.note("pnoise.lu_factor_fail", exc)
        factors.append(("dense", block))

    def apply(rhs):
        rhs = np.asarray(rhs, dtype=np.complex128)
        out = np.empty_like(rhs)
        for ki, factor in enumerate(factors):
            lo = ki * n
            hi = lo + n
            mode, data = factor
            try:
                if mode == "lu" and _la is not None:
                    out[lo:hi] = _la.lu_solve(data, rhs[lo:hi])
                else:
                    out[lo:hi] = np.linalg.solve(data, rhs[lo:hi])
            except Exception as exc:
                diagnostics.note("pnoise.block_solve_lstsq", exc)
                mat = data if mode != "lu" else (
                    G0 + (2.0j * np.pi * (float(freq) + (ki - K) * fundamental)) * C0
                ).T
                out[lo:hi] = np.linalg.lstsq(mat, rhs[lo:hi], rcond=None)[0]
        return out

    size = nb * n
    return _spla.LinearOperator((size, size), matvec=apply, dtype=np.complex128)


def _solve_hb_adjoint(Y_base, C_block, Y_sparse, C_sparse, freq, e, solver,
                      iterative_tol, iterative_maxiter, preconditioner=None):
    omega = 2j * np.pi * float(freq)
    info = {
        "solver": solver,
        "iterative_info": 0,
        "iterative_iterations": 0,
        "iterative_fallback": False,
        "dense_fallback": False,
        "preconditioner": "none" if preconditioner is None else "block_jacobi",
    }
    if solver == "dense":
        Y = Y_base + omega * C_block
        try:
            return np.linalg.solve(Y.T, e), info
        except np.linalg.LinAlgError:
            info["dense_fallback"] = True
            return np.linalg.lstsq(Y.T, e, rcond=None)[0], info

    if _sp is None or _spla is None:
        info["solver"] = "dense"
        info["dense_fallback"] = True
        Y = Y_base + omega * C_block
        try:
            return np.linalg.solve(Y.T, e), info
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(Y.T, e, rcond=None)[0], info

    Y = Y_sparse + omega * C_sparse
    A = Y.T.tocsc()
    if solver == "iterative":
        maxiter = None if iterative_maxiter is None else int(iterative_maxiter)
        iter_count = {"n": 0}

        def _cb(_value):
            iter_count["n"] += 1

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    adj, gmres_info = _spla.gmres(
                        A, e, rtol=float(iterative_tol), atol=0.0,
                        maxiter=maxiter, M=preconditioner, callback=_cb,
                        callback_type="pr_norm")
                except TypeError:
                    adj, gmres_info = _spla.gmres(
                        A, e, rtol=float(iterative_tol), atol=0.0,
                        maxiter=maxiter, M=preconditioner, callback=_cb)
            info["iterative_info"] = int(gmres_info)
            info["iterative_iterations"] = int(iter_count["n"])
            if gmres_info == 0 and np.all(np.isfinite(adj)):
                return adj, info
        except Exception as exc:
            diagnostics.note("pnoise.gmres_fail", exc)
            info["iterative_info"] = -1
        info["iterative_fallback"] = True

    try:
        adj = _spla.spsolve(A, e)
        if np.all(np.isfinite(adj)):
            return adj, info
    except Exception as exc:
        diagnostics.note("pnoise.spsolve_fail", exc)
    info["dense_fallback"] = True
    if Y_base is None or C_block is None:
        dense = Y.toarray()
    else:
        dense = Y_base + omega * C_block
    try:
        return np.linalg.solve(dense.T, e), info
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(dense.T, e, rcond=None)[0], info


def _time_domain_pnoise_adjoint(Gf, Cf, e, freqs, K, n_state, fundamental,
                                *, _force_direct=False):
    """Truncation-free pnoise adjoint via the Floquet BVP (dual of the TD-PAC).

    The cyclostationary fold only needs the per-device per-sideband adjoint
    transfer ``Z_r``; the HB path gets them from ``Y_HB^H adj = e`` truncated at
    K.  Here we solve the periodic block-bidiagonal ``F^H ζ = c``, where ``F`` is
    the BE time-stepping operator of the SAME ``G(t)/C(t)`` (``Gf/Cf`` ifft'd).
    Real Gt/Ct ⇒ ``F^H = F^T`` except the periodic corner phase (``1/γ``); the
    output weight ``w`` is the baseband block of ``e``; ``Z_r = FFT(ζ·e^{jωt})
    [(-r)%N]`` assembled into the ``[(r+K)·n_state+node]`` vector the fold indexes.
    The adjoint is exact in the sideband index (no K-truncation of the conversion);
    its only error is the BE 1st-order time discretization, controlled by N
    (``n_period_samples``; converged by ~640).  Returns ``adjs`` (nfreq, nb·n).

    **Factor-once (Woodbury).** ``F(γ)`` differs from a reference ``F(γ0)`` ONLY in
    the ``ns×ns`` periodic corner ``-BT[0]/γ`` (the block-bidiagonal bulk is
    frequency-independent).  So we ``splu`` ``F(γ0)`` ONCE and correct each
    frequency with a rank-``ns`` update instead of refactoring the ``N·ns`` sparse
    matrix per frequency (measured 6.6× faster, bit-identical to ~1e-13).  With
    ``F(γ)=F(γ0)+U·d·Wᵀ`` (``U`` = corner block-row ``N-1``, ``W`` = block-col 0,
    ``d=-BT[0](1/γ−1/γ0)``, all restricted to the corner's nonzero rows --
    the states that carry charge -- so the update's rank is theirs, not ns)::

        F(γ)⁻¹c = y0 − Z (I + d·M0)⁻¹ d·q,   y0=F(γ0)⁻¹c, Z=F(γ0)⁻¹U,
                                              M0=Z[block0], q=y0[block0]

    ``γ0`` = the median in-band frequency keeps ``|d|`` small; ``F(γ0)`` is the
    well-conditioned periodic operator (bounded inverse ⇒ no open-loop blow-up, so
    the direct-``splu`` overflow guard is preserved).  Any degeneracy (a Floquet
    resonance ⇒ singular ``I+d·M0`` ⇒ a non-finite ``ζ``) falls back to a fresh
    per-frequency ``splu``, keeping bit-parity with the direct solve.
    """
    if _spla is None or _sp is None:
        return None
    N = int(Gf.shape[0]); ns = int(n_state)
    period = 1.0 / float(fundamental); h = period / N
    Gt = np.fft.ifft(Gf * N, axis=0); Ct = np.fft.ifft(Cf * N, axis=0)
    tm = np.arange(N) * h
    w = np.asarray(e[K * ns:(K + 1) * ns], dtype=complex)  # baseband block = output weights
    A = Ct / h + Gt; Bm = np.roll(Ct, 1, axis=0) / h
    AT = np.transpose(A, (0, 2, 1)); BT = np.transpose(Bm, (0, 2, 1))
    # Each block is stamped on its structural pattern only -- the entries
    # nonzero at some sample of the period. Explicit zeros would be kept by
    # ``csc_matrix`` as structural nonzeros, and SuperLU would then fill every
    # ns x ns block densely (a compact model's internal unknowns make ns large
    # and the blocks a few percent dense).
    a_r, a_c = np.nonzero(np.abs(AT).max(axis=0))
    b_r, b_c = np.nonzero(np.abs(BT).max(axis=0))
    # frequency-independent block-bidiagonal of F^H: diag AT[m], super -BT[m+1].
    ri = []; ci = []; va = []
    for mm in range(N):
        ri.append(mm * ns + a_r); ci.append(mm * ns + a_c); va.append(AT[mm][a_r, a_c])
        if mm < N - 1:
            ri.append(mm * ns + b_r); ci.append((mm + 1) * ns + b_c)
            va.append(-BT[mm + 1][b_r, b_c])
    RI = np.concatenate(ri); CI = np.concatenate(ci); VA = np.concatenate(va)
    crow = (N - 1) * ns + b_r; ccol = b_c                    # corner (row N-1, col 0)
    Rall = np.concatenate([RI, crow]); Call = np.concatenate([CI, ccol])
    # The corner has rank at most its nonzero row count: only states that
    # carry charge couple one period to the next.
    corner_rows = np.unique(b_r)
    nb = 2 * K + 1
    freqs = np.asarray(freqs, dtype=float)
    adjs = np.empty((len(freqs), nb * ns), dtype=complex)

    def _rhs(wf):
        return ((1.0 / N) * np.exp(-1j * wf * tm)[:, None] * w[None, :]).ravel()

    def _zeta_direct(wf):
        """Robust reference: build F(γ) and factor it fresh (per-frequency splu)."""
        gamma = np.exp(1j * wf * period)
        Vall = np.concatenate([VA, -BT[0][b_r, b_c] / gamma])
        F = _sp.csc_matrix((Vall, (Rall, Call)), shape=(N * ns, N * ns))
        return _spla.splu(F).solve(_rhs(wf)).reshape(N, ns)

    def _store(fi, wf, zeta):
        Fh = np.fft.fft(zeta * np.exp(1j * wf * tm)[:, None], axis=0)
        for j, rr in enumerate(range(-K, K + 1)):
            adjs[fi, j * ns:(j + 1) * ns] = Fh[(-rr) % N]

    # Factor F(γ0) once (γ0 = median in-band freq); reuse it across all frequencies.
    # ``_force_direct`` (tests/parity) skips the factor-once shortcut so every
    # frequency takes the reference ``_zeta_direct`` splu — the exact path the
    # per-frequency fallback uses, letting a test assert Woodbury == direct.
    lu = None
    if not _force_direct:
        try:
            ref = len(freqs) // 2
            g0 = np.exp(1j * 2.0 * np.pi * float(freqs[ref]) * period); inv_g0 = 1.0 / g0
            Vall0 = np.concatenate([VA, -BT[0][b_r, b_c] * inv_g0])
            lu = _spla.splu(_sp.csc_matrix((Vall0, (Rall, Call)), shape=(N * ns, N * ns)))
            # Corner block-row N-1 restricted to its nonzero rows: the update
            # U·d·Wᵀ only reaches those rows, so the Woodbury rank is theirs.
            r = len(corner_rows)
            U = np.zeros((N * ns, r), dtype=complex)
            U[(N - 1) * ns + corner_rows, np.arange(r)] = 1.0
            Z = lu.solve(U); M0 = Z[:ns]; Ins = np.eye(r, dtype=complex)
        except Exception as exc:                                   # pragma: no cover
            diagnostics.note("pnoise.td_woodbury_setup_fail", exc)
            lu = None

    n_fallback = 0
    for fi, f in enumerate(freqs):
        wf = 2.0 * np.pi * float(f)
        zeta = None
        if lu is not None:
            try:
                # numpy's BLAS matmul sets spurious FPE flags on padding lanes; the
                # np.isfinite guard below catches any *real* blow-up and falls back.
                with np.errstate(all='ignore'):
                    y0 = lu.solve(_rhs(wf))
                    d = -BT[0][corner_rows] * (1.0 / np.exp(1j * wf * period) - inv_g0)
                    m = np.linalg.solve(Ins + d @ M0, d @ y0[:ns])
                    z = y0 - Z @ m
                if np.isfinite(z).all():
                    zeta = z.reshape(N, ns)
            except Exception:
                zeta = None
        if zeta is None:
            n_fallback += 1
            zeta = _zeta_direct(wf)
        _store(fi, wf, zeta)
    if lu is not None and n_fallback:
        diagnostics.note("pnoise.td_woodbury_freq_fallback",
                         detail=f"{n_fallback}/{len(freqs)} freqs")
    return adjs


def _sample_orbit_noise(devices, dev_inst, all_sizes, all_nf, corner,
                        gated_noise, n_samples, term_value, engine_noise):
    """Every device's noise at each of ``n_samples`` orbit samples.

    ``term_value(node, m)`` is a terminal voltage at sample ``m`` and
    ``engine_noise(name, m)`` the ``(white, 1 Hz flicker)`` drain-source PSD
    of a device the engine carries. Returns ``(Sth, Sfl, terminal_white,
    terminal_flicker_factor, terminal_flicker_exponents)``: per-sample scalar
    PSDs ``(devices, n_samples)`` and, for compact models with a terminal
    noise matrix, ``(n_samples, 4, 4)`` white matrices and flicker factors.
    """
    N = int(n_samples)
    Sth = np.zeros((len(devices), N))
    Sfl = np.zeros((len(devices), N))
    terminal_white = {}
    terminal_flicker_factor = {}
    terminal_flicker_exponents = {}
    for j, (name, _d, _g, _s) in enumerate(devices):
        if getattr(dev_inst[name], "HAS_TERMINAL_NOISE", False):
            terminal_white[j] = np.zeros((N, 4, 4), dtype=complex)
            terminal_flicker_factor[j] = np.zeros((N, 4, 4), dtype=complex)
            terminal_flicker_exponents[j] = []
    # Devices whose terminal noise comes straight from the compact model and
    # which nothing conductance-gates: the whole set is re-biased and read
    # back one orbit sample per compiled-backend call. Everything else stays
    # on the scalar loop below.
    batch_entries = [
        (j, name, d, g, s) for j, (name, d, g, s) in enumerate(devices)
        if j in terminal_white and name not in gated_noise
    ]
    batched_rows = set()
    batch = open_orbit_batch(
        (dev_inst[item[1]] for item in batch_entries), n_samples=N)
    if batch is not None:
        try:
            with batch:
                white_grid, flicker_grid, exponents = _batched_terminal_noise(
                    batch, batch_entries, N, term_value)
        except Exception as exc:
            # Re-run the set through the scalar adapter instead of guessing:
            # it names the offending device, which a batch status cannot.
            # Nothing has been written yet, so the scalar loop below simply
            # covers every device as if the batch had never been opened.
            diagnostics.note(
                "pnoise.terminal_noise_batch_fallback", exc,
                detail="periodic terminal-noise batch failed; "
                       "re-evaluating device by device",
            )
        else:
            terminal_white.update(white_grid)
            terminal_flicker_factor.update(flicker_grid)
            terminal_flicker_exponents.update(exponents)
            batched_rows = set(white_grid)
    for m in range(N):
        for j, (name, d, g, s) in enumerate(devices):
            if j in batched_rows:
                continue
            Vs = term_value(s, m)
            Vd = term_value(d, m)
            Vg = term_value(g, m)
            if name in gated_noise:
                # Only the conductance-gated branch reads the small-signal
                # operating point. Evaluating it for every device would be a
                # second full compact-model solve per orbit sample whose
                # result the other two branches discard. Gated devices
                # are compact models with a terminal noise matrix (see
                # above), whose own linearization supplies gds.
                p = get_ss_params(
                    all_sizes[name][0], all_sizes[name][1], Vs, Vd, Vg,
                    corner=dev_corner(corner, name), nf=dev_nf(all_nf, name),
                    dev_inst=dev_inst[name],
                )
                S_th = 4.0 * _KB * _TEMP * abs(p["gds"])
                terminal_white[j][m, 0, 0] = S_th
                terminal_white[j][m, 2, 2] = S_th
                terminal_white[j][m, 0, 2] = -S_th
                terminal_white[j][m, 2, 0] = -S_th
                continue
            elif j in terminal_white:
                try:
                    noise = dev_inst[name].get_terminal_noise(
                        Vs, Vd, Vg, frequency=_FLICKER_REFERENCE_HZ)
                    white = noise.components.get("white")
                    flicker = noise.components.get("flicker")
                    if white is not None:
                        terminal_white[j][m] = 0.5 * (white + white.conj().T)
                    if flicker is not None:
                        terminal_flicker_factor[j][m] = (
                            _psd_matrix_sqrt(flicker))
                        probe = dev_inst[name].get_terminal_noise(
                            Vs, Vd, Vg, frequency=_FLICKER_PROBE_HZ
                        ).components.get("flicker")
                        exponent = (
                            float(_flicker_exponent(flicker, probe))
                            if probe is not None else float("nan")
                        )
                        if np.isfinite(exponent):
                            terminal_flicker_exponents[j].append(exponent)
                    continue
                except Exception as exc:
                    raise ModelEvaluationError(
                        name, "periodic terminal-noise evaluation", exc
                    ) from exc
            else:
                # The device's own noise statements at the engine's orbit
                # state (internal nodes included).
                S_th, S_fl1 = engine_noise(name, m)
            Sth[j, m] = max(float(S_th), 0.0)
            Sfl[j, m] = max(float(S_fl1), 0.0)
    return (Sth, Sfl, terminal_white, terminal_flicker_factor,
            terminal_flicker_exponents)


def _assemble_noise_sources(devices, topo, samples, count, harmonics):
    """Fold-ready noise sources from per-sample PSDs.

    ``harmonics(values, axis)`` turns the sample axis into Fourier
    coefficients laid out like an FFT of length ``count``. Thermal noise is
    white, so its cyclostationary matrix is the Toeplitz of its POWER's
    harmonics. Flicker is a MODULATED stationary 1/f source i(t)=m(t)*n(t)
    with the modulation amplitude m(t)=sqrt(PWR(t)); its harmonic matrix is
    built from the harmonics of m(t), NOT of the power. (FFT(PWR) with a
    separable 1/sqrt(nu_k nu_l) weight over-counts a strongly-modulated 1/f
    source by <PWR>/<sqrt(PWR)>^2 -- several-fold for a hard switch whose
    PWR ∝ Ich(t)^2 spikes during conduction.)
    """
    Sth, Sfl, terminal_white, terminal_flicker_factor, exponents_by_row = samples
    idx = topo.idx
    Sthf = harmonics(Sth, 1)
    Mflf = harmonics(np.sqrt(Sfl), 1)
    sources = []
    for j, (name, d, g, s) in enumerate(devices):
        if j in terminal_white:
            exponents = exponents_by_row[j]
            flicker_exponent = (
                float(np.median(exponents)) if exponents else 1.0)
            sources.append((
                name,
                (idx.get(d), idx.get(g), idx.get(s), None),
                flicker_exponent,
                harmonics(terminal_white[j], 0),
                harmonics(terminal_flicker_factor[j], 0),
            ))
        else:
            sources.append((name, idx.get(d), idx.get(s), Sthf[j], Mflf[j]))
    for name, a, b, R in topo.resistors:
        sth = np.zeros(count, dtype=complex)
        sfl = np.zeros(count, dtype=complex)
        sth[0] = 4.0 * _KB * _TEMP / float(R)
        sources.append((name, idx.get(a), idx.get(b), sth, sfl))
    return sources


def _discrete_pnoise_setup(all_sizes, all_nf, tbias, pss_result, freqs, K,
                           fundamental, *, devices, corner, gated_noise,
                           switch_noise_conductance_gated, rails, node_inputs,
                           model_types, device_kwargs, cache=True):
    """Noise sources and sideband adjoints on the engine's own discretization.

    Each source is evaluated at every step of the orbit record (its own PSD
    at that step's operating point) and its harmonics are the exact
    quadrature of those samples; the adjoints ``Z_r`` are the transpose of
    the same discrete operator PAC solves (see
    :mod:`circuitopt.periodic_discrete`). Returns ``(noise_sources, adjs,
    cache_hit, meta)`` with ``adjs`` laid out ``[(r+K)*n + node]``, or
    ``None`` when the discrete path does not apply.
    """
    from .periodic_discrete import build_operator, orbit_record

    topo = pss_result["topology"]
    idx = topo.idx
    try:
        record = orbit_record(all_sizes, all_nf, tbias, pss_result,
                              noise=True, cache=cache)
    except ValueError as exc:
        diagnostics.note("pnoise.discrete_record_unavailable", exc)
        return None
    if record is None:
        return None
    op = build_operator(
        record, topo, cache=cache,
        cache_store=pss_result.setdefault("_discrete_operator_cache", {}))
    if op is None:
        return None
    lin = record["lin"]
    count = 4 * int(K) + 2
    key = ("pnoise_discrete_sources_v1", id(lin), count, float(fundamental),
           tuple(sorted(gated_noise)), bool(switch_noise_conductance_gated))
    store = pss_result.setdefault("_pnoise_cache", {}) if cache else {}
    cache_hit = key in store
    if cache_hit:
        sources = store[key]
    else:
        nodes, inputs = record["nodes"], record["inputs"]

        def term_value(node, m):                  # m = step m+1 of the record
            if node in idx:
                return nodes[node][m + 1]
            if node in node_inputs:
                return inputs[node_inputs[node]][m + 1]
            return rails[node]

        rows = {name: k for k, name in enumerate(lin["devices"])}
        white = np.asarray(lin["noise"]["white"], float)
        flicker = np.asarray(lin["noise"]["flicker"], float)

        def engine_noise(name, m):
            return white[m + 1, rows[name]], flicker[m + 1, rows[name]]

        dev_inst = build_devices(all_sizes, nf=all_nf, corner=corner, topo=topo,
                                 model_types=model_types,
                                 device_kwargs=device_kwargs)
        samples = _sample_orbit_noise(
            devices, dev_inst, all_sizes, all_nf, corner, gated_noise,
            op.M - 1, term_value, engine_noise)

        def harmonics(values, axis):
            moved = np.moveaxis(np.asarray(values), axis, 0)
            return np.moveaxis(op.harmonics(moved, count, fundamental), 0, axis)

        sources = _assemble_noise_sources(devices, topo, samples, count, harmonics)
        if cache:
            store[key] = sources
    t0 = time.perf_counter()
    try:
        with np.errstate(all="ignore"):
            Z = op.adjoint(freqs, K, fundamental)              # (nf, nb, n)
    except FloatingPointError as exc:
        diagnostics.note("pnoise.discrete_adjoint_fail", exc)
        return None
    adjs = Z.reshape(len(freqs), -1)
    meta = {"n_internal": op.n_internal, "steps": op.M - 1,
            "state_size": op.S - topo.n_branches,
            "adjoint_time_s": time.perf_counter() - t0}
    return sources, adjs, cache_hit, meta


def pnoise_solve(sizes: Mapping[str, tuple[float, float]], bias: Mapping[str, float],
                 freqs: np.ndarray, *, pss_result: dict, fundamental: float | None = None,
                 nf: int | Mapping[str, int] | None = None,
                 corner: str | Mapping[str, Any] | None = None,
                 max_sideband: int = 10, n_period_samples: int = 384,
                 time_domain: bool = False, discrete: bool = True,
                 band: tuple[float, float] = (0.05, 100.0), gains: Any = None,
                 pac_result: dict | None = None,
                 input_drive: Mapping[str, complex] | None = None,
                 noise_devices: Sequence[str] | None = None,
                 gds_noise_devices: Sequence[str] | None = None,
                 switch_noise_conductance_gated: bool = True,
                 cache_linearization: bool = True, lti_fast_path: bool = True,
                 hb_solver: str = "auto", hb_sparse_min_size: int = 384,
                 hb_sparse_max_density: float = 0.12, hb_sparse_drop_tol: float = 0.0,
                 iterative_tol: float = 1e-10, iterative_maxiter: int = 10,
                 profile: bool = False,
                 binding: CircuitBinding | None = None) -> dict:
    """Solve periodic output noise around a PSS orbit.

    The circuit is linearized along the supplied PSS trajectory.  Fourier
    coefficients of ``G(t)`` and ``C(t)`` form the harmonic-balance conversion
    matrix, and an adjoint solve folds cyclostationary device/resistor noise to
    the baseband output.

    If ``gains`` is not supplied, pass either ``pac_result`` or ``input_drive``;
    the latter lets this function run :func:`pac_solve` and compute input-
    referred noise with the same sideband-0 convention.

    ``gds_noise_devices`` replaces the named devices' noise by ``4kT|gds|``
    (no flicker) from their own linearization. It applies to compact models
    that return a terminal noise matrix (the BSIM4/ngspice PDKs); a device the
    engine carries (the Verilog-A OTFT) always contributes its own noise
    statements at its orbit state and is listed in
    ``pnoise_engine_noise_devices_not_gated`` instead.

    ``binding`` is an optional :class:`CircuitBinding`. Only its ``nf`` and
    ``corner`` fill in for the matching signature kwargs —
    ``topo``/``model_types``/``device_kwargs`` travel with ``pss_result`` and are
    NOT overridden. Explicit non-None ``nf``/``corner`` still win, and both still
    fall back to ``pss_result`` after this. binding=None reproduces the legacy path.

    ``discrete=True`` (default) solves on the engine's own discretization of
    the orbit: the adjoint is the transpose of the operator the transient
    integrated (its steps and integration rows), and each noise source enters
    at every step with its PSD at that step's operating point; the source
    harmonics are the exact quadrature of those samples (see
    :mod:`circuitopt.periodic_discrete`). ``max_sideband`` is then only the
    fold's sideband count and ``n_period_samples`` is unused.
    ``discrete=False`` selects the resampled paths: the record cell-averaged
    onto ``n_period_samples`` uniform samples, then the HB conversion matrix
    or, with ``time_domain=True``, the uniform-grid Floquet adjoint. The
    discrete path also falls back to them when it does not apply.
    """
    _, nf, corner, _, _, _ = resolve_binding(binding, nf=nf, corner=corner)
    freqs = np.asarray(freqs, float)
    if np.any(freqs < 0.0):
        raise ValueError("PNoise frequencies must be non-negative")
    topo = pss_result["topology"]
    n = topo.n
    idx = topo.idx
    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    if period <= 0.0:
        raise ValueError("PSS result must span one positive period")
    if corner is None:
        corner = pss_result.get("corner")
    if fundamental is None:
        fundamental = 1.0 / period
    fundamental = float(fundamental)
    if fundamental <= 0.0:
        raise ValueError("fundamental must be positive")

    N = int(n_period_samples)
    # The truncation-free TD adjoint is BE 1st-order in time; it needs a finer
    # grid than the (time-resolution-insensitive) HB fold to converge. Bump a
    # default-ish N up so the TD matches Cadence (~640+; see N-convergence note).
    if time_domain and N < 640:
        N = 768
    if N < 2:
        raise ValueError("n_period_samples must be at least 2")
    K = int(max_sideband)
    if K < 0:
        raise ValueError("max_sideband must be non-negative")
    # The HB conversion matrix reads G/C harmonics up to order 2K; sampling the
    # orbit below 4K points aliases those coefficients (sharp switch edges carry
    # slowly-decaying harmonics), so lift N above the Nyquist limit we depend on.
    N = max(N, 4 * K + 2)
    hb_solver_requested = str(hb_solver or "auto").lower()
    if hb_solver_requested not in _HB_SOLVERS:
        raise ValueError(f"hb_solver must be one of {sorted(_HB_SOLVERS)}")
    hb_sparse_min_size = int(hb_sparse_min_size)
    hb_sparse_max_density = float(hb_sparse_max_density)
    hb_sparse_drop_tol = float(hb_sparse_drop_tol)
    pnoise_warnings = []

    def add_warning(code, message):
        item = {"code": str(code), "message": str(message)}
        pnoise_warnings.append(item)
        warnings.warn(f"PNoise: {message}", RuntimeWarning, stacklevel=2)

    tbias = dict(pss_result.get("bias", bias))
    all_sizes, all_nf = _merge_sizes_and_nf(sizes, nf, pss_result)
    # per-device model binding (silicon) travels with the PSS result
    model_types = pss_result.get("model_types")
    device_kwargs = pss_result.get("device_kwargs")
    device_kwargs, corner = apply_silicon_corner(
        model_types, device_kwargs, corner)
    # Conductance gating (4kT*gds in place of a device's own noise) is for
    # compact models that hand back a terminal noise matrix. A device the
    # engine carries contributes its own noise statements at its orbit state
    # (internal nodes included), as Spectre does: for a switch those already
    # follow the channel through on and off, so there is nothing to gate.
    gated_noise = set()
    engine_noise_requested = ()
    requested_gate = (set(gds_noise_devices or ())
                      if switch_noise_conductance_gated else set())
    if requested_gate:
        probe = build_devices(all_sizes, nf=all_nf, corner=corner, topo=topo,
                              model_types=model_types,
                              device_kwargs=device_kwargs)
        gated_noise = {
            name for name in requested_gate
            if getattr(probe.get(name), "HAS_TERMINAL_NOISE", False)}
        engine_noise_requested = tuple(sorted(
            name for name in requested_gate - gated_noise if name in probe))
    if lti_fast_path:
        fast = _try_lti_noise_fast_path(
            all_sizes, tbias, freqs, pss_result=pss_result, nf=all_nf,
            corner=corner, band=band, gains=gains, pac_result=pac_result,
            input_drive=input_drive, noise_devices=noise_devices,
            gds_noise_devices=sorted(gated_noise),
            model_types=model_types, device_kwargs=device_kwargs,
        )
        if fast is not None:
            fast["f_chop"] = fundamental
            fast["fundamental"] = fundamental
            return fast

    rails = topo.rail_values(tbias)
    node_inputs = pss_result.get("node_inputs", {})
    t_uniform = np.linspace(0.0, period, N, endpoint=False)

    node_wave = {
        node: _periodic_interp(t_orbit, pss_result["nodes"][node], t_uniform, period)
        for node in topo.solved
    }
    input_wave = {
        key: _periodic_interp(t_orbit, val, t_uniform, period)
        for key, val in pss_result.get("inputs", {}).items()
    }
    devices = list(topo.devices)
    # The orbit record comes from the engine, where a Verilog-A device's
    # C(V)*ddt(V) is carried by its explicit ddt unknowns: C is the derivative
    # of the integrated charge, so the conversion is the charge form.
    charge_caps = True
    keep = set(noise_devices) if noise_devices is not None else None

    def term_value(node, m):
        if node in idx:
            return node_wave[node][m]
        if node in node_inputs:
            return input_wave[node_inputs[node]][m]
        return rails[node]

    # Exact discrete path: the adjoint of the engine's own discretization of
    # the orbit, with every noise source evaluated at each step's operating
    # point (no resampling, no cell averaging).
    discrete_used = False
    discrete_cache_hit = False
    if discrete:
        discrete_state = _discrete_pnoise_setup(
            all_sizes, all_nf, tbias, pss_result, freqs, K, fundamental,
            devices=devices, corner=corner, gated_noise=gated_noise,
            switch_noise_conductance_gated=switch_noise_conductance_gated,
            rails=rails, node_inputs=node_inputs,
            model_types=model_types, device_kwargs=device_kwargs,
            cache=cache_linearization)
        if discrete_state is not None:
            discrete_used = True
            (all_noise_sources, discrete_adjs, discrete_cache_hit,
             discrete_meta) = discrete_state

    lin_key = (
        "pnoise_engine_terminal_noise_v1",
        tuple(topo.solved),
        tuple(topo.devices),
        tuple(topo.resistors),
        tuple(topo.cap_list()),
        float(period),
        int(N),
        _freeze_sizes(all_sizes),
        _freeze_nf(all_nf),
        _freeze_kwargs(corner or {}),
        tuple(sorted(gated_noise)),
        bool(switch_noise_conductance_gated),
    )
    cache = pss_result.setdefault("_pnoise_cache", {}) if cache_linearization else {}
    cache_hit = bool(cache_linearization and lin_key in cache)
    t_linear0 = time.perf_counter()
    if discrete_used:
        cache_hit = discrete_cache_hit
        n_state = n
        n_internal = int(discrete_meta["n_internal"])
        noise_failure_count = 0
        noise_failure_devices = ()
        noise_failure_reason = ""
    elif cache_hit:
        lin = cache[lin_key]
        Gf = lin["Gf"]
        Cf = lin["Cf"]
        all_noise_sources = lin["noise_sources"]
        n_state = int(lin.get("n_state", Gf.shape[1]))
        n_internal = int(lin.get("n_internal", max(0, n_state - n)))
        noise_failure_count = int(lin.get("noise_failure_count", 0))
        noise_failure_devices = tuple(lin.get("noise_failure_devices", ()))
        noise_failure_reason = str(lin.get("noise_failure_reason", ""))
    else:
        dev_inst = build_devices(all_sizes, nf=all_nf, corner=corner, topo=topo,
                                 model_types=model_types,
                                 device_kwargs=device_kwargs)
        Gt, Ct, _gdrive, _cdrive, n_internal, orbit_noise = (
            _engine_orbit_linearization(
                all_sizes, all_nf, tbias, pss_result, N, noise=True))
        orbit_noise_row = {
            name: k for k, name in enumerate(orbit_noise["devices"])}
        n_state = Gt.shape[1]

        def engine_noise(name, m):
            row = orbit_noise_row[name]
            # Squared back: Mflf folds sqrt(Sfl), which is then the
            # cell-averaged modulation amplitude.
            return (orbit_noise["white"][row, m],
                    orbit_noise["flicker_amplitude"][row, m] ** 2)

        samples = _sample_orbit_noise(
            devices, dev_inst, all_sizes, all_nf, corner, gated_noise, N,
            term_value, engine_noise)
        noise_failure_count = 0
        noise_failure_devices = set()
        noise_failure_reason = ""
        Gf = np.fft.fft(Gt, axis=0) / N
        Cf = np.fft.fft(Ct, axis=0) / N
        all_noise_sources = _assemble_noise_sources(
            devices, topo, samples, N,
            lambda values, axis: np.fft.fft(values, axis=axis) / N)
        if cache_linearization:
            cache[lin_key] = {
                "Gf": Gf,
                "Cf": Cf,
                "noise_sources": all_noise_sources,
                "n_state": int(n_state),
                "n_internal": int(n_internal),
                "noise_failure_count": int(noise_failure_count),
                "noise_failure_devices": tuple(sorted(noise_failure_devices)),
                "noise_failure_reason": str(noise_failure_reason),
            }
    noise_failure_devices = tuple(sorted(noise_failure_devices))
    if noise_failure_count:
        raise SimulationInvalid(
            "model_evaluation_failed",
            "cached periodic-noise linearization contains failed device-noise "
            f"samples for: {', '.join(noise_failure_devices)}",
            analysis="pnoise",
        )
    linearization_time_s = time.perf_counter() - t_linear0

    noise_sources = [
        item for item in all_noise_sources
        if keep is None or item[0] in keep
    ]

    nb = 2 * K + 1
    ks = np.arange(-K, K + 1)
    m_grid = ks[:, None] - ks[None, :]
    out_w = topo.output_weights()

    def coeff(F, k):
        return F[np.asarray(k) % F.shape[0]]

    if not discrete_used:
        hb_key = ("pnoise_hb_v2", lin_key, int(K), float(fundamental),
                  float(hb_sparse_drop_tol),
                  "charge_caps" if charge_caps else "cvddt_caps")
        hb_cache_hit = bool(cache_linearization and hb_key in cache)
        hb_size = int(nb * n_state)
        sparse_density_estimate = _estimate_hb_sparse_density(
            Gf, Cf, K, N, n_state, drop_tol=hb_sparse_drop_tol)
        prefer_sparse = (
            hb_solver_requested in {"sparse", "iterative"} or
            (hb_solver_requested == "auto" and hb_size >= hb_sparse_min_size and
             _sp is not None and _spla is not None and
             sparse_density_estimate <= hb_sparse_max_density)
        )
        if hb_solver_requested in {"sparse", "iterative"} and (_sp is None or _spla is None):
            add_warning(
                "hb_sparse_unavailable",
                f"hb_solver={hb_solver_requested!r} requested, but scipy.sparse is "
                "unavailable; falling back to dense. This sparse/iterative PNoise "
                "degradation path is not fully supported yet.",
            )
        t_hb0 = time.perf_counter()
        Y_base = None
        C_block = None
        Y_sparse = None
        C_sparse = None
        hb_rust_used = False
        if hb_cache_hit:
            hb = cache[hb_key]
            Y_base = hb.get("Y_base")
            C_block = hb.get("C_block")
            Y_sparse = hb.get("Y_base_sparse")
            C_sparse = hb.get("C_block_sparse")
            hb_rust_used = bool(hb.get("rust_used", False))
        else:
            hb = {}
        if prefer_sparse and Y_sparse is None:
            try:
                if Y_base is not None and C_block is not None and hb_sparse_drop_tol == 0.0:
                    Y_sparse, C_sparse = _to_sparse_hb(Y_base, C_block)
                else:
                    Y_sparse, C_sparse = _hb_blocks_sparse(
                        Gf, Cf, K, N, n_state, fundamental,
                        drop_tol=hb_sparse_drop_tol, charge_caps=charge_caps)
                hb["Y_base_sparse"] = Y_sparse
                hb["C_block_sparse"] = C_sparse
            except Exception as exc:
                diagnostics.note("pnoise.sparse_assembly_failed", exc)
                add_warning(
                    "hb_sparse_assembly_failed",
                    "sparse/iterative HB matrix assembly failed "
                    f"({type(exc).__name__}); falling back to dense. This PNoise "
                    "degradation path is not fully supported yet.",
                )
                Y_sparse = None
                C_sparse = None
        sparse_density = (_sparse_density(Y_sparse)
                          if Y_sparse is not None else sparse_density_estimate)
        solver_used = _resolve_hb_solver(
            hb_solver_requested, hb_size, sparse_density,
            hb_sparse_min_size, hb_sparse_max_density)
        need_dense = solver_used == "dense" or Y_sparse is None or C_sparse is None
        if need_dense and (Y_base is None or C_block is None):
            Y_base, C_block = _hb_blocks(
                Gf, Cf, K, N, n_state, fundamental, charge_caps=charge_caps)
            hb_rust_used = True
            hb["Y_base"] = Y_base
            hb["C_block"] = C_block
            hb["rust_used"] = True
            if prefer_sparse and (Y_sparse is None or C_sparse is None) and hb_sparse_drop_tol == 0.0:
                try:
                    Y_sparse, C_sparse = _to_sparse_hb(Y_base, C_block)
                    hb["Y_base_sparse"] = Y_sparse
                    hb["C_block_sparse"] = C_sparse
                    sparse_density = _sparse_density(Y_sparse)
                    solver_used = _resolve_hb_solver(
                        hb_solver_requested, hb_size, sparse_density,
                        hb_sparse_min_size, hb_sparse_max_density)
                except Exception as exc:
                    diagnostics.note("pnoise.to_sparse_fail", exc)
        if solver_used in {"sparse", "iterative"} and (Y_sparse is None or C_sparse is None):
            solver_used = "dense"
            add_warning(
                "hb_sparse_matrix_missing",
                f"hb_solver={hb_solver_requested!r} could not build a sparse HB "
                "matrix; falling back to dense. This PNoise degradation path is not "
                "fully supported yet.",
            )
        sparse_nnz = int(Y_sparse.nnz) if Y_sparse is not None else 0
        if cache_linearization:
            cache[hb_key] = hb
        hb_assembly_time_s = time.perf_counter() - t_hb0

    else:
        hb_cache_hit = False
        hb_size = int(nb * n_state)
        sparse_density = sparse_density_estimate = 0.0
        solver_used = "none"
        hb_rust_used = False
        sparse_nnz = 0
        hb_assembly_time_s = 0.0

    harm_offsets = np.arange(nb, dtype=int) * n_state
    # thermal: Toeplitz of the power harmonics (white -> correct).
    # flicker: the sqrt(PWR) modulation harmonics M_{-2K..2K}; the fold builds the
    # cyclostationary matrix S_kl = sum_a M_{k-a} M*_{l-a} / nu_a from them.
    mvec_idx = np.arange(-2 * K, 2 * K + 1)
    source_grids = []
    for name, pi, qi, sth_coeff, sfl_coeff in noise_sources:
        if isinstance(pi, tuple):
            terminal_indices = tuple(
                None if terminal is None
                else harm_offsets + int(terminal)
                for terminal in pi
            )
            source_grids.append((
                name,
                terminal_indices,
                None,
                coeff(sth_coeff, m_grid),
                coeff(sfl_coeff, mvec_idx),
                "terminal",
                float(qi),
            ))
        else:
            source_grids.append((
                name,
                None if pi is None else harm_offsets + int(pi),
                None if qi is None else harm_offsets + int(qi),
                coeff(sth_coeff, m_grid),
                coeff(sfl_coeff, mvec_idx),
                "scalar",
                1.0,
            ))
    if not discrete_used:
        e = np.zeros(nb * n_state, dtype=complex)
        base0 = K * n_state
        for node, weight in out_w.items():
            e[base0 + idx[node]] = weight

        hb_preconditioner_kind = (
            "block_jacobi" if solver_used == "iterative" and _spla is not None
            else "none"
        )
        adj_cache = pss_result.setdefault("_pnoise_adjoint_cache", {}) if cache_linearization else {}
        adj_prefix = (
            "pnoise_adj_v1",
            lin_key,
            int(K),
            float(fundamental),
            float(hb_sparse_drop_tol),
            str(solver_used),
            float(iterative_tol) if solver_used == "iterative" else None,
            None if iterative_maxiter is None or solver_used != "iterative" else int(iterative_maxiter),
            hb_preconditioner_kind if solver_used == "iterative" else None,
            tuple((node, float(weight)) for node, weight in sorted(out_w.items())),
        )
        adj_cache_hits = 0
        hb_solve_count = 0
        hb_sparse_direct_count = 0
        hb_iterative_count = 0
        hb_iterative_fallbacks = 0
        hb_dense_fallbacks = 0
        hb_block_preconditioner_count = 0
        hb_iterative_infos = []
        hb_iterative_iterations = []
        # Ideal voltage sources: border the HB adjoint with branch-current unknowns appended
        # after the nb*n_state node block (external node positions in the fold stay
        # unchanged). Force the dense path; vsource circuits are small testbenches,
        # not the large chopper HB.
        nbr = topo.n_branches
        if nbr:
            if Y_base is None or C_block is None:
                Y_base, C_block, _, _ = _hb_blocks(
                    Gf, Cf, K, N, n_state, fundamental, charge_caps=charge_caps)
            all_branch_sources = list(topo.vsources) + list(topo.vcvs) + list(topo.ccvs)
            Binc = branch_incidence(all_branch_sources, idx, n)
            if n_state != n:
                Bpad = np.zeros((n_state, nbr))
                Bpad[:n, :] = Binc
                Binc = Bpad
            nt = nb * (n_state + nbr)
            Ya = np.zeros((nt, nt), dtype=complex)
            Ca = np.zeros((nt, nt), dtype=complex)
            Ya[:nb * n_state, :nb * n_state] = Y_base
            Ca[:nb * n_state, :nb * n_state] = C_block
            boff = nb * n_state
            for h in range(nb):
                r0, c0 = h * n_state, boff + h * nbr
                Ya[r0:r0 + n_state, c0:c0 + nbr] = Binc
                Ya[c0:c0 + nbr, r0:r0 + n_state] = Binc.T
            Y_base, C_block = Ya, Ca
            Y_sparse = C_sparse = None
            solver_used = "dense"
            e = np.concatenate([e, np.zeros(nb * nbr, dtype=complex)])

        adjs = np.empty((len(freqs), e.shape[0]), dtype=complex)
        t_solve0 = time.perf_counter()
        # Truncation-free time-domain Floquet adjoint (non-bordered case): replaces the
        # K-truncated HB adjoint solve with an exact-in-sideband sparse BVP solve. The
        # existing cyclostationary fold below is reused unchanged.
        td_adjs = (_time_domain_pnoise_adjoint(Gf, Cf, e, freqs, K, n_state, fundamental)
                   if (time_domain and nbr == 0) else None)
        pnoise_time_domain_used = td_adjs is not None
        if pnoise_time_domain_used:
            adjs = td_adjs
        for fi, freq in enumerate(freqs):
            if pnoise_time_domain_used:
                break
            freq = float(freq)
            adj_key = adj_prefix + (freq,)
            if cache_linearization and adj_key in adj_cache:
                adj = adj_cache[adj_key]
                adj_cache_hits += 1
            else:
                preconditioner = None
                if hb_preconditioner_kind == "block_jacobi":
                    preconditioner = _block_jacobi_preconditioner(
                        Gf, Cf, K, n_state, fundamental, freq)
                    if preconditioner is not None:
                        hb_block_preconditioner_count += 1
                adj, solve_info = _solve_hb_adjoint(
                    Y_base, C_block, Y_sparse, C_sparse, freq, e, solver_used,
                    iterative_tol, iterative_maxiter,
                    preconditioner=preconditioner)
                if solve_info["solver"] == "sparse":
                    hb_sparse_direct_count += 1
                elif solve_info["solver"] == "iterative":
                    hb_iterative_count += 1
                    hb_iterative_infos.append(int(solve_info["iterative_info"]))
                    hb_iterative_iterations.append(
                        int(solve_info["iterative_iterations"]))
                if solve_info["iterative_fallback"]:
                    hb_iterative_fallbacks += 1
                    hb_sparse_direct_count += 1
                if solve_info["dense_fallback"]:
                    hb_dense_fallbacks += 1
                    add_warning(
                        "hb_dense_fallback",
                        f"HB adjoint solve at {freq:g} Hz fell back to a dense or "
                        "least-squares solve. This PNoise degradation path is not "
                        "fully supported yet.",
                    )
                hb_solve_count += 1
                if cache_linearization:
                    adj_cache[adj_key] = adj
            adjs[fi] = adj
        hb_solve_time_s = time.perf_counter() - t_solve0

    else:
        hb_preconditioner_kind = "none"
        adj_cache_hits = hb_solve_count = hb_sparse_direct_count = 0
        hb_iterative_count = hb_iterative_fallbacks = hb_dense_fallbacks = 0
        hb_block_preconditioner_count = 0
        hb_iterative_infos = []
        hb_iterative_iterations = []
        nbr = 0
        pnoise_time_domain_used = False
        adjs = discrete_adjs
        hb_solve_time_s = float(discrete_meta["adjoint_time_s"])

    has_terminal_noise = any(
        source[-2] == "terminal" for source in source_grids)
    # The compiled fold accepts node-index adjoints only; bordered (vsource)
    # adjoints are wider and terminal-noise sources need the general path, so
    # those fold in Python below.
    use_rust_fold = nbr == 0 and not has_terminal_noise
    source_names = [name for name, *_ in source_grids]
    t_fold0 = time.perf_counter()
    if use_rust_fold:
        ns = len(source_grids)
        p_indices = np.full((ns, nb), -1, dtype=np.int64)
        q_indices = np.full((ns, nb), -1, dtype=np.int64)
        sth_stack = np.empty((ns, nb, nb), dtype=np.complex128)
        mfl_stack = np.empty((ns, 4 * K + 1), dtype=np.complex128)
        for si, (
                _name, p_idx, q_idx, sth_grid, mfl_vec, _kind, _exponent
        ) in enumerate(source_grids):
            if p_idx is not None:
                p_indices[si] = np.asarray(p_idx, dtype=np.int64)
            if q_idx is not None:
                q_indices[si] = np.asarray(q_idx, dtype=np.int64)
            sth_stack[si] = np.asarray(sth_grid, dtype=np.complex128)
            mfl_stack[si] = np.asarray(mfl_vec, dtype=np.complex128)
        args = (
            np.asarray(adjs, dtype=np.complex128),
            np.asarray(freqs, dtype=np.float64), int(K), float(fundamental),
            p_indices, q_indices, sth_stack, mfl_stack,
        )
        from ._rust_periodic import fold_psd

        out_psd, dev_stack = fold_psd(*args)
        dev_psd = {
            name: np.asarray(dev_stack[si], dtype=float)
            for si, name in enumerate(source_names)
        }
    else:
        out_psd = np.zeros(len(freqs))
        dev_psd = {name: np.zeros(len(freqs)) for name in source_names}
        two_k = 2 * K
        for fi, freq in enumerate(freqs):
            freq = float(freq)
            adj = adjs[fi]
            nu = np.abs(freq + ks * fundamental)        # nu_a per sideband
            nu[nu < 1e-9] = 1e-9
            inv_nu = 1.0 / nu

            for (
                    name, p_idx, q_idx, sth_grid, mfl_vec, kind, exponent
            ) in source_grids:
                if kind == "terminal":
                    contrib = _fold_terminal_noise_source(
                        adj,
                        p_idx,
                        sth_grid,
                        mfl_vec,
                        freq,
                        ks,
                        fundamental,
                        K,
                        exponent,
                    )
                    dev_psd[name][fi] += contrib
                    out_psd[fi] += contrib
                    continue
                if p_idx is None:
                    Z = np.zeros(nb, dtype=complex)
                else:
                    Z = adj[p_idx].copy()
                if q_idx is not None:
                    Z -= adj[q_idx]
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    # thermal (white): Toeplitz quadratic form Z^H S_th Z.
                    contrib = float(np.real(Z @ (sth_grid @ np.conj(Z))))
                    # flicker (1/f, cyclostationary): sum_a |sum_r Z_r M_{r-a}|^2 / nu_a,
                    # with M_{r-a}=mfl_vec[(r-a)+2K] -> for sideband a, slice [2K-a:2K-a+nb].
                    U = np.array([Z @ mfl_vec[two_k - a: two_k - a + nb]
                                  for a in range(nb)])
                    contrib += float(np.sum((U.real ** 2 + U.imag ** 2) * inv_nu))
                contrib = max(contrib, 0.0)
                dev_psd[name][fi] += contrib
                out_psd[fi] += contrib
    fold_time_s = time.perf_counter() - t_fold0

    if gains is None:
        if pac_result is None:
            if input_drive is None:
                raise ValueError("gains, pac_result, or input_drive is required")
            pac_result = pac_solve(
                sizes, bias, freqs, pss_result=pss_result,
                input_drive=input_drive, nf=nf, corner=corner,
                discrete=discrete,
            )
        gains = pac_result["gains"]
    gains = np.asarray(gains, float)
    irn_psd = out_psd / np.maximum(gains ** 2, 1e-300)
    method = ("pss_discrete_orbit_adjoint" if discrete_used
              else "pss_time_domain_floquet_adjoint" if pnoise_time_domain_used
              else "pss_harmonic_balance_conversion_matrix")
    return {
        "freqs": freqs,
        "f_chop": fundamental,
        "fundamental": fundamental,
        "out_psd": out_psd,
        "out_asd": np.sqrt(out_psd),
        "dev_psd": dev_psd,
        "gains": gains,
        "irn_psd": irn_psd,
        "irn_uV_band": band_rms(freqs, irn_psd, band[0], band[1]) * 1e6,
        "out_uV_band": band_rms(freqs, out_psd, band[0], band[1]) * 1e6,
        "max_sideband": K,
        "n_period_samples": (int(discrete_meta["steps"]) if discrete_used
                             else N),
        "pss": pss_result,
        "pac": pac_result,
        "pnoise_linearization_cache_hit": bool(cache_hit),
        "pnoise_hb_cache_hit": bool(hb_cache_hit),
        "pnoise_adjoint_cache_hits": int(adj_cache_hits),
        "pnoise_cache_enabled": bool(cache_linearization),
        "pnoise_hb_size": 0 if discrete_used else int(nb * n_state),
        "pnoise_state_size": (int(discrete_meta["state_size"]) if discrete_used
                              else int(n_state)),
        "pnoise_device_internal_states": int(n_internal),
        "pnoise_hb_solve_count": int(hb_solve_count),
        "pnoise_noise_source_count": int(len(noise_sources)),
        "pnoise_terminal_noise_source_count": int(sum(
            source[-2] == "terminal" for source in source_grids)),
        "pnoise_rust_hb_used": bool(hb_rust_used),
        "pnoise_rust_fold_used": bool(use_rust_fold),
        "pnoise_time_domain_used": bool(pnoise_time_domain_used),
        "pnoise_conversion": ("discrete" if discrete_used
                              else "time_domain" if pnoise_time_domain_used
                              else "harmonic_balance"),
        "pnoise_discrete_used": bool(discrete_used),
        "pnoise_discrete_steps": (int(discrete_meta["steps"])
                                  if discrete_used else 0),
        "pnoise_hb_solver_requested": hb_solver_requested,
        "pnoise_hb_solver": str(solver_used),
        "pnoise_hb_sparse_available": bool(_sp is not None and _spla is not None),
        "pnoise_hb_sparse_nnz": int(sparse_nnz),
        "pnoise_hb_sparse_density": float(sparse_density),
        "pnoise_hb_sparse_density_estimate": float(sparse_density_estimate),
        "pnoise_hb_sparse_direct_count": int(hb_sparse_direct_count),
        "pnoise_hb_iterative_count": int(hb_iterative_count),
        "pnoise_hb_iterative_fallbacks": int(hb_iterative_fallbacks),
        "pnoise_hb_dense_fallbacks": int(hb_dense_fallbacks),
        "pnoise_hb_preconditioner": hb_preconditioner_kind,
        "pnoise_hb_block_preconditioner_count": int(hb_block_preconditioner_count),
        "pnoise_hb_iterative_infos": tuple(hb_iterative_infos),
        "pnoise_hb_iterative_iterations": tuple(hb_iterative_iterations),
        "pnoise_noise_failure_count": int(noise_failure_count),
        "pnoise_noise_failure_devices": tuple(noise_failure_devices),
        "pnoise_conductance_gated_devices": tuple(sorted(gated_noise)),
        "pnoise_engine_noise_devices_not_gated": engine_noise_requested,
        "pnoise_degraded": bool(pnoise_warnings),
        "pnoise_warnings": tuple(pnoise_warnings),
        "pnoise_linearization_time_s": float(linearization_time_s),
        "pnoise_hb_assembly_time_s": float(hb_assembly_time_s),
        "pnoise_hb_solve_time_s": float(hb_solve_time_s),
        "pnoise_fold_time_s": float(fold_time_s),
        "pnoise_profile_enabled": bool(profile),
        "method": method,
    }
