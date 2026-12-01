"""Periodic small-signal analyses on the engine's own discretization.

PAC and PNoise linearize a PSS orbit. This module solves them on exactly the
discrete operator the transient integrated: one period is re-run from the PSS
``x0`` on the orbit's own grid with ``linearize`` on, and every step ``k`` of
that record contributes its own row

    (G_k + a0_k C_k) dx_k + a1_k C_{k-1} dx_{k-1} + a2_k C_{k-2} dx_{k-2} = b_k

with the integrator's scaled ``[a0, a1, a2]`` (a backward-Euler self-start, a
variable-step BDF2 row, ...). There is no resampling onto a uniform grid and no
cell averaging: a device's ``ddt`` spike at a clock edge sits on the step that
resolved it, and a noise source enters at each step with its own PSD at that
step's operating point. The periodic boundary is the shooting one: the node
perturbation at the period end equals ``exp(j w T)`` times the one at the start,
and a device's internal unknowns at the start are settled from its terminals
(the same start the PSS shooting map uses, see ``_shooting_monodromy``).

Structure kept from the uniform-grid kernels:

* Only charge carries one step into the next, so the recurrences run on the
  ``r`` rows where some ``C_k`` (or an input's charge coupling) is nonzero --
  a compact model's resistive internal nodes and algebraic unknowns drop out.
* Every step's matrix is factored once, frequency-independently; per frequency
  only the scalar phases ``exp(j w t_k)`` and the ``n x n`` boundary change, so
  all frequencies propagate together as one multi-column recurrence.
* The PNoise adjoint is the exact transpose of the same operator; its
  boundary-dependent part is frequency-independent too and is built once.

Every device family goes through this unchanged: the record is the engine's.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse as _sp

from .run_contract import SimulationInvalid
from . import diagnostics

_SOLVE_CHUNK = 256


def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        return (value.shape, value.tobytes())
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def orbit_record(all_sizes, all_nf, tbias, pss_result, *, input_keys=(),
                 noise=False, cache=True):
    """The engine's small-signal record of one PSS period on its own grid.

    Returns ``{"lin": transient linearization, "nodes": {node: values at
    lin["t"]}, "inputs": {key: values at lin["t"]}, "input_keys": [...]}`` or
    ``None`` when a requested input key is not one of the orbit's waveforms.
    The record is cached on ``pss_result`` and widened (one re-run) when a later
    call needs more inputs or the noise PSDs.
    """
    from .transient_solver import transient

    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    t0 = float(t_orbit[0])
    orbit_inputs = pss_result.get("inputs", {}) or {}
    input_keys = tuple(input_keys)
    if any(key not in orbit_inputs for key in input_keys):
        return None
    store = pss_result.setdefault("_discrete_record_cache", {}) if cache else {}
    base = ("discrete_record_v1", _freeze(all_sizes), _freeze(all_nf),
            _freeze(tbias), float(period))
    have = store.get(base)
    if have is not None and set(input_keys) <= set(have["input_keys"]) and (
            have["noise"] or not noise):
        return have
    if have is not None:
        input_keys = tuple(sorted(set(input_keys) | set(have["input_keys"])))
        noise = noise or have["noise"]
    topo = pss_result["topology"]
    grid = t_orbit[t_orbit <= t0 + period]
    if grid[-1] < t0 + period:
        grid = np.append(grid, t0 + period)
    inputs = {key: np.interp(grid, t_orbit, np.asarray(val, float))
              for key, val in orbit_inputs.items()}
    request = {"noise_frequency": 1.0 if noise else None}
    if input_keys:
        request["inputs"] = list(input_keys)
    tr = transient(
        all_sizes, tbias, grid, topo=topo, nf=all_nf,
        corner=pss_result.get("corner"),
        model_types=pss_result.get("model_types"),
        device_kwargs=pss_result.get("device_kwargs"),
        V0=np.asarray(pss_result["x0"], float), inputs=inputs,
        node_inputs=pss_result.get("node_inputs"),
        current_inputs=pss_result.get("current_inputs"),
        max_step=pss_result.get("transient_max_step"),
        integration_method=pss_result.get("integration_method", "gear2"),
        linearize=request,
    )
    if int(tr.get("nfail", 0)):
        raise SimulationInvalid(
            "not_converged", "periodic orbit re-run for the small-signal "
            "record did not converge", analysis="pac")
    lin = tr["linearization"]
    tau = np.asarray(lin["t"], float)
    t_tr = np.asarray(tr["t"], float)
    nodes = {node: np.interp(tau, t_tr, np.asarray(tr["nodes"][node], float))
             for node in topo.solved}
    rec = {
        "lin": lin, "nodes": nodes,
        "inputs": {key: np.interp(tau, grid, val) for key, val in inputs.items()},
        "input_keys": tuple(input_keys), "noise": bool(noise),
        "t0": t0, "period": period,
    }
    if cache:
        store[base] = rec
    return rec


def _quadrature_weights(tau, period):
    """Periodic trapezoid weights of samples ``1..M-1`` (sample 0 is sample
    ``M-1`` one period earlier); they sum to ``period``."""
    h = np.diff(tau)
    w = np.empty(len(h))
    w[:-1] = 0.5 * (h[:-1] + h[1:])
    w[-1] = 0.5 * (h[-1] + h[0])
    return w * (period / w.sum())


def _private_groups(G, C, n_nodes, n_internal):
    """Device-private unknowns and the rest.

    The internal unknowns (between the nodes and the branch currents) split
    into groups that couple only among themselves and to the outer unknowns:
    the connected components of their structural pattern -- one per device
    for a Verilog-A OTFT, found here without knowing the family. Returns
    ``(outer, groups)``; ``groups`` maps a group size to a ``(count, size)``
    index array.
    """
    S = int(G.rows)
    internal = np.arange(n_nodes, n_nodes + n_internal)
    if not len(internal):
        return np.arange(S), {}
    parent = {int(i): int(i) for i in internal}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lo, hi = n_nodes, n_nodes + n_internal
    for stack in (G, C):
        idx = np.asarray(stack.index)
        rows, cols = idx // stack.cols, idx % stack.cols
        inside = (rows >= lo) & (rows < hi) & (cols >= lo) & (cols < hi)
        for a, b in zip(rows[inside], cols[inside]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    comps = {}
    for i in internal:
        comps.setdefault(find(int(i)), []).append(int(i))
    groups = {}
    for members in comps.values():
        groups.setdefault(len(members), []).append(sorted(members))
    outer = np.setdiff1d(np.arange(S), internal)
    return outer, {size: np.asarray(m, dtype=int) for size, m in groups.items()}


class _StepMatrices:
    """``J_k = G_k + a0_k C_k`` for a batch of steps, kept on the record's
    packed pattern: blocks are gathered from it and products with ``J`` run on
    its nonzeros, so no dense ``S x S`` matrix is built per step."""

    def __init__(self, G, C):
        S = int(G.rows)
        self.S = S
        gidx, cidx = np.asarray(G.index), np.asarray(C.index)
        U = np.union1d(gidx, cidx)
        self.gpos = np.searchsorted(U, gidx)
        self.cpos = np.searchsorted(U, cidx)
        self.lut = np.full(S * S, len(U), dtype=np.int64)    # -> padded zero
        self.lut[U] = np.arange(len(U))
        self.clut = np.full(S * S, len(cidx), dtype=np.int64)
        self.clut[cidx] = np.arange(len(cidx))
        self.rows, self.cols = U // S, U % S
        self.nnz = len(U)
        self.scatter = _sp.csr_matrix(
            (np.ones(len(U)), (self.rows, np.arange(len(U)))), shape=(S, len(U)))
        self.G, self.C = G, C

    def load(self, ks, a0):
        Jv = np.zeros((len(ks), self.nnz + 1))
        Jv[:, self.gpos] = self.G.values[ks]
        Jv[:, self.cpos] += a0[:, None] * self.C.values[ks]
        self.Jv = Jv
        self.Cv = np.concatenate(
            [self.C.values[ks], np.zeros((len(ks), 1))], axis=1)

    def block(self, rows, cols):
        rows, cols = np.asarray(rows), np.asarray(cols)
        return self.Jv[:, self.lut[rows[..., :, None] * self.S + cols[..., None, :]]]

    def c_block(self, rows, cols):
        rows, cols = np.asarray(rows), np.asarray(cols)
        return self.Cv[:, self.clut[rows[..., :, None] * self.S + cols[..., None, :]]]

    def dense(self, sel=slice(None)):
        full = np.arange(self.S)
        return self.block(full, full)[sel]

    def matvec(self, x):
        """``J_k x_k`` for ``x`` of shape ``(b, S)``."""
        prod = self.Jv[:, :-1] * x[:, self.cols]
        return np.asarray((self.scatter @ prod.T).T)

    def absmax(self):
        return np.abs(self.Jv).max(axis=1)


def _solve_steps(J, B, outer, groups, tol=1e-12):
    """``J_k^-1 B_k`` for the batch of steps loaded in ``J``
    (:class:`_StepMatrices`), condensing the private groups.

    Each group is eliminated by its own (batched) block solve, leaving a Schur
    system on the outer unknowns. A step whose backward error exceeds ``tol``
    (block-only pivoting can lose accuracy) is redone with a full LU, so the
    result is always that of a backward-stable solve.
    """
    if not groups:
        return _solve_each(J.dense(), B)
    nb, S, m = B.shape
    no = len(outer)
    X = np.empty_like(B)
    try:
        with np.errstate(all="ignore"):
            Joo = J.block(outer, outer)
            Bo = B[:, outer, :].copy()
            parts = []
            for _size, members in groups.items():
                ng, g = members.shape
                outs = np.broadcast_to(outer, (ng, no))
                Jii = J.block(members, members)                  # (b, ng, g, g)
                Jio = J.block(members, outs)                     # (b, ng, g, no)
                Joi = J.block(outs, members)                     # (b, ng, no, g)
                rhs = np.concatenate([Jio, B[:, members, :]], axis=-1)
                Y = np.linalg.solve(Jii, rhs)
                # sum over the groups' unknowns as one matmul per step
                Jflat = np.swapaxes(Joi, 1, 2).reshape(nb, no, ng * g)
                Yflat = Y.reshape(nb, ng * g, no + m)
                upd = Jflat @ Yflat
                Joo = Joo - upd[..., :no]
                Bo = Bo - upd[..., no:]
                parts.append((members, Y))
            xo = np.linalg.solve(Joo, Bo)
            X[:, outer, :] = xo
            for members, Y in parts:
                X[:, members, :] = Y[..., no:] - Y[..., :no] @ xo[:, None, :, :]
            # Backward error along a random combination of the columns (one
            # sparse matrix-vector product per step instead of a full J @ X).
            z = np.random.default_rng(0).standard_normal(m)
            xz, bz = X @ z, B @ z
            res = np.abs(J.matvec(xz) - bz).max(axis=1)
            scale = J.absmax() * np.abs(xz).max(axis=1) + np.abs(bz).max(axis=1)
            bad = ~(res <= tol * scale)
    except np.linalg.LinAlgError:
        bad = np.ones(nb, dtype=bool)
    if np.any(bad):
        X[bad] = _solve_each(J.dense(bad), B[bad])
    return X


def _solve_each(J, B):
    try:
        return np.linalg.solve(J, B)
    except np.linalg.LinAlgError:
        return np.stack([np.linalg.lstsq(Jk, bk, rcond=None)[0]
                         for Jk, bk in zip(J, B)])


class DiscreteOrbitOperator:
    """The discrete periodic small-signal operator of one orbit record.

    ``weights`` is the output sense vector over the record's state; ``drive``
    an optional ``{input key: amplitude}`` whose couplings are folded into the
    per-step forcing (PAC). Build cost: one LU per step (batched); everything
    per frequency then runs on the ``r`` charge-carrying rows.
    """

    def __init__(self, record, n_nodes, n_aug, weights, drive=None):
        lin = record["lin"]
        G, C = lin["G"], lin["C"]
        coef = np.asarray(lin["coefficients"], float)
        tau = np.asarray(lin["t"], float) - float(record["t0"])
        M, S = len(tau), int(G.rows)
        if M < 3:
            raise ValueError("orbit record needs at least two steps")
        n = int(n_nodes)
        self.n, self.S, self.M = n, S, M
        self.period = float(record["period"])
        self.tau = tau
        self.coef = coef
        self.n_internal = S - int(n_aug)
        w = np.zeros(S)
        w[:len(weights)] = np.asarray(weights, float)
        self.w = w
        self.wq = _quadrature_weights(tau, self.period)      # samples 1..M-1

        # Charge-carrying rows: the only ones that couple a step to the next.
        # (values, not the structural pattern: a declared entry can stay 0).
        live = np.abs(np.asarray(C.values)).max(axis=0) > 0.0
        c_rows = np.unique(np.asarray(C.index)[live] // C.cols)
        gin = cin = None
        if drive:
            names = list(lin["inputs"]["names"])
            amps = np.zeros(len(names), dtype=complex)
            for key, amp in drive.items():
                amps[names.index(key)] += complex(amp)
            Gin = lin["inputs"]["G"].toarray()
            Cin = lin["inputs"]["C"].toarray()
            gin = Gin @ amps                                   # (M, S)
            cin = Cin @ amps
            c_rows = np.union1d(c_rows, np.nonzero(np.abs(cin).max(axis=0))[0])
        if len(c_rows) == 0:
            c_rows = np.arange(min(1, S))
        R = c_rows.astype(int)
        self.R = R
        r = len(R)
        RN = np.union1d(R, np.arange(n)).astype(int)
        posR = np.searchsorted(RN, R)
        posN = np.searchsorted(RN, np.arange(n))
        width = len(RN) + (2 if drive else 0)
        outer, groups = _private_groups(G, C, n, S - int(n_aug))

        H = np.zeros((M, r, r))
        o = np.zeros((M, r))
        Gn = np.zeros((M, r, n))
        wn = np.zeros((M, n))
        cplx = drive is not None
        fq = np.zeros((M, r), dtype=complex) if cplx else None
        fy = np.zeros(M, dtype=complex) if cplx else None
        self.XnR_last = None
        self.Jnn_last = None
        fx_last = None
        steps = _StepMatrices(G, C)
        all_cols = np.arange(S)
        for start in range(1, M, _SOLVE_CHUNK):
            stop = min(M, start + _SOLVE_CHUNK)
            ks = np.arange(start, stop)
            steps.load(ks, coef[ks, 0])
            rhs = np.zeros((len(ks), S, width))
            rhs[:, RN, np.arange(len(RN))] = 1.0
            if cplx:
                b = gin[ks] + coef[ks, 0][:, None] * cin[ks]
                rhs[:, :, -2] = b.real
                rhs[:, :, -1] = b.imag
            sol = _solve_steps(steps, rhs, outer, groups)
            CR = steps.c_block(R, all_cols)
            X = sol[:, :, posR]
            Jn = sol[:, :, posN]
            H[ks] = CR @ X
            o[ks] = np.einsum("s,ksr->kr", w, X)
            Gn[ks] = CR @ Jn
            wn[ks] = np.einsum("s,ksn->kn", w, Jn)
            if cplx:
                v = sol[:, :, -2] + 1j * sol[:, :, -1]
                fq[ks] = -np.einsum("krs,ks->kr", CR, v) + cin[ks][:, R]
                fy[ks] = -(v @ w)
            if stop == M:
                self.XnR_last = X[-1][:n, :]
                self.Jnn_last = Jn[-1][:n, :]
                if cplx:
                    fx_last = -v[-1][:n]
        self.H, self.o, self.Gn, self.wn = H, o, Gn, wn
        self.fq, self.fy, self.fx_last = fq, fy, fx_last

        # Start of the period: nodes free, internal unknowns settled from them.
        G0, C0 = G[0], C[0]
        internal = np.arange(n, n + self.n_internal)
        P = np.zeros((S, n))
        P[:n] = np.eye(n)
        q0 = None
        if len(internal):
            Gii = G0[np.ix_(internal, internal)]
            P[internal] = -np.linalg.solve(Gii, G0[np.ix_(internal, np.arange(n))])
        self.C0P = C0[R, :] @ P                                # (r, n)
        if cplx:
            r0 = np.zeros(S, dtype=complex)
            if len(internal):
                r0[internal] = -np.linalg.solve(Gii, gin[0][internal])
            q0 = C0[R, :] @ r0 + cin[0][R]
        self.q0 = q0

        # Monodromy of the node perturbation and its output samples.
        a1, a2 = coef[:, 1], coef[:, 2]
        Qm1 = self.C0P
        Qm2 = np.zeros_like(Qm1)
        yh = np.zeros((M, n))
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(1, M):
                tmp = a1[k] * Qm1 + (a2[k] * Qm2 if a2[k] != 0.0 else 0.0)
                yh[k] = -o[k] @ tmp
                if k == M - 1:
                    self.Phi = -self.XnR_last @ tmp
                Qm2, Qm1 = Qm1, -H[k] @ tmp
        self.yh = yh
        if not (np.all(np.isfinite(self.Phi)) and np.all(np.isfinite(yh))):
            raise FloatingPointError("discrete orbit monodromy overflow")

        # Adjoint part driven by the boundary multiplier (frequency-independent).
        lamL = np.zeros((M, n, n))
        rho1 = -self.XnR_last.T                                # rho_{k+1}
        rho2 = np.zeros_like(rho1)                             # rho_{k+2}
        lamL[M - 1] = -self.Jnn_last.T
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(M - 2, 0, -1):
                pi = -(a1[k + 1] * rho1
                       + (a2[k + 2] * rho2 if k + 2 < M else 0.0))
                lamL[k] = Gn[k].T @ pi
                rho1, rho2 = H[k].T @ pi, rho1
            pi0 = -(a1[1] * rho1 + a2[2] * rho2)
        self.lamL = lamL
        self.B0 = self.C0P.T @ pi0
        if not (np.all(np.isfinite(lamL)) and np.all(np.isfinite(self.B0))):
            raise FloatingPointError("discrete orbit adjoint overflow")

    # ------------------------------------------------------------------ PAC
    def pac(self, freqs):
        """Sideband-0 response of the output to the drive ``exp(j w t)``."""
        if self.fq is None:
            raise ValueError("operator was built without a drive")
        freqs = np.asarray(freqs, float)
        om = 2.0 * np.pi * freqs
        M, n = self.M, self.n
        a1, a2 = self.coef[:, 1], self.coef[:, 2]
        u = np.exp(1j * np.outer(self.tau, om))                # (M, nf)
        Qm1 = self.q0[:, None] * u[0][None, :]
        Qm2 = np.zeros_like(Qm1)
        yf = np.zeros((M, len(freqs)), dtype=complex)
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(1, M):
                tmp = a1[k] * Qm1 + (a2[k] * Qm2 if a2[k] != 0.0 else 0.0)
                yf[k] = self.fy[k] * u[k] - self.o[k] @ tmp
                if k == M - 1:
                    g = self.fx_last[:, None] * u[k][None, :] - self.XnR_last @ tmp
                Qm2, Qm1 = Qm1, self.fq[k][:, None] * u[k][None, :] - self.H[k] @ tmp
        gamma = np.exp(1j * om * self.period)
        I = np.eye(n)
        xi = np.stack([np.linalg.solve(gamma[i] * I - self.Phi, g[:, i])
                       for i in range(len(freqs))], axis=1)   # (n, nf)
        y = yf + self.yh @ xi
        weights = (self.wq / self.period)[:, None] * np.conj(u[1:])
        return np.sum(weights * y[1:], axis=0)

    # -------------------------------------------------------------- adjoint
    def adjoint(self, freqs, max_sideband, fundamental):
        """Per-sideband node adjoints ``Z_r`` for ``r = -K..K``.

        ``Z_r[p]`` is the sideband-0 output response to a unit current
        ``exp(j (w + r w0) t)`` injected into node ``p`` -- the transfer the
        cyclostationary fold contracts with each source's harmonics. Returns
        ``(nfreq, 2K+1, n)``.
        """
        freqs = np.asarray(freqs, float)
        om = 2.0 * np.pi * freqs
        M, n = self.M, self.n
        a1, a2 = self.coef[:, 1], self.coef[:, 2]
        K = int(max_sideband)
        tau = self.tau
        phi = (self.wq / self.period)[:, None] * np.exp(
            -1j * np.outer(tau[1:], om))                       # (M-1, nf)
        phi = np.vstack([np.zeros((1, len(freqs))), phi])
        lam = np.zeros((M, n, len(freqs)), dtype=complex)
        rho1 = self.o[M - 1][:, None] * phi[M - 1][None, :]
        rho2 = np.zeros_like(rho1)
        lam[M - 1] = self.wn[M - 1][:, None] * phi[M - 1][None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(M - 2, 0, -1):
                pi = -(a1[k + 1] * rho1
                       + (a2[k + 2] * rho2 if k + 2 < M else 0.0))
                lam[k] = self.wn[k][:, None] * phi[k][None, :] + self.Gn[k].T @ pi
                rho1, rho2 = (self.o[k][:, None] * phi[k][None, :]
                              + self.H[k].T @ pi), rho1
            pi0 = -(a1[1] * rho1 + a2[2] * rho2)
        gamma = np.exp(1j * om * self.period)
        I = np.eye(n)
        rhs = -self.C0P.T @ pi0                                # (n, nf)
        mu = np.stack([np.linalg.solve(gamma[i] * I + self.B0, rhs[:, i])
                       for i in range(len(freqs))], axis=1)
        lam = lam + self.lamL @ mu
        if not np.all(np.isfinite(lam)):
            raise FloatingPointError("discrete orbit adjoint overflow")
        w0 = 2.0 * np.pi * float(fundamental)
        rs = np.arange(-K, K + 1)
        # Z_r = sum_k lam_k exp(j (w + r w0) tau_k), samples 1..M-1.
        base = lam[1:] * np.exp(1j * np.outer(tau[1:], om))[:, None, :]
        E = np.exp(1j * w0 * np.outer(tau[1:], rs))           # (M-1, nb)
        Z = (E.T @ base.reshape(M - 1, -1)).reshape(len(rs), n, len(freqs))
        return np.transpose(Z, (2, 0, 1))

    # -------------------------------------------------------- source harmonics
    def harmonics(self, values, count, fundamental):
        """Fourier coefficients ``(1/T) int v(t) exp(-j d w0 t) dt`` of per-step
        samples ``values`` (samples ``1..M-1`` on axis 0) for ``|d| < count/2``,
        laid out like an FFT of length ``count`` (index ``d % count``)."""
        values = np.asarray(values)
        w0 = 2.0 * np.pi * float(fundamental)
        half = (count - 1) // 2
        ds = np.arange(-half, half + 1)
        E = np.exp(-1j * w0 * np.outer(ds, self.tau[1:])) * (
            self.wq / self.period)[None, :]                    # (nd, M-1)
        flat = values.reshape(values.shape[0], -1)
        coeffs = (E @ flat).reshape((len(ds),) + values.shape[1:])
        out = np.zeros((count,) + values.shape[1:], dtype=complex)
        out[ds % count] = coeffs
        return out


def build_operator(record, topo, *, drive=None, cache=True, cache_store=None):
    """A cached :class:`DiscreteOrbitOperator` for ``record`` (``None`` on an
    overflowing orbit, after a diagnostics note)."""
    out_w = topo.output_weights()
    weights = np.zeros(topo.n)
    for node, wt in out_w.items():
        weights[topo.idx[node]] = wt
    base = ("discrete_operator_v1", id(record["lin"]), tuple(weights))
    key = base + (_freeze(dict(drive or {})),)
    store = cache_store if (cache and cache_store is not None) else {}
    if key in store:
        return store[key]
    if not drive:
        # The adjoint does not depend on a drive: any operator of this record
        # serves (a drive only adds charge rows, which carry no charge here).
        for other_key, other in store.items():
            if other_key[:3] == base:
                return other
    try:
        op = DiscreteOrbitOperator(record, topo.n, topo.n_aug, weights, drive=drive)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
        diagnostics.note("periodic.discrete_operator_fail", exc)
        return None
    if cache and cache_store is not None:
        store[key] = op
    return op
