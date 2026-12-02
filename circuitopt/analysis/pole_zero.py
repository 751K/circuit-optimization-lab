"""Pole/zero analysis of the linearized small-signal system behind an AC result.

``ac_solve`` keeps the assembled MNA system ``(G + sC) x = b_g + s b_c`` (the
Rust ``LtiProblem``) on its result, so the poles and zeros of the reported
transfer function ``H(s) = w^T x / v_norm`` come straight from the same
linearization the AC sweep used -- no re-evaluation of the devices:

* poles: finite generalized eigenvalues of the pencil ``(G, -C)``;
* zeros: finite generalized eigenvalues of the Rosenbrock system pencil
  ``[[G, -b_g], [w^T, 0]] + s [[C, -b_c], [0, 0]]``;
* attribution: for every pole the share of each node's grounded capacitance,
  ``-(dp/p) / (dC_kk/C_kk) = C_kk u_k v_k / (u^T C v)`` with ``u``/``v`` the
  left/right eigenvectors. A pole set by one node's RC has share +1 at that
  node; shares tell which node's capacitance (and so which devices) sets each
  pole. Coupling capacitors can push individual shares beyond +-1.
* phase budget: :func:`phase_budget` splits the phase lag at a frequency
  (normally the unity-gain frequency) into per-root contributions, pairing
  each pole with a nearby zero, which shows what actually eats phase margin.

Ideal-source branch rows carry no capacitance and drop out of the pencil as
infinite eigenvalues. Eigenvalues beyond ``f_max`` (default 1 THz) are dropped
as numerical infinities.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import scipy.linalg

TWO_PI = 2.0 * math.pi


def _lti(ac_result) -> Mapping[str, Any]:
    lti = getattr(ac_result, "_lti", None)
    if lti is None:
        raise ValueError(
            "pole/zero analysis needs an in-process AC result from ac_solve / "
            "run_analysis_suite (the assembled LTI system is not serialized)")
    return lti


def lti_matrices(ac_result) -> dict:
    """``G, C, b_g, b_c, w, v_norm, labels`` of the AC result's MNA system,
    plus ``problem``: the assembled engine system, which is what solves it."""
    lti = _lti(ac_result)
    G, C, b_g, b_c = (np.asarray(x, float) for x in lti["problem"].matrices())
    w = np.zeros(len(G))
    for index, weight in lti["output"].items():
        w[int(index)] = weight
    labels = [lti["labels"].get(i, f"x{i}") for i in range(len(G))]
    return {"G": G, "C": C, "b_g": b_g, "b_c": b_c, "w": w,
            "v_norm": lti["vin_norm"], "labels": labels,
            "problem": lti["problem"]}


def lti_response(m, freqs, *, problem=None):
    """The engine's solution vectors of ``(G + jwC) x = b`` at ``freqs``
    (rows), on the same solver the AC analysis used."""
    from ._rust_lti import complex_array

    problem = m["problem"] if problem is None else problem
    return complex_array(problem.solve(
        np.ascontiguousarray(np.atleast_1d(freqs), dtype=float)))


def lti_adjoint(m, freqs, sense=None):
    """The engine's solutions of the transposed system ``(G + jwC)^T y = w``
    at ``freqs`` (rows); ``sense`` defaults to the output weights."""
    from ._rust_lti import complex_array

    sense = m["w"] if sense is None else sense
    return complex_array(m["problem"].solve_transpose(
        np.ascontiguousarray(np.atleast_1d(freqs), dtype=float),
        np.ascontiguousarray(sense, dtype=float)))


def _finite_eigs(A, B, f_max, *, left=False):
    """Finite eigenvalues ``s`` of ``A + sB`` (i.e. ``eig(A, -B)``) below ``f_max``."""
    out = scipy.linalg.eig(A, -B, left=left, right=True, homogeneous_eigvals=True)
    (alpha, beta), rest = out[0], out[1:]
    keep = np.abs(alpha) < TWO_PI * f_max * np.abs(beta)
    s = np.full(alpha.shape, np.nan, complex)
    s[keep] = alpha[keep] / beta[keep]
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(np.abs(s[idx]))]
    return s[idx], [r[:, idx] for r in rest]


def _attribution(lam, u, v, C, labels, top):
    """Relative pole sensitivity to each node's grounded capacitance."""
    denom = u @ C @ v
    if denom == 0:
        return []
    share = np.diag(C) * u * v / denom
    mag = np.abs(share)
    order = np.argsort(mag)[::-1]
    return [(labels[k], float(share[k].real)) for k in order[:top] if mag[k] > 0.02]


def pole_zero(ac_result, *, f_max: float = 1e12, top: int = 3,
              cancel_tol: float = 0.02) -> dict:
    """Poles, zeros, gain constant and per-pole node attribution of an AC result.

    Returns a dict with ``poles`` / ``zeros`` (lists of dicts holding ``s``
    in rad/s, ``f_hz`` = |s|/2pi, ``q`` for complex pairs, ``rhp`` and, for
    poles, ``nodes``: the top node capacitance shares), ``k`` (so that
    ``H(s) = k prod(s - z) / prod(s - p)``) and ``doublets``: pole/zero pairs
    within ``cancel_tol`` relative distance, which cancel in the response.
    """
    m = lti_matrices(ac_result)
    G, C, b_g, b_c, w, labels = m["G"], m["C"], m["b_g"], m["b_c"], m["w"], m["labels"]
    n = len(G)

    poles, (vl, vr) = _finite_eigs(G, C, f_max, left=True)
    # scipy's left vectors satisfy vl^H (A + sB) = 0, so u = conj(vl).
    u = np.conj(vl)

    A = np.zeros((n + 1, n + 1))
    B = np.zeros((n + 1, n + 1))
    A[:n, :n], A[:n, n], A[n, :n] = G, -b_g, w
    B[:n, :n], B[:n, n] = C, -b_c
    zeros, _ = _finite_eigs(A, B, f_max)

    # Gain constant from the exact response at a frequency between the roots.
    f0 = _probe_frequency(poles, zeros)
    s0 = 1j * TWO_PI * f0
    h0 = w @ lti_response(m, f0)[0] / m["v_norm"]
    # In the log domain: dozens of GHz-scale roots overflow a plain product.
    k = h0 * np.exp(np.sum(np.log(s0 - poles)) - np.sum(np.log(s0 - zeros)))

    def root(s):
        f = abs(s) / TWO_PI
        q = abs(s) / (-2 * s.real) if abs(s.imag) > 1e-9 * abs(s) and s.real else None
        return {"s": complex(s), "f_hz": f, "q": q, "rhp": bool(s.real > 0)}

    pole_rows = []
    for i, p in enumerate(poles):
        row = root(p)
        row["nodes"] = _attribution(p, u[:, i], vr[:, i], C, labels, top)
        pole_rows.append(row)
    doublets = [
        (float(abs(p) / TWO_PI), float(abs(z) / TWO_PI))
        for p in poles for z in zeros
        if abs(p - z) <= cancel_tol * abs(p)
    ]
    return {"poles": pole_rows, "zeros": [root(z) for z in zeros],
            "k": complex(k), "doublets": doublets}


def _probe_frequency(poles, zeros) -> float:
    """A frequency (Hz) away from every root, for evaluating the gain constant."""
    roots = np.abs(np.concatenate([poles, zeros])) / TWO_PI
    for f in np.geomspace(1e-3, 1e12, 61):
        if roots.size == 0 or np.min(np.abs(np.log10(roots + 1e-300) - math.log10(f))) > 0.1:
            return float(f)
    return 1.0


def response_from_roots(result: Mapping[str, Any], freqs) -> np.ndarray:
    """``H(j 2 pi f)`` rebuilt from a :func:`pole_zero` result (a consistency check)."""
    s = 1j * TWO_PI * np.asarray(freqs, float)
    p = np.array([r["s"] for r in result["poles"]])
    z = np.array([r["s"] for r in result["zeros"]])
    log_num = np.sum(np.log(s[:, None] - z[None, :]), axis=1) if z.size else 0.0
    log_den = np.sum(np.log(s[:, None] - p[None, :]), axis=1) if p.size else 0.0
    return result["k"] * np.exp(log_num - log_den)


def phase_budget(result: Mapping[str, Any], f_hz: float, *,
                 pair_tol: float = 0.35) -> list[dict]:
    """Per-root phase lag (degrees) at ``f_hz``, relative to the response at DC.

    Each pole is paired with the closest unused zero (in the complex plane)
    lying within ``pair_tol * |p|`` of it -- a doublet, whose net lag is
    reported once. Positive = phase lag.
    Entries are sorted by lag, largest first; their sum is the total phase
    drop from DC to ``f_hz``.
    """
    s = 1j * TWO_PI * f_hz

    def lag(root):            # phase lag a pole adds (a zero subtracts it)
        r = root["s"]
        d = math.degrees(np.angle(s - r) - np.angle(-r))
        return (d + 180.0) % 360.0 - 180.0   # -r may sit on the branch cut

    zeros = list(result["zeros"])
    rows = []
    for pole in result["poles"]:
        partner = None
        if zeros:
            dist = [abs(z["s"] - pole["s"]) / abs(pole["s"]) for z in zeros]
            j = int(np.argmin(dist))
            if dist[j] <= pair_tol:
                partner = zeros.pop(j)
        net = lag(pole) - (lag(partner) if partner else 0.0)
        rows.append({"pole_hz": pole["f_hz"], "zero_hz": partner and partner["f_hz"],
                     "lag_deg": net, "nodes": pole.get("nodes", [])})
    for zero in zeros:
        rows.append({"pole_hz": None, "zero_hz": zero["f_hz"],
                     "lag_deg": -lag(zero), "nodes": [],
                     "rhp": zero["rhp"]})
    rows.sort(key=lambda r: -r["lag_deg"])
    return rows


def format_pole_zero(result: Mapping[str, Any], *, f_min: float = 0.0,
                     f_max: float = math.inf) -> str:
    """Human-readable table of the roots between ``f_min`` and ``f_max`` (Hz)."""
    def eng(f):
        for unit, scale in (("THz", 1e12), ("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3)):
            if f >= scale:
                return f"{f / scale:8.3f} {unit}"
        return f"{f:8.3g} Hz "

    lines = []
    for kind in ("poles", "zeros"):
        for r in result[kind]:
            if not f_min <= r["f_hz"] <= f_max:
                continue
            tag = "RHP" if r["rhp"] else "LHP"
            q = f" Q={r['q']:.2f}" if r["q"] else ""
            nodes = ""
            if r.get("nodes"):
                nodes = "  " + ", ".join(f"{name} {share:+.2f}" for name, share in r["nodes"])
            lines.append(f"{kind[:-1]:4s} {eng(r['f_hz'])} {tag}{q}{nodes}")
    return "\n".join(lines)
