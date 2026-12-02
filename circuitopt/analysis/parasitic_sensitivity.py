"""Sensitivity of AC metrics to per-node parasitic capacitance, and the error
band a pre-layout result carries for a given parasitic budget.

Post-layout simulation adds (mostly) grounded capacitance to every net. Without
an extracted netlist the exact values are unknown, but the AC result already
holds the linearised MNA system ``(G + sC) x = b_g + s b_c`` (see
:mod:`circuitopt.analysis.pole_zero`), so the first-order effect of a capacitor ``c`` from
node ``k`` to ground follows from one forward and one adjoint solve per
frequency, for every node at once::

    H = w^T x / v_n,     y = (G + sC)^-T w
    dH/dC_k = -s y_k x_k / v_n

From ``r_k = (dH/dC_k) / H`` the metric sensitivities are closed-form:
``Re r_k`` moves ``ln|H|``, ``Im r_k`` moves the phase, and crossings
(unity-gain, -3 dB) move by ``-delta ln|H| / (d ln|H| / d ln f)``, where the
slope comes analytically from ``s H'(s)/H``.

:func:`parasitic_band` turns the sensitivities and a per-node ``[c_min, c_max]``
budget into a first-order interval for each metric, and re-solves the LTI
system with the budget applied (no device re-evaluation, so the bias point is
held) to report the exact shift as a check on linearity. Coupling capacitance
between nets and wire resistance are not modelled here.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .frequency_metrics import phase_margin, unity_gain_freq
from .pole_zero import lti_matrices
from .ac_solver import bw_from_gain

TWO_PI = 2.0 * math.pi
FF = 1e-15
_DB_PER_NEPER = 20.0 / math.log(10.0)


def _node_lookup(ac_result) -> dict:
    """node name -> MNA row for every solved node voltage (branch rows excluded)."""
    raw = ac_result._lti["labels"]
    return {lab: int(i) for i, lab in raw.items() if not str(lab).startswith("I(")}


def _node_indices(ac_result, nodes):
    lookup = _node_lookup(ac_result)
    if nodes is None:
        return sorted(lookup.values())
    missing = [n for n in nodes if n not in lookup]
    if missing:
        raise KeyError(f"nodes not in the AC system: {missing}")
    return [lookup[n] for n in nodes]


def _solve_at(m, f):
    """Forward/adjoint solutions, H, and d ln H / d ln s at one frequency."""
    s = 1j * TWO_PI * f
    A = m["G"] + s * m["C"]
    x = np.linalg.solve(A, m["b_g"] + s * m["b_c"])
    y = np.linalg.solve(A.T, m["w"])
    num = m["w"] @ x
    # dH/ds (times v_n): w^T A^-1 (b_c - C x) = y^T (b_c - C x)
    dnum = y @ (m["b_c"] - m["C"] @ x)
    return s, x, y, num, s * dnum / num


def _relative(m, f, idx):
    """r_k = (dH/dC_k)/H for each node index, plus the log-slope at f."""
    s, x, y, num, slope = _solve_at(m, f)
    return -s * y[idx] * x[idx] / num, slope


def _peak_freq(freqs, response):
    return float(freqs[int(np.argmax(np.abs(response)))])


def cap_sensitivity(ac_result, *, nodes=None) -> dict:
    """First-order sensitivity of the AC metrics to 1 fF of grounded capacitance
    on each node.

    Returns ``{"nodes": [...], "f_unity_Hz", "bw_Hz", "per_node": {node: {...}}}``
    where every per-node entry holds, per added fF:

    * ``Av_dc_dB``  -- change of the low-frequency gain (dB);
    * ``bw_rel``    -- relative change of the -3 dB bandwidth;
    * ``f_unity_rel`` -- relative change of the unity-gain frequency;
    * ``pm_deg``    -- change of the unity-feedback phase margin (degrees,
      :func:`circuitopt.analysis.frequency_metrics.phase_margin` convention).

    Crossing metrics are NaN when the response has no such crossing.
    """
    m = lti_matrices(ac_result)
    idx = _node_indices(ac_result, nodes)
    names = [m["labels"][i] for i in idx]
    freqs = np.asarray(ac_result["freqs"], float)
    response = np.asarray(ac_result["response"], complex)
    f0 = float(freqs[0])
    fpk = _peak_freq(freqs, response)
    fu = unity_gain_freq(freqs, response)
    fb = float(ac_result.get("bw_Hz", bw_from_gain(freqs, np.abs(response))))
    if not (np.isfinite(fb) and fb < freqs[-1]):
        fb = float("nan")

    r0, _ = _relative(m, f0, idx)
    rpk, _ = _relative(m, fpk, idx)
    d_dc = _DB_PER_NEPER * r0.real * FF

    nan = np.full(len(idx), np.nan)
    d_bw = nan.copy()
    if np.isfinite(fb):
        rb, slope_b = _relative(m, fb, idx)
        d_bw = -(rb.real - rpk.real) / slope_b.real * FF
    d_fu = nan.copy()
    d_pm = nan.copy()
    if np.isfinite(fu):
        ru, slope_u = _relative(m, fu, idx)
        dlnfu = -ru.real / slope_u.real
        d_fu = dlnfu * FF
        d_pm = np.degrees(ru.imag + slope_u.imag * dlnfu - rpk.imag) * FF

    per_node = {
        name: {"Av_dc_dB": float(d_dc[j]), "bw_rel": float(d_bw[j]),
               "f_unity_rel": float(d_fu[j]), "pm_deg": float(d_pm[j])}
        for j, name in enumerate(names)
    }
    return {"nodes": names, "f_unity_Hz": fu, "bw_Hz": fb,
            "per_node": per_node, "unit": "per fF"}


def node_terminal_counts(topo) -> dict:
    """Number of device/passive terminals on each solved node (a fan-out proxy
    for wiring capacitance)."""
    counts = {node: 0 for node in topo.solved}

    def hit(node):
        if node in counts:
            counts[node] += 1

    for _name, d, g, s in topo.devices:
        hit(d), hit(g), hit(s)
    for group in ("resistors", "capacitors"):
        for item in getattr(topo, group, []) or []:
            hit(item[1]), hit(item[2])
    return counts


def default_budget(topo, *, c_node=(0.2e-15, 1.0e-15),
                   c_per_terminal=(0.1e-15, 0.5e-15)) -> dict:
    """A crude per-node ``(c_min, c_max)`` wiring budget:
    ``c_node + c_per_terminal * terminals``. Replace with values calibrated
    against an extraction when one exists."""
    counts = node_terminal_counts(topo)
    return {node: (c_node[0] + c_per_terminal[0] * n,
                   c_node[1] + c_per_terminal[1] * n)
            for node, n in counts.items()}


def _metrics(freqs, response):
    gains = np.abs(response)
    return {"Av_dc_dB": float(20 * np.log10(max(gains[0], 1e-300))),
            "bw_Hz": float(bw_from_gain(freqs, gains)),
            "f_unity_Hz": float(unity_gain_freq(freqs, response)),
            "pm_deg": float(phase_margin(freqs, response))}


def resolve_with_caps(ac_result, extra_caps: Mapping[str, float]) -> dict:
    """Re-solve the stored LTI system with grounded caps added (F per node);
    the bias point and device small-signal parameters are held."""
    m = lti_matrices(ac_result)
    lookup = _node_lookup(ac_result)
    C = m["C"].copy()
    for node, c in extra_caps.items():
        C[lookup[node], lookup[node]] += float(c)
    freqs = np.asarray(ac_result["freqs"], float)
    out = np.empty(len(freqs), complex)
    for i, f in enumerate(freqs):
        s = 1j * TWO_PI * f
        x = np.linalg.solve(m["G"] + s * C, m["b_g"] + s * m["b_c"])
        out[i] = m["w"] @ x / m["v_norm"]
    return {"response": out, **_metrics(freqs, out)}


def parasitic_band(ac_result, budget: Mapping[str, tuple[float, float]], *,
                   sens: Mapping[str, Any] | None = None, top: int = 5) -> dict:
    """Pre-layout metrics with a parasitic error band.

    ``budget`` maps node -> ``(c_min, c_max)`` in farads (nodes left out get
    none). Returns, per metric: ``nominal``, the first-order ``[low, high]``
    interval, the exact values re-solved at ``c_min`` / ``c_max`` everywhere,
    and the ``top`` nodes contributing most to the spread.
    """
    lookup = _node_lookup(ac_result)
    nodes = [n for n in budget if n in lookup]
    sens = sens or cap_sensitivity(ac_result, nodes=nodes)
    freqs = np.asarray(ac_result["freqs"], float)
    nominal = _metrics(freqs, np.asarray(ac_result["response"], complex))
    lo_caps = {n: budget[n][0] for n in nodes}
    hi_caps = {n: budget[n][1] for n in nodes}
    exact_lo = resolve_with_caps(ac_result, lo_caps)
    exact_hi = resolve_with_caps(ac_result, hi_caps)

    keys = {"Av_dc_dB": ("Av_dc_dB", False), "bw_Hz": ("bw_rel", True),
            "f_unity_Hz": ("f_unity_rel", True), "pm_deg": ("pm_deg", False)}
    out = {}
    for metric, (skey, relative) in keys.items():
        base = nominal[metric]
        lo = hi = 0.0
        contrib = []
        for n in nodes:
            k = sens["per_node"][n][skey]
            if not np.isfinite(k):
                continue
            a, b = k * budget[n][0] / FF, k * budget[n][1] / FF
            lo += min(a, b)
            hi += max(a, b)
            contrib.append((n, abs(b - a), k))
        contrib.sort(key=lambda t: -t[1])
        if relative:
            band = (base * math.exp(lo), base * math.exp(hi))
        else:
            band = (base + lo, base + hi)
        out[metric] = {
            "nominal": base,
            "first_order": band,
            "exact_at_min": exact_lo[metric],
            "exact_at_max": exact_hi[metric],
            "top_nodes": [{"node": n, "spread": s, "sens_per_fF": k}
                          for n, s, k in contrib[:top]],
        }
    return out


def format_band(band: Mapping[str, Any]) -> str:
    units = {"Av_dc_dB": "dB", "bw_Hz": "Hz", "f_unity_Hz": "Hz", "pm_deg": "deg"}
    lines = []
    for metric, row in band.items():
        lo, hi = row["first_order"]
        lines.append(
            f"{metric:11s} {row['nominal']:.4g} {units[metric]}  "
            f"band [{lo:.4g}, {hi:.4g}]  exact@min/max "
            f"{row['exact_at_min']:.4g}/{row['exact_at_max']:.4g}  top: "
            + ", ".join(f"{t['node']}" for t in row["top_nodes"][:3]))
    return "\n".join(lines)
