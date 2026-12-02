"""
DC helpers for circuits the device engine does not carry.

Every engine device family (BSIM4, the Verilog-A OTFT) finds its operating
point in ``circuitopt_core`` (``solve_dc_homotopy``: Newton, gmin stepping,
source stepping, as Spectre does). What is left here serves the topology
residual search: the residual acceptance test and the bounded least-squares
last resort. ``is_afe_topology`` is a structural check other modules use.
"""
import numpy as np
from ..run_contract import NUMERICAL_FAILURES
from ..circuit.topology import AFE_TOPO
from .. import diagnostics


DC_FALLBACK_TOL = 1e-10


def is_afe_topology(topo):
    """Structural AFE check.

    JSON-loaded AFE topologies are not the same Python object as `AFE_TOPO`, but
    they are still the AFE. Keep this strict: callers assume the canonical AFE
    node/device names.
    """
    return (
        tuple(getattr(topo, "solved", ())) == tuple(AFE_TOPO.solved) and
        tuple(getattr(topo, "devices", ())) == tuple(AFE_TOPO.devices) and
        dict(getattr(topo, "rails", {})) == dict(AFE_TOPO.rails)
    )


def dc_residual_ok(residuals, x, tol=1e-9):
    try:
        return np.linalg.norm(residuals(x), ord=np.inf) < tol
    except NUMERICAL_FAILURES as exc:
        diagnostics.note("dc.residual_eval_fail", exc)
        return False


def bounded_least_squares_dc(residuals, guesses, topo, bias, tol=DC_FALLBACK_TOL):
    """Last-resort bounded DC solve.

    fsolve is fast near a good root but can run to absurd voltages on bad AFE
    slider combinations. This fallback keeps nodes inside the rail box and only
    accepts a solution when KCL is still tight.
    """
    from scipy.optimize import least_squares
    rails = [v for v in topo.rail_values(bias).values() if isinstance(v, (int, float))]
    if not rails:
        return None
    lo = min(rails) - 0.5
    hi = max(rails) + 0.5
    # Ideal voltage-source branch currents are NOT node voltages: keep node rows in the
    # rail box but leave branch rows unbounded, else least_squares would clamp the source
    # current to the voltage box. (m=0 -> scalar bounds, unchanged.)
    m = getattr(topo, "n_branches", 0)
    if m:
        lo = np.concatenate([np.full(topo.n, lo), np.full(m, -np.inf)])
        hi = np.concatenate([np.full(topo.n, hi), np.full(m, np.inf)])
    best_x = None
    best_norm = np.inf
    for x0 in guesses[:6]:
        try:
            x0 = np.clip(np.asarray(x0, float), lo, hi)
            sol = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac",
                                xtol=1e-13, ftol=1e-13, gtol=1e-13,
                                max_nfev=1200)
            norm = np.linalg.norm(residuals(sol.x), ord=np.inf)
            if norm < best_norm:
                best_norm = norm
                best_x = sol.x
        except NUMERICAL_FAILURES as exc:
            diagnostics.note("dc.bounded_lsq_fail", exc)
    if best_x is not None and best_norm < tol:
        return best_x
    return None
