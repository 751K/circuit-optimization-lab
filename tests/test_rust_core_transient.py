"""Public transient on the one native engine.

Every family runs on ``circuitopt_core.DeviceTransientProblem``: native BSIM4,
the Verilog-A OTFT (internal nodes and ``ddt`` unknowns solved by the circuit
Newton), and circuits without transistors. Device-level checks of the OTFT
branch equations live in ``co-core`` (``otft_va`` unit tests); the golden
corpus (``tests/golden/engine_parity``) pins the numbers.
"""
from __future__ import annotations

import numpy as np
import pytest

from circuitopt.analysis import transient_solver as transient_module
from circuitopt.circuit.topology import Topology

try:
    import circuitopt_core
except ImportError:  # pragma: no cover - optional compiled wheel
    circuitopt_core = None


requires_rust_transient = pytest.mark.skipif(
    circuitopt_core is None
    or not hasattr(circuitopt_core, "DeviceTransientProblem"),
    reason="circuitopt_core transient extension is not installed",
)


@requires_rust_transient
@pytest.mark.parametrize("integration_method", ["be", "gear2"])
def test_public_transient_uses_rust_grid(integration_method):
    """A linear RC runs the compiled fixed grid and matches the analytic step."""
    topo = Topology(
        solved=["OUT"], devices=[], rails={"VDD": 1.0, "GND": 0.0},
        resistors=[("R", "OUT", "GND", 1e3)],
        capacitors=[("C", "OUT", "GND", 1e-9)],
        isources=[("I", "VDD", "OUT", 1e-3)], outputs=("OUT",))
    times = np.linspace(0.0, 10e-6, 31)
    got = transient_module.transient(
        {}, {}, times, topo=topo, V0=np.array([0.0]),
        integration_method=integration_method, profile=True)

    assert got["rust_grid_solver"] is True
    assert got["rust_adaptive_solver"] is False
    assert got["transient_profile"]["rust_grid_solver"] is True
    assert got["nfail"] == 0
    # No max_step: the solver ran on the requested grid itself.
    assert got["nsubsteps"] == 0
    # Analytic: V(t) = I*R*(1 - exp(-t/RC)), tau = 1 us, endpoint ~ 1 V.
    # BE is first order (discretization error ~ h/tau ~ 5.5e-2 on this grid);
    # gear2/BDF2 is second order and much tighter.
    analytic = 1e-3 * 1e3 * (1.0 - np.exp(-times / 1e-6))
    np.testing.assert_allclose(got["output"][-1], analytic[-1], rtol=1e-3)
    # gear2 starts with one BE step (BDF2 needs history), so its worst point
    # is the first interval: ~3.4e-2 on this grid vs BE's ~5.4e-2.
    atol = 7e-2 if integration_method == "be" else 4e-2
    np.testing.assert_allclose(got["output"], analytic, atol=atol)


@requires_rust_transient
def test_public_adaptive_transient_uses_rust():
    """The adaptive Gear2 controller matches the analytic RC step response."""
    topo = Topology(
        solved=["OUT"], devices=[], rails={"GND": 0.0},
        resistors=[("R", "OUT", "GND", 1e3)],
        capacitors=[("C", "OUT", "GND", 1e-9)], outputs=("OUT",))
    times = np.array([0.0, 2e-6, 2.1e-6, 5e-6])
    current = np.array([0.0, 0.0, 1e-3, 1e-3])
    got = transient_module.transient(
        {}, {}, times, topo=topo, V0=np.array([0.0]),
        inputs={"iin": current}, current_inputs=[("GND", "OUT", "iin")],
        integration_method="gear2", adaptive=True, profile=True,
        adaptive_reltol=1e-5, adaptive_vabstol=1e-8,
        adaptive_max_steps=5000)

    assert got["rust_adaptive_solver"] is True
    assert got["rust_grid_solver"] is False
    assert got["adaptive"] is True
    assert got["adaptive_accepted_steps"] == len(got["t"]) - 1
    assert got["adaptive_rejected_steps"] >= 0
    t = np.asarray(got["t"])
    assert t[0] == times[0] and t[-1] == times[-1]
    # Endpoint: 1 mA * 1 kOhm step ramped over 2.0-2.1us; at t=5us the RC has
    # settled for ~2.95 tau -> V = 1 - exp(-2.95).
    np.testing.assert_allclose(
        got["output"][-1], 1.0 - np.exp(-(5e-6 - 2.05e-6) / 1e-6), rtol=1e-2)


AFE_SIZES = {"M6": (2264, 78), "M7": (61365, 61), "M8": (61365, 61),
             "M9": (3175, 468), "M10": (3175, 468), "M11": (465, 66),
             "M12": (894, 85), "M13": (894, 85), "M14": (5224, 46),
             "M15": (5224, 46)}
AFE_BIAS = {"VDD": 40.0, "VCM": 30.65, "VB": 9.84, "VC": 16.0}


@requires_rust_transient
@pytest.mark.parametrize("adaptive", [False, True])
def test_otft_afe_step_settles_to_the_small_signal_gain(adaptive):
    """The Verilog-A OTFT AFE: quiescent run holds the DC point and a small
    differential step settles to the AC midband gain."""
    from circuitopt.analysis.ac_solver import ac_solve

    t = np.linspace(0.0, 4e-3, 200)
    vcm = np.full(len(t), AFE_BIAS["VCM"])
    kwargs = dict(integration_method="gear2" if adaptive else "be",
                  adaptive=adaptive)
    quiet = transient_module.transient(AFE_SIZES, AFE_BIAS, t, vcm, vcm, **kwargs)
    assert quiet["nfail"] == 0
    assert abs(quiet["vout"][-1]) < 1e-6

    step = 0.5e-3
    vp = vcm + np.where(t >= 0.5e-3, step, 0.0)
    vn = vcm - np.where(t >= 0.5e-3, step, 0.0)
    got = transient_module.transient(AFE_SIZES, AFE_BIAS, t, vp, vn, **kwargs)
    gain = abs(got["vout"][-1]) / (2.0 * step)
    ac = ac_solve(AFE_SIZES, AFE_BIAS, np.logspace(0, 2, 5))
    assert gain == pytest.approx(float(np.max(ac["gains"])), rel=2e-3)
