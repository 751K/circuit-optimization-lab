"""Native BSIM4 recorders: the solver's terminal-current sums equal the
reconstruction from a full per-device history, on every driver.

Both come from the same solve (``record=`` asks for the two recorders at
once), so the comparison is exact.
"""
import numpy as np
import pytest

from circuitopt.analysis.transient_solver import transient

T = np.linspace(0.0, 20e-9, 401)


def _spec():
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    def model(kind, **kw):
        return {"pdk": "tsmc65n", "model": kind, "section": "inherit", "bin": "auto",
                "voltage": "2.5V", **kw}

    return circuit_from_dict({
        "name": "sink_inv",
        "solved": ["G", "OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "IN": 0.0},
        "devices": [
            {"name": "MN", "drain": "OUT", "gate": "G", "source": "GND", "W": 1.0, "L": 0.28},
            {"name": "MP", "drain": "OUT", "gate": "G", "source": "VDD", "W": 2.0, "L": 0.28},
            {"name": "MS", "drain": "G", "gate": "VDD", "source": "IN", "W": 1.0, "L": 0.28},
        ],
        "models": {"MN": model("nmos"), "MP": model("pmos", vb=2.5), "MS": model("nmos")},
        "resistors": [["RL", "VDD", "OUT", 1e5]],
        "capacitors": [["CG", "G", "GND", 20e-15], ["CL", "OUT", "GND", 50e-15]],
        "bias": {"VDD": 2.5},
        "outputs": ["OUT"],
        "dc_guesses": [{"G": 0.8, "OUT": 1.5}],
    })


def _run(**kw):
    spec = _spec()
    u = 1.25 + 1.0 * np.sin(2 * np.pi * T / 10e-9)
    try:
        return transient(spec.sizes, spec.bias, T, binding=spec.binding(),
                         inputs={"w_in": u}, node_inputs={"IN": "w_in"}, **kw)
    except Exception as exc:
        if "TSMC65" in str(exc) or "tsmc65" in str(exc):
            pytest.skip(f"TSMC65 cards unavailable: {exc}")
        raise


def _shift_two(values):
    shifted = np.empty_like(values[1:])
    shifted[0] = values[0]
    shifted[1:] = values[:-2]
    return shifted


def _sums_from_history(taps, columns, currents, charges, coefficients):
    """Reference: each tapped terminal's I_k + a0 Q_k + a1 Q_k-1 + a2 Q_k-2."""
    a0, a1, a2 = coefficients[1:, 0], coefficients[1:, 1], coefficients[1:, 2]
    sums = np.zeros((len(currents), columns))
    for device, terminal, column, weight in taps:
        total = currents[:, device, terminal].copy()
        q = charges[:, device, terminal]
        total[1:] += a0 * q[1:] + a1 * q[:-1] + a2 * _shift_two(q)
        sums[:, column] += weight * total
    return sums


@pytest.mark.parametrize("kw", [
    {"integration_method": "be"},
    {"integration_method": "gear2"},
    {"integration_method": "gear2", "adaptive": True},
], ids=["be", "gear2", "adaptive"])
def test_solver_sums_match_history_reconstruction(kw, monkeypatch):
    from circuitopt.compact_models.bsim4 import rust_transient

    original = rust_transient.solve_native_transient
    seen = {}

    def with_history(*args, **kwargs):
        kwargs["record"] = {**kwargs["record"], "device_history": True}
        out = original(*args, **kwargs)
        seen["request"], seen["coefficients"], seen["recording"] = (
            kwargs["record"], out[2], out[-1])
        return out

    monkeypatch.setattr(rust_transient, "solve_native_transient", with_history)
    res = _run(**kw)
    columns, taps = seen["request"]["terminal_sinks"]
    rec = seen["recording"]
    ref = _sums_from_history(taps, columns, rec["device_currents"], rec["device_charges"],
                             seen["coefficients"])
    assert np.array_equal(rec["terminal_sums"], ref)
    assert {"rail:VDD", "node:IN"} <= set(res["branch_currents"])
    assert np.max(np.abs(res["branch_currents"]["rail:VDD"])) > 1e-6


def test_adaptive_and_fixed_grid_take_the_same_record_request():
    """linearize is a recorder like any other: the adaptive driver returns it
    too, one row per accepted sample."""
    from circuitopt.analysis.ltv_noise import PackedMatrices

    res = _run(integration_method="gear2", adaptive=True,
               linearize={"noise_frequency": 1e3, "inputs": ["w_in"]})
    lin = res["linearization"]
    assert isinstance(lin["G"], PackedMatrices)
    assert len(lin["G"]) == len(lin["t"]) == len(res["t"]) == len(lin["coefficients"])
    assert lin["noise"]["white"].shape == (len(lin["t"]), 3)
    assert np.all(np.isfinite(lin["inputs"]["G"].values))
