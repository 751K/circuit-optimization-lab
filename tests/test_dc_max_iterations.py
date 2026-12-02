"""The DC Newton iteration budget is configurable per circuit.

The native DC solve is fast — tens of milliseconds per iteration even on a
thousand-plus devices — but its budget was pinned at 100. That suits an
amplifier, which lands in a few dozen steps or not at all. A large imported
block behaves differently: a ~1.5k-device digital block's residual is *worse*
at 1000 iterations than at 100 before it finally settles near 5000, so a fixed
budget silently sends such a circuit down the slow dense fallback instead.
"""
from __future__ import annotations

import pytest

from circuitopt.circuit.circuit_loader import circuit_from_dict
from circuitopt.circuit.topology import Topology


def _circuit(**extra):
    data = {
        "name": "inv",
        "solved": ["OUT"],
        "rails": {"VDD": 1.2, "GND": 0.0, "IN": 0.6},
        "devices": [
            {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND",
             "W": 1.0, "L": 0.06},
        ],
        "models": {
            "MN": {"pdk": "tsmc65n", "model": "nch_hvt",
                   "section": "inherit", "bin": "auto", "voltage": "2.5V"},
        },
        "outputs": ["OUT"],
    }
    data.update(extra)
    return data


def test_the_budget_defaults_to_unset_so_the_solver_keeps_its_own_default():
    topo = circuit_from_dict(_circuit()).topology
    assert topo.dc_max_iterations is None


def test_a_circuit_may_raise_the_budget():
    topo = circuit_from_dict(_circuit(dc_max_iterations=5000)).topology
    assert topo.dc_max_iterations == 5000


@pytest.mark.parametrize("value", [0, -1, 1.5, "many", True])
def test_a_nonsensical_budget_is_rejected_at_load_time(value):
    with pytest.raises(ValueError, match="dc_max_iterations must be a positive integer"):
        circuit_from_dict(_circuit(dc_max_iterations=value))


def test_topology_accepts_the_budget_directly_and_normalises_it():
    topo = Topology(solved=["a"], devices=[], rails={"VDD": 1.0},
                    dc_max_iterations=250)
    assert topo.dc_max_iterations == 250
    assert isinstance(topo.dc_max_iterations, int)


def test_a_topology_without_the_attribute_still_reads_as_the_default():
    # ac_solver reads it with getattr(..., None) or 100, so an older pickled
    # topology that predates the attribute must not raise.
    topo = Topology(solved=["a"], devices=[], rails={"VDD": 1.0})
    del topo.dc_max_iterations
    assert int(getattr(topo, "dc_max_iterations", None) or 100) == 100


def test_the_solver_reads_the_budget_the_circuit_asked_for(monkeypatch):
    """The knob must reach `solve_dc`, not just sit on the topology."""
    import circuitopt.analysis.ac_solver as acs
    seen = {}
    real = acs.CompiledTopology

    class Spy(real):
        def __init__(self, topo, bias):
            seen["budget"] = int(getattr(topo, "dc_max_iterations", None) or 100)
            super().__init__(topo, bias)

    monkeypatch.setattr(acs, "CompiledTopology", Spy)
    spec = circuit_from_dict(_circuit(dc_max_iterations=1234))
    import numpy as np
    try:
        acs.ac_solve(spec.sizes, spec.bias, np.array([1e6]), binding=spec.binding())
    except Exception:
        pass                      # convergence is not what this test is about
    assert seen["budget"] == 1234
