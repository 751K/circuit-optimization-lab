"""Power-up check: ramp a supply from 0 and see whether the circuit reaches its DC point.

A DC solve finds *an* operating point. Self-biased references (constant-gm /
beta-multiplier loops, bandgaps) also have a zero-current one, and only a
transient from the all-off state shows whether the start-up circuit actually
leaves it. :func:`power_up` starts the transient with every solved node at
0 V (an explicit all-off initial state, rather than a DC solve), ramps one
supply node with a PWL waveform, and compares the chosen nodes at the end of
the run with the DC operating point of the same circuit.

Nodes held by slow testbench loops (e.g. a DC servo with a 1 F capacitor)
will not settle within a microsecond-scale run; leave them out of ``nodes``.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .analysis_dispatch import build_periodic_context, run_analysis_suite
from .circuit_loader import CircuitSpec, circuit_from_dict, load_circuit_json
from .transient_solver import transient


def _spec(circuit) -> CircuitSpec:
    if isinstance(circuit, CircuitSpec):
        return circuit
    if isinstance(circuit, Mapping):
        return circuit_from_dict(dict(circuit))
    return load_circuit_json(circuit)


def power_up(circuit, *, rail: str = "VDD", v_final: float | None = None,
             nodes: Sequence[str] | None = None, t_ramp: float = 1e-6,
             t_stop: float = 5e-6, n_points: int = 501, tol: float = 5e-3,
             transient_options: Mapping[str, Any] | None = None) -> dict:
    """Ramp ``rail`` 0 -> ``v_final`` over ``t_ramp`` and compare with the DC point.

    ``circuit`` is a :class:`CircuitSpec`, a circuit dict or a JSON path;
    ``v_final`` defaults to the rail's bias value. Returns ``{"t", "nodes"
    (waveforms), "final", "dc", "error" (|final - dc| per compared node),
    "started" (all errors <= tol), "transient"}``.
    """
    spec = _spec(circuit)
    if v_final is None:
        key = spec.topology.rails.get(rail, rail)
        v_final = float(spec.bias[key] if isinstance(key, str) else key)
    tgrid = np.linspace(0.0, float(t_stop), int(n_points))
    periodic = {
        # PWL inputs are periodic: keep every breakpoint < period so the
        # waveform holds v_final over the whole run instead of wrapping
        "period": 2.0 * float(t_stop),
        "inputs": {"ramp": {"type": "pwl", "times": [0.0, t_ramp, float(t_stop)],
                            "values": [0.0, float(v_final), float(v_final)]}},
        "node_inputs": {rail: "ramp"},
    }
    context = build_periodic_context(spec, periodic, tgrid=tgrid)
    options = {"max_retry_subdivisions": 8, "fallback_least_squares": True,
               **dict(transient_options or {})}
    tr = transient(spec.sizes, spec.bias, tgrid, binding=spec.binding(),
                   inputs=context["inputs"], node_inputs=context["node_inputs"],
                   current_inputs=context["current_inputs"],
                   signed_devices=context["signed_devices"],
                   V0=np.zeros(len(spec.topology.solved)), **options)
    dc = run_analysis_suite(spec, {"ac": {"freqs": [1.0]}})["ac"]["dc_op"]
    waves = {name: np.asarray(v, float) for name, v in tr["nodes"].items()}
    compare = list(nodes) if nodes is not None else [n for n in waves if n in dc]
    final = {n: float(waves[n][-1]) for n in compare}
    error = {n: abs(final[n] - float(dc[n])) for n in compare}
    return {"t": np.asarray(tr["t"], float), "nodes": waves, "final": final,
            "dc": {n: float(dc[n]) for n in compare}, "error": error,
            "started": bool(error) and max(error.values()) <= tol
            and int(tr.get("nfail", 0)) == 0, "transient": tr}
