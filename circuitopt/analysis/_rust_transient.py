"""Serialize a ``CompiledTopology`` plan into ``circuitopt_core.CircuitProblem``
records (linear elements, sources, controlled sources). Devices are added by the
caller: ``DeviceTransientProblem`` for transient/DC, the campaign templates for
compiled campaigns.
"""
from __future__ import annotations


def _optional_index(value):
    return -1 if value is None else int(value)


def _term_record(value):
    kind, reference = value
    if int(kind) in (0, 1):
        return int(kind), int(reference), 0.0
    return int(kind), 0, float(reference)


def passive_problem_spec(plan, dynamic_sources=(), term_record=None):
    """Serialize linear/source MNA data shared by OTFT and BSIM4 grids.

    ``term_record(node_name, compiled_term)`` may override terminal encoding.
    Compiled campaigns use this hook to preserve symbolic rail-to-bias slots;
    ordinary transient callers keep the fixed-value encoding.
    """
    encode = (
        (lambda _node, value: _term_record(value))
        if term_record is None else term_record
    )
    return {
        "node_count": int(plan.n),
        "size": int(plan.n_aug),
        "resistors": [
            (encode(item.a_node, item.a), encode(item.b_node, item.b),
             _optional_index(item.ai), _optional_index(item.bi), float(item.g))
            for item in plan.resistors
        ],
        "capacitors": [
            (encode(item.a_node, item.a), encode(item.b_node, item.b),
             _optional_index(item.ai), _optional_index(item.bi), float(item.value))
            for item in plan.capacitors
        ],
        "current_sources": [
            (_optional_index(item.pi), _optional_index(item.qi), float(item.value))
            for item in plan.isources
        ],
        "dynamic_sources": [
            (_optional_index(pi), _optional_index(qi), int(input_index))
            for pi, qi, input_index in dynamic_sources
        ],
        "vccs": [
            (_optional_index(item.pi), _optional_index(item.qi),
             encode(item.cp_node, item.cp), encode(item.cn_node, item.cn),
             _optional_index(item.cpi), _optional_index(item.cni), float(item.gm))
            for item in plan.vccs
        ],
        "voltage_sources": [
            (encode(item.p_node, item.p), encode(item.q_node, item.q),
             _optional_index(item.pi), _optional_index(item.qi), int(item.bi),
             float(item.e_const), int(item.e_input_idx))
            for item in plan.vsources
        ],
        "vcvs": [
            (encode(item.p_node, item.p), encode(item.q_node, item.q),
             encode(item.cp_node, item.cp), encode(item.cn_node, item.cn),
             _optional_index(item.pi), _optional_index(item.qi),
             _optional_index(item.cpi), _optional_index(item.cni),
             int(item.bi), float(item.mu))
            for item in plan.vcvs
        ],
        "cccs": [
            (_optional_index(item.pi), _optional_index(item.qi),
             int(item.ctrl_bi), float(item.beta))
            for item in plan.cccs
        ],
        "ccvs": [
            (encode(item.p_node, item.p), encode(item.q_node, item.q),
             _optional_index(item.pi), _optional_index(item.qi), int(item.bi),
             int(item.ctrl_bi), float(item.gamma))
            for item in plan.ccvs
        ],
    }
