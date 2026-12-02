"""Physical operating-point measurements derived from solved source currents."""
from __future__ import annotations

import numpy as np

from ..run_contract import NUMERICAL_FAILURES
from ..run_contract import ModelEvaluationError, SimulationInvalid


def _rail_for_bulk(topo, bias, device, source_node):
    rail_values = topo.rail_values(bias)
    voltage = float(getattr(device, "vb", 0.0))
    matches = [
        name for name, value in rail_values.items()
        if np.isclose(float(value), voltage, rtol=0.0, atol=1e-12)
    ]
    explicit = (getattr(device, "binding", {}) or {}).get("bulk_rail")
    if explicit:
        if explicit not in rail_values:
            raise SimulationInvalid(
                "invalid_bulk_supply",
                f"explicit bulk rail {explicit!r} does not exist",
                analysis="dc_power",
            )
        if explicit not in matches:
            raise SimulationInvalid(
                "invalid_bulk_supply",
                f"bulk rail {explicit!r} voltage does not match vb={voltage:g} V",
                analysis="dc_power",
            )
        return explicit
    if source_node in matches:
        return source_node
    polarity = str(getattr(device, "POLARITY", "")).lower()
    preferred = (
        ("GND", "VSS", "VSSA", "VSSD")
        if polarity == "nmos"
        else ("VDD", "VCC", "VDDA", "VDDD")
    )
    named = [name for name in preferred if name in matches]
    if len(named) == 1:
        return named[0]
    return matches[0] if len(matches) == 1 else None


def source_power(topo, bias, node_vals, devices, branch_currents,
                 terminal_currents=None) -> dict:
    """DC power delivered by every explicit rail, from terminal/branch currents.

    ``terminal_currents`` ``{device: [d, g, s, bulk]}`` gives devices whose
    currents the engine already evaluated at this operating point (internal
    nodes included); they are used as is.
    """
    terminal_currents = terminal_currents or {}
    rail_values = {
        name: float(value) for name, value in topo.rail_values(bias).items()
    }
    delivered = {name: 0.0 for name in rail_values}

    def add(node, current_into_element):
        if node in delivered:
            delivered[node] += float(current_into_element)

    for name, drain, gate, source in topo.devices:
        dev = devices[name]
        vs = topo.node_v(source, node_vals, bias)
        vd = topo.node_v(drain, node_vals, bias)
        vg = topo.node_v(gate, node_vals, bias)
        if name in terminal_currents:
            d_i, g_i, s_i, _b = (float(v) for v in terminal_currents[name])
            add(drain, d_i)
            add(gate, g_i)
            add(source, s_i)
        elif getattr(dev, "HAS_TERMINAL_LINEARIZATION", False):
            try:
                currents = np.asarray(
                    dev.get_terminal_currents(vs, vd, vg), float)
            except NUMERICAL_FAILURES as exc:
                raise ModelEvaluationError(
                    name, "DC terminal-current power evaluation", exc) from exc
            if currents.shape != (4,) or not np.all(np.isfinite(currents)):
                raise ValueError(f"{name}: invalid four-terminal DC currents")
            add(drain, currents[0])
            add(gate, currents[1])
            add(source, currents[2])
            bulk_rail = _rail_for_bulk(topo, bias, dev, source)
            if bulk_rail is None and currents[3] != 0.0:
                raise SimulationInvalid(
                    "unresolved_bulk_supply",
                    f"{name}: non-zero bulk current cannot be assigned to one "
                    "explicit rail; bind the bulk voltage to a unique rail",
                    analysis="dc_power",
                )
            if bulk_rail is not None:
                add(bulk_rail, currents[3])
        else:
            try:
                current = (
                    getattr(dev, "kcl_sign", 1.0)
                    * abs(dev.get_Idc(vs, vd, vg))
                )
            except NUMERICAL_FAILURES as exc:
                raise ModelEvaluationError(
                    name, "DC power evaluation", exc) from exc
            add(drain, -current)
            add(source, current)

    for _name, a, b, resistance in topo.resistors:
        current = (
            topo.node_v(a, node_vals, bias) - topo.node_v(b, node_vals, bias)
        ) / resistance
        add(a, current)
        add(b, -current)
    for _name, p, q, current in topo.isources:
        add(p, current)
        add(q, -current)
    for _name, p, q, cp, cn, gm in topo.vccs:
        current = gm * (
            topo.node_v(cp, node_vals, bias) - topo.node_v(cn, node_vals, bias)
        )
        add(p, -current)
        add(q, current)
    for name, p, q, _value in topo.vsources:
        current = float(branch_currents[name])
        add(p, current)
        add(q, -current)
    for name, p, q, *_rest in (*topo.vcvs, *topo.ccvs):
        current = float(branch_currents[name])
        add(p, current)
        add(q, -current)
    for _name, p, q, ctrl_name, beta in topo.cccs:
        current = beta * float(branch_currents[ctrl_name])
        add(p, -current)
        add(q, current)

    per_source = {
        name: rail_values[name] * current for name, current in delivered.items()
    }
    if not all(np.isfinite(value) for value in per_source.values()):
        raise ValueError("non-finite source power")
    return {
        "per_source_w": per_source,
        "source_currents_a": delivered,
        "source_voltages_v": rail_values,
        "total_w": float(sum(per_source.values())),
    }


def _region_row(vds, vdsat, margin):
    if not all(np.isfinite(value) for value in (vds, vdsat)):
        return None
    return {
        "status": "valid",
        "saturated": bool(abs(vds) >= abs(vdsat) + float(margin)),
        "vds_v": float(vds),
        "vdsat_v": float(vdsat),
        "headroom_v": abs(vds) - abs(vdsat),
    }


def _engine_at_node_voltages(topo, bias, node_vals, devices):
    """The shared engine's terminal evaluation of every device at
    ``node_vals`` (internal unknowns settled at DC with the terminals held),
    or ``None`` when the engine does not carry these devices without their
    own terminal model."""
    if not devices or not all(
            getattr(dev, "TRANSIENT_BACKEND", None) == "otft_va"
            for dev in devices.values()):
        return None
    from ._rust_lti import engine_small_signal
    from ..compact_models.bsim4.rust_transient import build_device_problem
    from ..circuit.compiled_topology import CompiledTopology

    plan = CompiledTopology(topo, bias)
    problem = build_device_problem(plan, devices, None)
    return engine_small_signal(problem, plan, topo.guess_vector(node_vals))


def operating_regions(topo, bias, node_vals, devices, *, margin=0.0,
                      engine=None) -> dict:
    """Per-device operating region with signed PMOS-safe saturation checks.

    A device the shared engine carries reports the engine's own channel
    ``[vds, vdsat]`` at its solved internal state (``engine``, an
    :class:`~circuitopt.analysis._rust_lti.EngineSmallSignal`; built here from
    ``node_vals`` when not given). For the Verilog-A OTFT that is the
    intrinsic ``I(d1,d)`` channel: ``vds = V(d) - V(d1)`` and ``vdsat =
    -vods``, the model's own source-end overdrive, so the device is saturated
    once the drain-end overdrive argument ``V(d) - V(g) + Vfb`` falls through
    zero (see ``co_core::otft_va::saturation``). A compact model with its own
    ``get_operating_point`` (BSIM4 PDKs) reports its own ``vds``/``vdsat``.
    """
    if engine is None:
        try:
            engine = _engine_at_node_voltages(topo, bias, node_vals, devices)
        except NUMERICAL_FAILURES as exc:
            raise ModelEvaluationError(
                "circuit", "saturation operating-point evaluation", exc) from exc
    rows = {}
    for name, drain, gate, source in topo.devices:
        if (engine is not None and engine.saturation is not None
                and name in engine.index):
            vds, vdsat = engine.region(name)
            row = _region_row(vds, vdsat, margin)
            rows[name] = row or {"status": "unsupported", "saturated": None}
            continue
        dev = devices[name]
        getter = getattr(dev, "get_operating_point", None)
        if not callable(getter):
            rows[name] = {"status": "unsupported", "saturated": None}
            continue
        vs = topo.node_v(source, node_vals, bias)
        vd = topo.node_v(drain, node_vals, bias)
        vg = topo.node_v(gate, node_vals, bias)
        try:
            op = dict(getter(vs, vd, vg))
        except NUMERICAL_FAILURES as exc:
            raise ModelEvaluationError(
                name, "saturation operating-point evaluation", exc) from exc
        row = _region_row(float(op["vds"]), float(op["vdsat"]), margin)
        if row is None:
            raise ValueError(f"{name}: non-finite saturation operating point")
        rows[name] = row
    return rows


def device_op_table(ac_result) -> dict:
    """Per-MOSFET operating point from an AC result, without re-evaluating devices.

    Combines the solver's small-signal parameters (``ss``) with the BSIM
    operating regions: ``{name: {id, gm, gds, gmb, gm_id, gm_gds, cgs, cgd,
    vds, vdsat, headroom, saturated}}`` in SI units. ``headroom`` is
    |Vds| - |Vdsat|, the saturation margin to constrain in sizing loops
    (a more direct check than a gm/gds floor). Region fields are NaN/None for
    devices whose model reports no operating point.
    """
    regions = ac_result.get("operating_regions", {})
    table = {}
    for name, ss in ac_result["ss"].items():
        region = regions.get(name, {})
        current, gm, gds = float(ss["Ich"]), float(ss["gm"]), float(ss["gds"])
        table[name] = {
            "id": current, "gm": gm, "gds": gds, "gmb": float(ss.get("gmb", 0.0)),
            "gm_id": gm / current if current else 0.0,
            "gm_gds": gm / gds if gds else 0.0,
            "cgs": float(ss["Cgs"]), "cgd": float(ss["Cgd"]),
            "vds": float(region.get("vds_v", np.nan)),
            "vdsat": float(region.get("vdsat_v", np.nan)),
            "headroom": float(region.get("headroom_v", np.nan)),
            "saturated": region.get("saturated"),
        }
    return table
