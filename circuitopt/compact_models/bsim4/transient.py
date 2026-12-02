"""Charge-conserving circuit transient on the native device engine.

Every transistor family -- native BSIM4 and the Verilog-A OTFT -- and the
transistor-free passive circuit run through :func:`transient_native` on
``circuitopt_core.DeviceTransientProblem``. The module lives under ``bsim4``
for historical reasons; nothing in it is BSIM4-specific beyond the BSIM4
model-evaluation knobs (``bsim_final_load_tolerance``,
``bsim_model_bypass_tolerance``) it forwards.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ...analysis.adaptive_config import resolve_adaptive_config
from ...circuit.compiled_topology import CompiledTopology, TERM_INPUT, TERM_SOLVED
from ...circuit.device_factory import build_devices


_STEP_RATIO_RTOL = 1e-12


def _subdivision_count(interval, max_step):
    """Ceil an interval/limit ratio without splitting roundoff-only excess."""
    ratio = float(interval) / float(max_step)
    nearest = round(ratio)
    tolerance = _STEP_RATIO_RTOL * max(1.0, abs(ratio))
    if nearest >= 1 and abs(ratio - nearest) <= tolerance:
        return nearest
    return max(1, int(np.ceil(ratio)))


def _subdivision_counts(intervals, max_step):
    """:func:`_subdivision_count` over a whole interval array."""
    ratio = np.asarray(intervals, dtype=float) / float(max_step)
    nearest = np.round(ratio)
    tolerance = _STEP_RATIO_RTOL * np.maximum(1.0, np.abs(ratio))
    snapped = (nearest >= 1.0) & (np.abs(ratio - nearest) <= tolerance)
    return np.where(
        snapped, nearest, np.maximum(1.0, np.ceil(ratio))
    ).astype(int)


def _integration_coefficient_columns(tgrid, _method, provided):
    """Validate and split integration coefficients returned by the native solver."""
    if provided is None:
        raise RuntimeError(
            "native transient did not return its integration coefficients")
    coefficients = np.asarray(provided, dtype=float)
    if coefficients.shape != (len(tgrid), 3):
        raise RuntimeError(
            "native transient returned invalid integration coefficients: "
            f"{coefficients.shape}, expected {(len(tgrid), 3)}")
    if not np.all(np.isfinite(coefficients)):
        raise RuntimeError(
            "native transient returned non-finite integration coefficients")
    return coefficients[1:, 0], coefficients[1:, 1], coefficients[1:, 2]


def _shift_two(values):
    """``values[sample - 2]``, with sample 1 reusing ``values[0]``.

    Mirrors the scalar ``charges[sample - 2] if sample > 1 else
    charges[sample - 1]`` selection for the whole ``1 ..`` slice at once.
    """
    shifted = np.empty_like(values[1:])
    shifted[0] = values[0]
    shifted[1:] = values[:-2]
    return shifted


def _expanded_grid(tgrid, inputs, max_step):
    if max_step is None:
        return tgrid, inputs, np.arange(len(tgrid))
    max_step = float(max_step)
    if max_step <= 0.0:
        raise ValueError("max_step must be positive")
    counts = _subdivision_counts(np.diff(np.asarray(tgrid, dtype=float)), max_step)
    if not np.any(counts > 1):
        # Every interval already satisfies max_step, so the expansion is the
        # identity and the requested grid carries the waveforms unchanged.
        return tgrid, inputs, np.arange(len(tgrid))
    times = [float(tgrid[0])]
    requested = [0]
    for k in range(1, len(tgrid)):
        count = counts[k - 1]
        times.extend(np.linspace(tgrid[k - 1], tgrid[k], count + 1)[1:])
        requested.append(len(times) - 1)
    expanded = np.asarray(times, dtype=float)
    waveforms = {
        key: np.interp(expanded, tgrid, value)
        for key, value in inputs.items()
    }
    return expanded, waveforms, np.asarray(requested, dtype=int)


def native_terminal_sinks(plan, devices, topo, bias, node_inputs=None):
    """Where each device terminal's current goes in the public branch currents.

    Returns ``(columns, taps)``: ``columns`` names the device-fed outputs
    (``rail:``-less rail names, then ``node:<n>`` for waveform-driven nodes,
    then ``gate:<device>`` for transient-input gates) and ``taps`` is the
    ordered ``(device position, terminal 0..4 = d g s b, column, weight)`` list.
    The native fixed-grid solver accumulates these sums per sample itself
    (no per-device history); :func:`assemble_native_result` applies the
    same taps to recorded histories, so the two agree bit for bit.
    """
    node_inputs = dict(node_inputs or {})
    rail_values = topo.rail_values(bias)
    rails = [name for name, value in rail_values.items()
             if value != 0.0 and name not in node_inputs]
    columns = list(rails) + [f"node:{node}" for node in node_inputs]
    index = {name: k for k, name in enumerate(columns)}
    taps = []

    def bulk_rail(dev):
        if getattr(dev, "vb", None) is None:  # three-terminal family (OTFT)
            return None
        matches = [name for name in rails
                   if np.isclose(rail_values[name], dev.vb, rtol=0.0, atol=1e-15)]
        return matches[0] if matches else None

    for position, item in enumerate(plan.devices):
        terminals = tuple(node if node in rails else None
                          for node in (item.d_node, item.g_node, item.s_node))
        terminals += (bulk_rail(devices[item.name]),)
        for terminal, rail in enumerate(terminals):
            if rail is not None:
                taps.append((position, terminal, index[rail], -1.0))
        if item.name in topo.transient_inputs:
            index[f"gate:{item.name}"] = len(columns)
            columns.append(f"gate:{item.name}")
            taps.append((position, 1, index[f"gate:{item.name}"], -1.0))
        else:
            for terminal, node in enumerate((item.d_node, item.g_node, item.s_node)):
                key = f"node:{node}"
                if key in index:
                    taps.append((position, terminal, index[key], -1.0))
    return columns, taps


def native_record_request(plan, devices, topo, bias, node_inputs=None, linearize=None,
                          device_history=False):
    """The native per-sample recorder request every engine driver (fixed grid,
    adaptive Gear2, SAR continuation) takes as ``record=``.

    Terminal sums for the public branch currents are always requested; see
    :func:`native_terminal_sinks`. ``linearize`` is the public
    ``{"noise_frequency": f, "inputs": [waveform key, ...]}`` (keys become the
    plan's input indices); ``device_history`` adds per-device terminal
    currents and charges.
    """
    columns, taps = native_terminal_sinks(plan, devices, topo, bias, node_inputs)
    request = {"terminal_sinks": (len(columns), taps)}
    if device_history:
        request["device_history"] = True
    if linearize is not None:
        keys = list(linearize.get("inputs", ()))
        missing = [k for k in keys if k not in plan.input_index]
        if missing:
            raise ValueError(f"linearize inputs are not waveform inputs: {missing}")
        request["linearize"] = {
            "noise_frequency": linearize.get("noise_frequency"),
            "inputs": [int(plan.input_index[k]) for k in keys],
        }
    return request


def assemble_native_result(
    *,
    plan,
    devices,
    topo,
    bias,
    tgrid,
    input_matrix,
    requested_t,
    requested_index,
    integration_coefficients,
    xhist,
    recording,
    nfail,
    first_fail,
    method,
    node_inputs=None,
    linearize=None,
    adaptive=False,
    adaptive_config=None,
    native_profile=None,
    profile=False,
    nnear=0,
    failed_residuals=(),
    near_residuals=(),
):
    """Assemble the public transient payload from one accepted native trajectory.

    Both ordinary native transients and the compiled SAR continuation use this
    single reconstruction path, so terminal-charge derivatives, source-current
    signs, legacy aliases, and power-facing branch currents stay identical.

    ``recording`` is the native recorder dict for a
    :func:`native_record_request`: its ``terminal_sums`` give the device-fed
    branch currents, and its ``linearization`` (with the public ``linearize``
    request) becomes ``result["linearization"]``.
    """
    tgrid = np.asarray(tgrid, dtype=float)
    input_matrix = np.asarray(input_matrix, dtype=float)
    requested_t = np.asarray(requested_t, dtype=float)
    requested_index = np.asarray(requested_index, dtype=int)
    xhist = np.asarray(xhist, dtype=float)
    node_inputs = dict(node_inputs or {})
    native_profile = dict(native_profile or {})
    a0_col, a1_col, a2_col = _integration_coefficient_columns(
        tgrid, method, integration_coefficients)

    def term_series(term):
        """The whole-transient sample series for one compiled terminal."""
        kind, ref = term
        if kind == TERM_SOLVED:
            return xhist[:, ref]
        if kind == TERM_INPUT:
            return input_matrix[ref]
        return np.full(len(tgrid), float(ref))

    columns, _ = native_terminal_sinks(plan, devices, topo, bias, node_inputs)
    terminal_sums = np.asarray(recording["terminal_sums"], dtype=float)
    if terminal_sums.shape != (len(tgrid), len(columns)):
        raise RuntimeError(
            f"native BSIM4 terminal sums have shape {terminal_sums.shape}, "
            f"expected {(len(tgrid), len(columns))}")
    # Each column is a fresh (writable) copy; passives and sources add below.
    rail_currents = {}
    waveform_currents = {}
    for k, name in enumerate(columns):
        target = waveform_currents if name.startswith(("node:", "gate:")) else rail_currents
        target[name] = terminal_sums[:, k].copy()
    del terminal_sums

    def rail_for_node(node):
        return node if node in rail_currents else None

    for item in plan.resistors:
        current = (term_series(item.a) - term_series(item.b)) * item.g
        rail_a = rail_for_node(item.a_node)
        rail_b = rail_for_node(item.b_node)
        if rail_a is not None:
            rail_currents[rail_a] -= current
        if rail_b is not None:
            rail_currents[rail_b] += current
        if f"node:{item.a_node}" in waveform_currents:
            waveform_currents[f"node:{item.a_node}"] -= current
        if f"node:{item.b_node}" in waveform_currents:
            waveform_currents[f"node:{item.b_node}"] += current

    for item in plan.capacitors:
        voltage = term_series(item.a) - term_series(item.b)
        current = np.zeros(len(tgrid), dtype=float)
        if len(tgrid) > 1:
            current[1:] = item.value * (
                a0_col * voltage[1:]
                + a1_col * voltage[:-1]
                + a2_col * _shift_two(voltage)
            )
        rail_a = rail_for_node(item.a_node)
        rail_b = rail_for_node(item.b_node)
        if rail_a is not None:
            rail_currents[rail_a] -= current
        if rail_b is not None:
            rail_currents[rail_b] += current
        if f"node:{item.a_node}" in waveform_currents:
            waveform_currents[f"node:{item.a_node}"] -= current
        if f"node:{item.b_node}" in waveform_currents:
            waveform_currents[f"node:{item.b_node}"] += current

    for item in plan.isources:
        rail_p = rail_for_node(item.p_node)
        rail_q = rail_for_node(item.q_node)
        if rail_p is not None:
            rail_currents[rail_p] -= item.value
        if rail_q is not None:
            rail_currents[rail_q] += item.value
    for item in plan.vsources:
        branch = xhist[:, item.bi]
        rail_p = rail_for_node(item.p_node)
        rail_q = rail_for_node(item.q_node)
        if rail_p is not None:
            rail_currents[rail_p] -= branch
        if rail_q is not None:
            rail_currents[rail_q] += branch
    for item in plan.vcvs:
        branch = xhist[:, item.bi]
        rail_p = rail_for_node(item.p_node)
        rail_q = rail_for_node(item.q_node)
        if rail_p is not None:
            rail_currents[rail_p] -= branch
        if rail_q is not None:
            rail_currents[rail_q] += branch
    for item in plan.ccvs:
        branch = xhist[:, item.bi]
        rail_p = rail_for_node(item.p_node)
        rail_q = rail_for_node(item.q_node)
        if rail_p is not None:
            rail_currents[rail_p] -= branch
        if rail_q is not None:
            rail_currents[rail_q] += branch

    sampled = xhist[requested_index]
    nodes = {name: sampled[:, plan.idx[name]] for name in plan.solved}
    output = np.zeros(len(requested_t), dtype=float)
    for node, weight in plan.output_weights.items():
        output += weight * nodes[node]
    result = {
        "t": requested_t,
        "output": output,
        "vout": output,
        "nodes": nodes,
        "nfail": int(nfail),
        "nnear": int(nnear),
        "failed_residual_max": (
            float(max(failed_residuals)) if failed_residuals else 0.0
        ),
        "near_residual_max": (
            float(max(near_residuals)) if near_residuals else 0.0
        ),
        "nretry": 0,
        "nsubsteps": 0 if adaptive else int(len(tgrid) - len(requested_t)),
        "adaptive": bool(adaptive),
        "bsim4_native_transient": True,
        "bsim4_rust_transient": True,
        "backend": "bsim4_native",
        "integration_method": "gear2" if method in {"gear2", "bdf2"} else "be",
        "bsim_final_load_tolerance": float(
            native_profile.get("final_load_tolerance_v", 0.0)),
        "bsim_model_bypass_tolerance": float(
            native_profile.get("model_bypass_tolerance_v", 0.0)),
        "newton_error_fraction": float(
            native_profile.get("newton_error_fraction", 0.0)),
        "X_final": sampled[-1].copy(),
        "branch_currents": {
            name: sampled[:, index]
            for name, index in topo.vsource_index.items()
        } | {
            f"rail:{name}": values[requested_index]
            for name, values in rail_currents.items()
        } | {
            name: values[requested_index]
            for name, values in waveform_currents.items()
        },
    }
    if "linearization" in recording:
        result["linearization"] = _linearization_payload(
            plan, tgrid, recording["linearization"], linearize, integration_coefficients)
    if adaptive:
        result.update({
            "adaptive_reltol": float(adaptive_config.reltol),
            "adaptive_vabstol": float(adaptive_config.vabstol),
            "adaptive_iabstol": float(adaptive_config.iabstol),
            "adaptive_accepted_steps": int(native_profile["accepted_steps"]),
            "adaptive_rejected_steps": int(native_profile["rejected_steps"]),
            # The waveforms as sampled at the accepted times.
            "inputs": {
                key: np.asarray(input_matrix[pos], dtype=float).copy()
                for pos, key in enumerate(plan.input_keys)
            },
        })
    if profile:
        solver_steps = (
            native_profile["trial_solves"]
            if adaptive
            else native_profile["accepted_steps"]
        )
        failed_steps = native_profile["failed_step_indices"]
        result["transient_profile"] = {
            "enabled": True,
            "backend": "bsim4_native",
            "rust_grid_solver": True,
            "wall_time_s": native_profile["wall_time_s"],
            "intervals": len(requested_t) - 1,
            "solver_steps": solver_steps,
            "nsubsteps": 0 if adaptive else int(len(tgrid) - len(requested_t)),
            "adaptive": bool(adaptive),
            "accepted_steps": native_profile["accepted_steps"],
            "rejected_steps": native_profile["rejected_steps"],
            "trial_solves": native_profile["trial_solves"],
            "lte_estimates": native_profile["lte_estimates"],
            "lte_linear_solves": native_profile["lte_linear_solves"],
            "lte_rejections": native_profile["lte_rejections"],
            "newton_rejections": native_profile["newton_rejections"],
            "newton_iters_total": native_profile["newton_iters_total"],
            "newton_iters_avg": (
                native_profile["newton_iters_total"] / solver_steps
                if solver_steps
                else 0.0
            ),
            "bsim_evaluations": native_profile["bsim_evaluations"],
            "bsim_batch_calls": native_profile["bsim_batch_calls"],
            "gear2_predictor_steps": native_profile["gear2_predictor_steps"],
            "final_load_tolerance_v": native_profile[
                "final_load_tolerance_v"],
            "model_bypass_tolerance_v": native_profile[
                "model_bypass_tolerance_v"],
            "newton_error_fraction": native_profile["newton_error_fraction"],
            "bsim_evaluations_avg_per_solver_step": (
                native_profile["bsim_evaluations"] / solver_steps
                if solver_steps
                else 0.0
            ),
            "failed_steps": len(failed_steps),
            "failed_step_indices": failed_steps,
            "first_failed_step": int(first_fail) if first_fail >= 0 else None,
        }
    for legacy in ("VOP", "VON"):
        if legacy in nodes:
            result[legacy.lower()] = nodes[legacy]
    return result



def _linearization_payload(plan, times, linearization, request, coefficients):
    """``result["linearization"]``: the integrator's own small-signal record.

    ``G``/``C`` and the input couplings are :class:`~circuitopt.analysis.ltv_noise.PackedMatrices`
    (values at the topology's structural nonzeros only).
    """
    from ...analysis.ltv_noise import PackedMatrices

    def packed(key):
        values, index, rows, cols = linearization[key]
        return PackedMatrices(values, index, rows, cols)

    from .rust_transient import OTFT_INTERNAL_NODES

    G = packed("G")
    size = G.rows
    # Device-internal unknowns (Verilog-A OTFT) sit between the nodes and the
    # branch currents of the solved system.
    extra = size - plan.n_aug
    labels = {i: node for node, i in plan.idx.items()}
    for group in (plan.vsources, plan.vcvs, plan.ccvs):
        for item in group:
            labels[item.bi + extra] = f"I({getattr(item, 'name', item.bi)})"
    if extra:
        per_device = len(OTFT_INTERNAL_NODES)
        for k, item in enumerate(plan.devices):
            for j, name in enumerate(OTFT_INTERNAL_NODES):
                labels[plan.n + per_device * k + j] = f"{item.name}:{name}"
    out = {
        "t": np.asarray(times, dtype=float),
        "G": G,
        "C": packed("C"),
        "labels": [labels.get(i, f"x{i}") for i in range(size)],
        "devices": [item.name for item in plan.devices],
        # the integrator's scaled [a0, a1, a2] per sample: dq/dt ~ a0 q_k + a1 q_k-1 + a2 q_k-2
        "coefficients": np.ascontiguousarray(coefficients, dtype=float),
    }
    names = list((request or {}).get("inputs", ()))
    if names:
        out["inputs"] = {"names": names, "G": packed("Gin"), "C": packed("Cin")}
    if "noise_white" in linearization:
        out["noise"] = {"frequency": float((request or {}).get("noise_frequency")),
                        "white": linearization["noise_white"],
                        "flicker": linearization["noise_flicker"]}
    return out

def transient_native(
    sizes,
    bias,
    tgrid,
    *,
    topo,
    nf=None,
    V0=None,
    inputs=None,
    node_inputs=None,
    current_inputs: Sequence | None = None,
    corner=None,
    model_types=None,
    device_kwargs=None,
    integration_method="be",
    newton_maxit=30,
    newton_vtol=1e-8,
    newton_step_limit=0.25,
    max_step=None,
    gmin=1e-12,
    bsim_final_load_tolerance=0.0,
    bsim_model_bypass_tolerance=0.0,
    newton_error_fraction=0.0,
    adaptive=False,
    adaptive_reltol=1e-4,
    adaptive_vabstol=1e-6,
    adaptive_iabstol=1e-12,
    adaptive_max_steps=200000,
    adaptive_h0=None,
    adaptive_config=None,
    profile=False,
    linearize=None,
):
    """Integrate native device terminal currents and conserved terminal charges.

    The nonlinear residual uses each compact model's full terminal current and
    charge vectors (``(d, g, s, b)`` for BSIM4). Backward Euler and variable-step BDF2 are
    supported. BSIM internal drain/source resistance nodes are reduced by the
    native kernel at each Newton point; their poles are therefore treated
    quasi-statically while all external terminal charge is integrated.
    """
    method = str(integration_method).lower()
    if method not in {"be", "gear2", "bdf2"}:
        raise ValueError(
            f"integration_method must be 'be' or 'gear2', got {integration_method!r}")
    if adaptive and method not in {"gear2", "bdf2"}:
        raise ValueError("adaptive transient requires integration_method='gear2'")
    adaptive_config = resolve_adaptive_config(
        adaptive_config,
        adaptive_reltol=adaptive_reltol,
        adaptive_vabstol=adaptive_vabstol,
        adaptive_iabstol=adaptive_iabstol,
        adaptive_max_steps=adaptive_max_steps,
        adaptive_h0=adaptive_h0,
    )
    requested_t = np.asarray(tgrid, dtype=float)
    if requested_t.ndim != 1 or len(requested_t) < 2:
        raise ValueError("tgrid must contain at least two time points")
    if not np.all(np.diff(requested_t) > 0.0):
        raise ValueError("tgrid must be strictly increasing")
    if max_step is not None and (
        not np.isfinite(float(max_step)) or float(max_step) <= 0.0
    ):
        raise ValueError("max_step must be positive and finite")
    bsim_final_load_tolerance = float(bsim_final_load_tolerance)
    if (
        not np.isfinite(bsim_final_load_tolerance)
        or bsim_final_load_tolerance < 0.0
        or bsim_final_load_tolerance > 1e-12
    ):
        raise ValueError(
            "bsim_final_load_tolerance must be finite and within [0, 1e-12] V")
    bsim_model_bypass_tolerance = float(bsim_model_bypass_tolerance)
    if (
        not np.isfinite(bsim_model_bypass_tolerance)
        or bsim_model_bypass_tolerance < 0.0
        or bsim_model_bypass_tolerance > float(newton_vtol)
    ):
        raise ValueError(
            "bsim_model_bypass_tolerance must be finite and within "
            "[0, newton_vtol] V")
    newton_error_fraction = float(newton_error_fraction)
    if (
        not np.isfinite(newton_error_fraction)
        or newton_error_fraction < 0.0
        or newton_error_fraction > 1.0
    ):
        raise ValueError(
            "newton_error_fraction must be finite and within [0, 1]")
    if newton_error_fraction and not adaptive:
        raise ValueError(
            "newton_error_fraction needs the adaptive step controller, which "
            "owns the per-node error budget it is a fraction of")

    raw_inputs = {
        key: np.asarray(value, dtype=float)
        for key, value in (inputs or {}).items()
    }
    for key, value in raw_inputs.items():
        if value.shape != requested_t.shape:
            raise ValueError(
                f"Input waveform {key!r} shape {value.shape} != tgrid shape "
                f"{requested_t.shape}")
    if adaptive:
        tgrid = requested_t
        inputs = raw_inputs
        requested_index = np.arange(len(requested_t))
    else:
        tgrid, inputs, requested_index = _expanded_grid(
            requested_t, raw_inputs, max_step)
    input_keys = tuple(inputs)
    input_matrix = (
        np.vstack([inputs[key] for key in input_keys])
        if input_keys
        else np.empty((0, len(tgrid)), dtype=float)
    )
    node_inputs = dict(node_inputs or {})
    plan = CompiledTopology(
        topo,
        bias,
        input_keys=input_keys,
        node_inputs=node_inputs,
        transient_inputs=True,
    )
    devices = build_devices(
        sizes,
        nf=nf,
        corner=corner,
        topo=topo,
        model_types=model_types,
        device_kwargs=device_kwargs,
    )
    from .rust_transient import device_family

    device_family(plan, devices)

    n_aug = plan.n_aug
    if V0 is None:
        from .rust_transient import solve_native_dc

        rail_span = max(
            (abs(float(value)) for value in bias.values()),
            default=1.0,
        )
        # The start point must be solved in the SAME source configuration the
        # transient begins in: every waveform-driven vsource clamped at its
        # u(t0) sample.  Compiling without this pinned each such source to 0 V
        # at DC and the first transient step slammed the full source swing
        # through any coupling capacitor into high-impedance nets (measured on
        # the MDAC hold-phase testbench: both CDAC bottom plates stepped
        # 0 -> VCM at t0+, +0.42 V of common-mode on the floating inputs).
        # Rails driven through node_inputs and gates through transient_inputs
        # read their waveform's first sample too: the start plan is compiled
        # with the transient's own input mapping and solved at u(t0), so the
        # first step does not begin with a jump from the bias rail value.
        V0 = solve_native_dc(
            CompiledTopology(topo, bias, input_keys=input_keys,
                             node_inputs=node_inputs, transient_inputs=True,
                             dc_input_values={
                                 key: float(inputs[key][0]) for key in input_keys}),
            devices,
            topo.dc_guess_vectors(bias),
            step_limit=max(0.25, rail_span / 4.0),
            inputs=input_matrix[:, 0] if input_keys else None,
        )
        if V0 is not None and getattr(topo, "require_dc_in_box", False):
            if not topo.in_voltage_box(topo.node_vals(V0), bias):
                V0 = None
        if V0 is None:
            from ...analysis.ac_solver import ac_solve

            ac = ac_solve(
                sizes,
                bias,
                np.asarray([1.0]),
                topo=topo,
                nf=nf,
                corner=corner,
                model_types=model_types,
                device_kwargs=device_kwargs,
            )
            if ac is None:
                raise RuntimeError(
                    "native transient could not find a DC initial point")
            V0 = np.asarray(
                [ac["dc_op"][name] for name in topo.solved], dtype=float)
    else:
        V0 = np.asarray(V0, dtype=float)
    if len(V0) < n_aug:
        V0 = np.concatenate((V0, np.zeros(n_aug - len(V0))))
    elif len(V0) > n_aug:
        V0 = V0[:n_aug]

    dynamic_sources = []
    for pos, entry in enumerate(current_inputs or ()):
        if isinstance(entry, Mapping):
            p_node, q_node, key = entry["p"], entry["q"], entry["input"]
        else:
            p_node, q_node, key = entry
        if key not in plan.input_index:
            raise ValueError(
                f"current_inputs[{pos}] references missing waveform {key!r}")
        dynamic_sources.append((
            plan.solved_index(plan.compile_term(p_node)),
            plan.solved_index(plan.compile_term(q_node)),
            plan.input_index[key],
        ))

    def add_derivative(matrix, row, term, value):
        if row is not None and term[0] == TERM_SOLVED:
            matrix[row, term[1]] += value

    nnear = 0
    failed_residuals = []
    near_residuals = []
    from .rust_transient import solve_native_transient

    (
        solved_times,
        solved_inputs,
        integration_coefficients,
        xhist,
        nfail,
        first_fail,
        native_profile,
        recording,
    ) = solve_native_transient(
        plan,
        devices,
        V0,
        tgrid,
        input_matrix,
        dynamic_sources,
        method=method,
        newton_maxit=newton_maxit,
        newton_vtol=newton_vtol,
        newton_step_limit=newton_step_limit,
        gmin=gmin,
        final_load_tolerance=bsim_final_load_tolerance,
        model_bypass_tolerance=bsim_model_bypass_tolerance,
        newton_error_fraction=newton_error_fraction,
        adaptive=adaptive,
        adaptive_config=adaptive_config,
        max_step=max_step,
        profile=profile,
        record=native_record_request(plan, devices, topo, bias, node_inputs, linearize),
    )
    if adaptive:
        tgrid = solved_times
        input_matrix = solved_inputs
        requested_t = solved_times
        requested_index = np.arange(len(solved_times))
    result = assemble_native_result(
        plan=plan,
        devices=devices,
        topo=topo,
        bias=bias,
        tgrid=tgrid,
        input_matrix=input_matrix,
        requested_t=requested_t,
        requested_index=requested_index,
        integration_coefficients=integration_coefficients,
        xhist=xhist,
        recording=recording,
        nfail=nfail,
        first_fail=first_fail,
        method=method,
        node_inputs=node_inputs,
        linearize=linearize,
        adaptive=adaptive,
        adaptive_config=adaptive_config,
        native_profile=native_profile,
        profile=profile,
        nnear=nnear,
        failed_residuals=failed_residuals,
        near_residuals=near_residuals,
    )
    return result


# Deprecated aliases from when the engine was BSIM4-only; kept so external
# callers keep working. New code uses the generic names.
transient_native_bsim4 = transient_native
assemble_native_bsim4_result = assemble_native_result
