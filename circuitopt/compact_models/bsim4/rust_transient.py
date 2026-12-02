"""Marshalling for the shared native transient engine.

Every device family -- native BSIM4 handles and the Verilog-A OTFT -- is solved
by the same compiled engine through ``circuitopt_core.DeviceTransientProblem``;
only the device records differ. A circuit uses one family.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np

from ...analysis._rust_transient import (
    _optional_index,
    _term_record,
    passive_problem_spec,
)
from ...circuit.compiled_topology import TERM_RAIL
from .native import Bsim4NativeError


BSIM4_FAMILY = "bsim4_native"
OTFT_FAMILY = "otft_va"
NATIVE_FAMILIES = (BSIM4_FAMILY, OTFT_FAMILY)
#: Unknowns each OTFT adds to the solved system, in order (``co_core::otft_va``):
#: the internal nodes, then the scaled ``ddt(V(s,gate1))`` / ``ddt(V(d,gate1))``.
OTFT_INTERNAL_NODES = ("d1", "s1", "gate1", "ddt_s", "ddt_d")


def device_family(plan, devices):
    """The one transient family every device of ``plan`` belongs to.

    A circuit without transistors uses the OTFT problem with no devices: the
    passive network goes through the same engine either way.
    """
    if not plan.devices:
        return OTFT_FAMILY
    families = {
        getattr(devices[item.name], "TRANSIENT_BACKEND", None)
        for item in plan.devices
    }
    if len(families) != 1 or next(iter(families)) not in NATIVE_FAMILIES:
        raise NotImplementedError(
            "the native transient engine needs every transistor in one of "
            f"{NATIVE_FAMILIES}; got {sorted(map(str, families))}")
    return next(iter(families))


@contextlib.contextmanager
def device_handles(plan, devices):
    """Lease the per-solve native handles a family needs (none for OTFT)."""
    leases = []
    try:
        if device_family(plan, devices) == BSIM4_FAMILY:
            for item in plan.devices:
                leases.append(devices[item.name].lease_native_solver_handle())
        yield [lease.device for lease in leases]
    finally:
        for lease in reversed(leases):
            lease.close()


def build_device_problem(plan, devices, handles, dynamic_sources=()):
    """The shared engine's problem for ``plan`` and its device family."""
    if device_family(plan, devices) != OTFT_FAMILY:
        return build_bsim4_problem(plan, devices, handles, dynamic_sources)
    import circuitopt_core

    circuit = circuitopt_core.CircuitProblem(
        passive_problem_spec(plan, dynamic_sources))
    records = [
        ([_term_record(item.d), _term_record(item.g), _term_record(item.s)],
         [_optional_index(item.di), _optional_index(item.gi),
          _optional_index(item.si)])
        for item in plan.devices
    ]
    params = [
        [float(x) for x in devices[item.name].otft_param_vector()]
        for item in plan.devices
    ]
    noise = [devices[item.name].otft_noise_constants() for item in plan.devices]
    return circuitopt_core.DeviceTransientProblem.otft(
        circuit, records, params, noise)


def build_bsim4_problem(plan, devices, handles, dynamic_sources=()):
    """Build the shared Rust four-terminal circuit problem around owned handles."""
    import circuitopt_core

    wrappers = [devices[item.name] for item in plan.devices]
    circuit = circuitopt_core.CircuitProblem(
        passive_problem_spec(plan, dynamic_sources))
    device_records = []
    for item, wrapper in zip(plan.devices, wrappers, strict=True):
        terms = [
            _term_record(item.d),
            _term_record(item.g),
            _term_record(item.s),
            _term_record((TERM_RAIL, wrapper.vb)),
        ]
        rows = [
            _optional_index(item.di),
            _optional_index(item.gi),
            _optional_index(item.si),
            -1,
        ]
        device_records.append((terms, rows))
    return circuitopt_core.DeviceTransientProblem.bsim4(
        circuit, device_records, [handle.pointer for handle in handles])


def solve_native_dc(
    plan,
    devices,
    guesses,
    *,
    max_iterations=100,
    step_limit=0.25,
    gmin=1e-12,
    inputs=None,
):
    """Return the first converged native DC state, reusing transient devices.

    ``inputs`` are the waveform-input values the plan's input terminals read
    (one per ``plan.input_keys``), e.g. every waveform at its first sample.

    This is the narrow fast path used before a native transient. Callers retain
    the full AC/DC fallback for difficult or topology-specific operating points.
    """
    with device_handles(plan, devices) as handles:
        problem = build_device_problem(plan, devices, handles)
        for guess in guesses:
            values = np.ascontiguousarray(guess, dtype=float)
            if values.shape != (plan.n_aug,) or not np.all(np.isfinite(values)):
                continue
            converged, candidate, _, _ = problem.solve_dc(
                values,
                np.ascontiguousarray(
                    np.empty(0) if inputs is None else inputs, dtype=float),
                max_iterations=int(max_iterations),
                step_limit=float(step_limit),
                gmin=float(gmin),
            )
            candidate = np.asarray(candidate, dtype=float)
            if (
                converged
                and candidate.shape == (plan.n_aug,)
                and np.all(np.isfinite(candidate))
            ):
                return candidate
        return None


def solve_native_transient(
    plan,
    devices,
    x0,
    tgrid,
    input_values,
    dynamic_sources,
    *,
    method,
    newton_maxit,
    newton_vtol,
    newton_step_limit,
    gmin,
    final_load_tolerance=0.0,
    model_bypass_tolerance=0.0,
    newton_error_fraction=0.0,
    adaptive=False,
    adaptive_config=None,
    max_step=None,
    profile=False,
    record=None,
):
    """Run device evaluation, MNA stamp, Newton, and time integration.

    ``record`` is the native per-sample recorder request, the same for the
    fixed grid and adaptive Gear2 (``{"device_history": bool,
    "terminal_sinks": (columns, taps), "linearize": {"noise_frequency": f,
    "inputs": [input index, ...]}}``, every key optional). The last tuple entry
    is the matching recording dict, one row per accepted sample.
    """
    record = dict(record or {})
    with device_handles(plan, devices) as handles:
        problem = build_device_problem(plan, devices, handles, dynamic_sources)
        started = time.perf_counter() if profile else 0.0
        if adaptive:
            if adaptive_config is None:
                raise ValueError("adaptive native transient requires adaptive_config")
            (
                completed,
                accepted_times,
                states,
                accepted_inputs,
                integration_coefficients,
                adaptive_stats,
                recording,
            ) = problem.solve_adaptive_gear2(
                np.ascontiguousarray(x0, dtype=float),
                np.ascontiguousarray(tgrid, dtype=float),
                np.ascontiguousarray(input_values, dtype=float),
                max_step=-1.0 if max_step is None else float(max_step),
                reltol=float(adaptive_config.reltol),
                voltage_abstol=float(adaptive_config.vabstol),
                current_abstol=float(adaptive_config.iabstol),
                max_steps=int(adaptive_config.max_steps),
                initial_step=(
                    -1.0
                    if adaptive_config.h0 is None
                    else float(adaptive_config.h0)
                ),
                max_iterations=int(newton_maxit),
                voltage_tolerance=float(newton_vtol),
                step_limit=float(newton_step_limit),
                gmin=float(gmin),
                final_load_tolerance=float(final_load_tolerance),
                model_bypass_tolerance=float(model_bypass_tolerance),
                newton_error_fraction=float(newton_error_fraction),
                profile=bool(profile),
                record=record,
            )
            (
                accepted_steps,
                rejected_steps,
                trial_solves,
                newton_iterations,
                bsim_evaluations,
                bsim_batches,
                gear2_predictor_steps,
                lte_estimates,
                lte_linear_solves,
                lte_rejections,
                newton_rejections,
            ) = adaptive_stats
            failures = 0
            first_failure = -1
            failed_steps = []
            accepted_times = np.asarray(accepted_times, dtype=float)
            accepted_inputs = np.asarray(accepted_inputs, dtype=float).T
            integration_coefficients = np.asarray(
                integration_coefficients, dtype=float)
        else:
            (
                completed,
                states,
                failures,
                first_failure,
                newton_iterations,
                bsim_evaluations,
                bsim_batches,
                gear2_predictor_steps,
                failed_steps,
                recording,
            ) = problem.solve_fixed_grid(
                np.ascontiguousarray(x0, dtype=float),
                np.ascontiguousarray(tgrid, dtype=float),
                np.ascontiguousarray(input_values, dtype=float),
                integration_method=method,
                max_iterations=int(newton_maxit),
                voltage_tolerance=float(newton_vtol),
                step_limit=float(newton_step_limit),
                gmin=float(gmin),
                final_load_tolerance=float(final_load_tolerance),
                model_bypass_tolerance=float(model_bypass_tolerance),
                profile=bool(profile),
                record=record,
            )
            accepted_times = np.asarray(tgrid, dtype=float)
            accepted_inputs = np.asarray(input_values, dtype=float)
            integration_coefficients = np.asarray(
                problem.fixed_grid_coefficients(
                    np.ascontiguousarray(tgrid, dtype=float),
                    integration_method=method,
                ),
                dtype=float,
            )
            accepted_steps = len(accepted_times) - 1
            rejected_steps = 0
            trial_solves = accepted_steps
            lte_estimates = 0
            lte_linear_solves = 0
            lte_rejections = 0
            newton_rejections = 0
        wall_time_s = time.perf_counter() - started if profile else 0.0
        if not completed:
            location = (
                f"step {int(first_failure)}"
                if int(first_failure) >= 0
                else f"t={accepted_times[-1]:.6g}"
                if len(accepted_times)
                else "initialization"
            )
            detail = (
                f" (accepted {accepted_steps}, rejected {rejected_steps}: "
                f"{newton_rejections} Newton, {lte_rejections} LTE)"
                if adaptive else ""
            )
            raise Bsim4NativeError(
                f"native transient failed at {location}{detail}")
        states = np.asarray(states, dtype=float)
        sums = recording.get("terminal_sums")
        if sums is not None and not np.all(np.isfinite(sums)):
            raise Bsim4NativeError("Rust native transient returned non-finite terminal sums")
        return (
            accepted_times,
            accepted_inputs,
            integration_coefficients,
            states,
            int(failures),
            int(first_failure),
            {
                "wall_time_s": float(wall_time_s),
                "newton_iters_total": int(newton_iterations),
                "bsim_evaluations": int(bsim_evaluations),
                "bsim_batch_calls": int(bsim_batches),
                "gear2_predictor_steps": int(gear2_predictor_steps),
                "failed_step_indices": [int(index) for index in failed_steps],
                "adaptive": bool(adaptive),
                "accepted_steps": int(accepted_steps),
                "rejected_steps": int(rejected_steps),
                "trial_solves": int(trial_solves),
                "lte_estimates": int(lte_estimates),
                "lte_linear_solves": int(lte_linear_solves),
                "lte_rejections": int(lte_rejections),
                "newton_rejections": int(newton_rejections),
                "final_load_tolerance_v": float(final_load_tolerance),
                "model_bypass_tolerance_v": float(model_bypass_tolerance),
                "newton_error_fraction": float(newton_error_fraction),
            },
            recording,
        )


# Deprecated aliases from when the engine was BSIM4-only; kept so external
# callers keep working. New code uses the generic names.
solve_bsim4_dc_rust = solve_native_dc
solve_bsim4_rust = solve_native_transient
