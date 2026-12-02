//! Adaptive variable-step Gear2 transient: candidate-step Newton, the
//! charge-defect correction and the LTE-controlled step loop.

use super::*;

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveOptions {
    pub newton: Options,
    pub max_step: f64,
    pub reltol: f64,
    pub voltage_abstol: f64,
    /// Reserved for future dynamic current states such as inductor currents.
    /// Algebraic MNA voltage-source branch currents are not LTE states.
    pub current_abstol: f64,
    pub max_steps: usize,
    pub initial_step: f64,
    /// Fraction of each node's step-error budget the Newton update must fall
    /// below. Exactly zero keeps the plain absolute `newton.voltage_tolerance`
    /// criterion. See [`NewtonBudget`].
    pub newton_error_fraction: f64,
}

impl AdaptiveOptions {
    /// The per-node Newton budget for a step leaving `previous_state`, or
    /// `None` when the plain absolute criterion is configured.
    pub(super) fn newton_budget<'a>(&self, previous_state: &'a [f64]) -> Option<NewtonBudget<'a>> {
        (self.newton_error_fraction.is_finite() && self.newton_error_fraction > 0.0).then_some(
            NewtonBudget {
                fraction: self.newton_error_fraction,
                reltol: self.reltol,
                voltage_abstol: self.voltage_abstol,
                previous_state,
            },
        )
    }
}

#[derive(Clone, Debug)]
pub struct AdaptiveResult {
    pub completed: bool,
    pub times: Vec<f64>,
    pub states: Vec<Vec<f64>>,
    pub inputs: Vec<Vec<f64>>,
    pub coefficients: Vec<[f64; 3]>,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub trial_solves: usize,
    pub profile: Profile,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stamp_adaptive_candidate_system<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    state: &[f64],
    input_now: &[f64],
    evaluations: &[Evaluation<N>],
    previous_charges: &[[f64; N]],
    previous2_charges: &[[f64; N]],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    gmin: f64,
    system: &mut LinearSystem,
) -> bool {
    // `clear()`, not two `fill`s: a sparse system keeps its values outside
    // `jacobian`, so filling that (empty) vector would leave the previous
    // iteration's stamps in place and accumulate them.
    system.clear();
    if devices.len() != evaluations.len()
        || devices.len() != previous_charges.len()
        || devices.len() != previous2_charges.len()
    {
        return false;
    }
    for (position, (device, evaluation)) in devices
        .iter()
        .copied()
        .zip(evaluations.iter().copied())
        .enumerate()
    {
        for terminal_row in 0..N {
            let Some(row) = device.rows[terminal_row] else {
                continue;
            };
            system.residual[row] += evaluation.currents[terminal_row]
                + coefficients[0] * evaluation.charges[terminal_row]
                + coefficients[1] * previous_charges[position][terminal_row]
                + coefficients[2] * previous2_charges[position][terminal_row];
            for (terminal_col, column) in device.rows.iter().enumerate() {
                let Some(column) = *column else {
                    continue;
                };
                system.add_jacobian(
                    row,
                    column,
                    evaluation.conductance[terminal_row][terminal_col]
                        + coefficients[0] * evaluation.capacitance[terminal_row][terminal_col],
                );
            }
        }
    }
    stamp_linear_elements(
        circuit,
        state,
        input_now,
        coefficients,
        history,
        history2,
        gmin,
        system,
    )
}

/// Solve for the projected BDF3-minus-BDF2 charge-defect correction of the
/// converged candidate, leaving it in `system.residual`. `false` when the
/// defect is not finite or the solve fails; the [`StepController`] normalizes
/// the correction into the step's error.
#[allow(clippy::too_many_arguments)]
pub(super) fn charge_defect_correction<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluations: &[Evaluation<N>],
    charges1: &[[f64; N]],
    charges2: &[[f64; N]],
    charges3: &[[f64; N]],
    history_now: &HistoryTerms,
    history1: &HistoryTerms,
    history2: &HistoryTerms,
    history3: &HistoryTerms,
    defect_weights: [f64; 4],
    system: &mut LinearSystem,
    pivots: &[usize],
) -> bool {
    // `solve_adaptive_candidate` leaves the converged candidate Jacobian in
    // pivoted-LU form. LTE changes only the right-hand side, so reuse that
    // factorization instead of stamping and decomposing the same matrix again.
    system.residual.fill(0.0);
    if devices.len() != charges3.len() {
        return false;
    }
    for (position, (device, evaluation)) in devices
        .iter()
        .copied()
        .zip(evaluations.iter().copied())
        .enumerate()
    {
        for terminal in 0..N {
            let Some(row) = device.rows[terminal] else {
                continue;
            };
            system.residual[row] += defect_weights[0] * evaluation.charges[terminal]
                + defect_weights[1] * charges1[position][terminal]
                + defect_weights[2] * charges2[position][terminal]
                + defect_weights[3] * charges3[position][terminal];
        }
    }
    for (position, capacitor) in circuit.capacitors.iter().enumerate() {
        let defect = capacitor.capacitance
            * (defect_weights[0] * history_now.capacitor_dv[position]
                + defect_weights[1] * history1.capacitor_dv[position]
                + defect_weights[2] * history2.capacitor_dv[position]
                + defect_weights[3] * history3.capacitor_dv[position]);
        if let Some(row) = capacitor.ai {
            system.residual[row] += defect;
        }
        if let Some(row) = capacitor.bi {
            system.residual[row] -= defect;
        }
    }
    if !system.residual.iter().all(|value| value.is_finite()) {
        return false;
    }
    // Reuse the factors the Newton correction already produced: same matrix,
    // second right-hand side.
    let mut estimate = std::mem::take(&mut system.residual);
    let solved = system.solve_with_factors(pivots, &mut estimate);
    system.residual = estimate;
    solved
}

/// Per-node Newton convergence budget derived from the step-error weights.
///
/// The plain criterion bounds every node's Newton update by one absolute
/// `voltage_tolerance`. That is the same number for a node sitting at the rail
/// and for one near zero, so on a rail-referenced circuit it converges the
/// large nodes far past what the step controller is about to tolerate: the
/// step is accepted at `reltol * |V| + vabstol`, which at 0.9 V is two orders
/// of magnitude coarser than a 1e-8 V update.
///
/// With this active each node instead converges to `fraction` of its own step
/// budget, so Newton stops once its remaining error is negligible against the
/// error the integrator already accepts. The bound stays per node rather than
/// root-mean-square: an aggregate norm lets one badly converged node hide
/// behind the rest, and here every node is a signoff output. Nodes near zero
/// are held to `fraction * vabstol`, which is *tighter* than the absolute
/// tolerance they had before.
#[derive(Clone, Copy, Debug)]
pub(super) struct NewtonBudget<'a> {
    pub(super) fraction: f64,
    pub(super) reltol: f64,
    pub(super) voltage_abstol: f64,
    pub(super) previous_state: &'a [f64],
}

impl NewtonBudget<'_> {
    /// Largest node update measured in units of that node's step budget,
    /// skipping the `flow` unknowns (see `unknown_is_flow`).
    pub(super) fn peak_normalized(
        &self,
        update: &[f64],
        state: &[f64],
        node_count: usize,
        flow: &[bool],
    ) -> Option<f64> {
        let controlled = node_count
            .min(update.len())
            .min(state.len())
            .min(self.previous_state.len());
        let mut peak = 0.0f64;
        for index in 0..controlled {
            let delta = update[index];
            if !delta.is_finite() {
                return None;
            }
            if flow.get(index).copied().unwrap_or(false) {
                continue;
            }
            let scale = (self.reltol * state[index].abs().max(self.previous_state[index].abs())
                + self.voltage_abstol)
                .max(integrator::ADAPTIVE_SCALE_FLOOR);
            peak = peak.max((delta / scale).abs());
        }
        // Rows past `controlled` still must not be NaN: they are applied to the
        // state even though they carry no budget of their own.
        for value in update.iter().take(node_count).skip(controlled) {
            if !value.is_finite() {
                return None;
            }
        }
        Some(peak)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_adaptive_candidate<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    evaluator_indices: &[usize],
    state: &mut [f64],
    previous_charges: &[[f64; N]],
    previous2_charges: &[[f64; N]],
    input_now: &[f64],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    options: Options,
    budget: Option<NewtonBudget<'_>>,
    flow: &[bool],
    terminal_batch: &mut [[f64; N]],
    evaluation_batch: &mut [Evaluation<N>],
    system: &mut LinearSystem,
    pivots: &mut [usize],
    profile: &mut Profile,
) -> bool {
    for _iteration in 0..options.max_iterations {
        if options.profile {
            profile.newton_iterations += 1;
        }
        let evaluated = evaluate_devices(
            evaluator,
            devices,
            evaluator_indices,
            state,
            input_now,
            terminal_batch,
            evaluation_batch,
            profile,
            options.profile,
        );
        let stamped = evaluated
            && stamp_adaptive_candidate_system(
                circuit,
                devices,
                state,
                input_now,
                evaluation_batch,
                previous_charges,
                previous2_charges,
                coefficients,
                history,
                history2,
                options.gmin,
                system,
            );
        // Strict partial pivoting here, unlike the DC path's diagonal
        // preference: the adaptive candidate matrix carries C/h terms whose
        // scale swings with the step, and the truncation-error estimate is
        // solved against these same factors — a weaker pivot shows up as a
        // bad estimate and an endlessly rejected step, not as a failed solve.
        if !stamped || !system.factor_neg_rhs(pivots, 1.0) {
            return false;
        }
        // Potentials only (see `unknown_is_flow`): every unknown must still be
        // finite, but a flow is not held to a voltage tolerance or step limit.
        let mut peak = 0.0f64;
        for (value, &is_flow) in system.residual[..circuit.node_count].iter().zip(flow) {
            if !value.is_finite() {
                return false;
            }
            if !is_flow {
                peak = peak.max(value.abs());
            }
        }
        let converged = match budget {
            None => peak <= options.voltage_tolerance,
            Some(budget) => {
                match budget.peak_normalized(&system.residual, state, circuit.node_count, flow) {
                    None => return false,
                    Some(normalized) => normalized <= budget.fraction,
                }
            }
        };
        if converged {
            return true;
        }
        if peak > options.step_limit {
            let scale = options.step_limit / peak;
            for value in &mut system.residual {
                *value *= scale;
            }
        }
        for (value, delta) in state.iter_mut().zip(&system.residual) {
            *value += delta;
        }
    }
    false
}

/// Adaptive variable-step Gear2 using a charge-history defect LTE estimate.
pub fn solve_adaptive_gear2<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    source_times: &[f64],
    source_inputs: Waveforms<'_>,
    options: AdaptiveOptions,
) -> AdaptiveResult {
    solve_adaptive_gear2_recording(
        circuit,
        devices,
        evaluator,
        initial,
        source_times,
        source_inputs,
        options,
        &RecordSpec::default(),
    )
    .0
}

/// [`solve_adaptive_gear2`] that hands every accepted sample to the recorders
/// in `spec` (see [`crate::recording`]); one row per accepted sample.
#[allow(clippy::too_many_arguments)]
pub fn solve_adaptive_gear2_recording<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    source_times: &[f64],
    source_inputs: Waveforms<'_>,
    options: AdaptiveOptions,
    spec: &RecordSpec,
) -> (AdaptiveResult, Recording) {
    let mut recording = Recording::new(spec, circuit, devices, source_times.len());
    let result = if spec
        .validate(devices.len(), N, source_inputs.rows())
        .is_err()
    {
        AdaptiveResult {
            completed: false,
            times: Vec::new(),
            states: Vec::new(),
            inputs: Vec::new(),
            coefficients: Vec::new(),
            accepted_steps: 0,
            rejected_steps: 0,
            trial_solves: 0,
            profile: Profile::default(),
        }
    } else {
        solve_adaptive_gear2_impl(
            circuit,
            devices,
            evaluator,
            initial,
            source_times,
            source_inputs,
            options,
            &mut recording,
        )
    };
    recording.finish(result.times.len());
    (result, recording)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_adaptive_gear2_impl<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    source_times: &[f64],
    source_inputs: Waveforms<'_>,
    options: AdaptiveOptions,
    recording: &mut Recording,
) -> AdaptiveResult {
    let env = RecordEnv {
        circuit,
        devices,
        gmin: options.newton.gmin,
    };
    let valid_options = options.reltol > 0.0
        && options.reltol.is_finite()
        && options.voltage_abstol > 0.0
        && options.voltage_abstol.is_finite()
        && options.current_abstol > 0.0
        && options.current_abstol.is_finite()
        && options.max_steps > 0
        && options.max_step.is_finite()
        && options.initial_step.is_finite()
        && options.newton.max_iterations > 0
        && options.newton.voltage_tolerance > 0.0
        && options.newton.voltage_tolerance.is_finite()
        && options.newton.step_limit > 0.0
        && options.newton.step_limit.is_finite()
        && options.newton.gmin >= 0.0
        && options.newton.gmin.is_finite();
    if !valid_options
        || validate_fixed_grid_input(circuit, devices, initial, source_times, source_inputs)
            .is_err()
    {
        return AdaptiveResult {
            completed: false,
            times: Vec::new(),
            states: Vec::new(),
            inputs: Vec::new(),
            coefficients: Vec::new(),
            accepted_steps: 0,
            rejected_steps: 0,
            trial_solves: 0,
            profile: Profile::default(),
        };
    }

    let mut control = StepController::new(
        integrator::StepPlanner::new(
            source_times,
            stimulus::critical_times(source_times, source_inputs),
            options.max_step,
        ),
        source_times,
        options.initial_step,
        options.reltol,
        options.voltage_abstol,
        options.max_steps,
    );
    let start = control.planner().start();
    let mut predictor = Predictor::new(true);

    let capacity = source_times.len().max(16);
    let mut times = Vec::with_capacity(capacity);
    let mut states = Vec::with_capacity(capacity);
    let mut input_history = Vec::with_capacity(capacity);
    let mut coefficients_history = Vec::with_capacity(capacity);
    let mut current = initial.to_vec();
    let mut input_current = stimulus::inputs_at_time(source_times, source_inputs, start);
    predictor.restart(&current, &input_current);
    let mut current_time = start;
    let mut trial_solves = 0usize;
    let mut profile = Profile::default();
    let evaluator_indices: Vec<usize> = devices
        .iter()
        .map(|device| device.evaluator_index)
        .collect();
    let mut terminal_batch = vec![[0.0; N]; devices.len()];
    let mut evaluation_batch = vec![Evaluation::default(); devices.len()];
    let mut candidate = current.clone();
    // Sparse above the threshold like the fixed-grid path. The factor-once /
    // solve-again pattern this loop needs goes through
    // `LinearSystem::factor_neg_rhs` + `solve_with_factors`, which dispatch on
    // the storage rather than reaching into `jacobian`.
    let mut system = newton_system(circuit, devices);
    let flow = unknown_is_flow(circuit, devices, evaluator);
    let mut pivots = vec![0; circuit.size];

    if !evaluate_devices(
        evaluator,
        devices,
        &evaluator_indices,
        &current,
        &input_current,
        &mut terminal_batch,
        &mut evaluation_batch,
        &mut profile,
        options.newton.profile,
    ) {
        return AdaptiveResult {
            completed: false,
            times,
            states,
            inputs: input_history,
            coefficients: coefficients_history,
            accepted_steps: control.accepted_steps(),
            rejected_steps: control.rejected_steps(),
            trial_solves,
            profile,
        };
    }
    let mut current_charges: Vec<[f64; N]> = evaluation_batch
        .iter()
        .map(|evaluation| evaluation.charges)
        .collect();
    let mut previous2_charges = current_charges.clone();
    let mut previous3_charges = current_charges.clone();
    let Some(mut history_current) = history_for(circuit, &current, &input_current) else {
        return AdaptiveResult {
            completed: false,
            times,
            states,
            inputs: input_history,
            coefficients: coefficients_history,
            accepted_steps: control.accepted_steps(),
            rejected_steps: control.rejected_steps(),
            trial_solves,
            profile,
        };
    };
    let mut history2 = history_current.clone();
    let mut history3 = history_current.clone();
    times.push(start);
    states.push(current.clone());
    input_history.push(input_current.clone());
    coefficients_history.push([0.0; 3]);
    // After each commit `previous2_charges` / `previous3_charges` hold the
    // charges at the two previous accepted samples, which is what the
    // recorded coefficients act on (a restart resets them to the current
    // charges, but the step after a restart is backward Euler, a2 = 0).
    if !recording.is_empty() {
        recording.record(
            &env,
            evaluator,
            &Sample {
                index: 0,
                time: current_time,
                state: &current,
                inputs: &input_current,
                coefficients: [0.0; 3],
                terminals: &terminal_batch,
                evaluations: &evaluation_batch,
                charge1: &current_charges,
                charge2: &current_charges,
            },
        );
    }

    while let Some(step) = control.next_trial(current_time) {
        if !control.has_history() {
            // Startup or post-restart: no BDF history exists, so the
            // charge-defect estimator is undefined and this trial used to be
            // accepted blind at whatever size the restart step happened to be
            // -- right after a clock edge, the stiffest moment of the window.
            // Solve the step once whole and once as two halves and use the
            // Richardson difference as the error estimate. Accepting commits
            // BOTH half solutions as samples, so the very next trial already
            // has two real history points and full charge-defect control: no
            // step of the solve escapes error control any more.
            let endpoint = current_time + step;
            let midpoint = current_time + 0.5 * step;
            let half = 0.5 * step;
            let input_now = stimulus::inputs_at_time(source_times, source_inputs, endpoint);
            let input_mid = stimulus::inputs_at_time(source_times, source_inputs, midpoint);

            trial_solves += 1;
            candidate.clone_from(&current);
            let full_converged = solve_adaptive_candidate(
                circuit,
                devices,
                evaluator,
                &evaluator_indices,
                &mut candidate,
                &current_charges,
                &previous2_charges,
                &input_now,
                integrator::backward_euler_scaled(step),
                &history_current,
                &history2,
                options.newton,
                options.newton_budget(&current),
                &flow,
                &mut terminal_batch,
                &mut evaluation_batch,
                &mut system,
                &mut pivots,
                &mut profile,
            );
            let full_state = candidate.clone();

            let mut mid_state = Vec::new();
            let mut mid_evaluations = Vec::new();
            let mut mid_terminals = Vec::new();
            let mut mid_converged = false;
            if full_converged {
                trial_solves += 1;
                candidate.clone_from(&current);
                mid_converged = solve_adaptive_candidate(
                    circuit,
                    devices,
                    evaluator,
                    &evaluator_indices,
                    &mut candidate,
                    &current_charges,
                    &previous2_charges,
                    &input_mid,
                    integrator::backward_euler_scaled(half),
                    &history_current,
                    &history2,
                    options.newton,
                    options.newton_budget(&current),
                    &flow,
                    &mut terminal_batch,
                    &mut evaluation_batch,
                    &mut system,
                    &mut pivots,
                    &mut profile,
                );
                if mid_converged {
                    mid_state = candidate.clone();
                    mid_evaluations = evaluation_batch.clone();
                    mid_terminals = terminal_batch.clone();
                }
            }
            let mid_history = if mid_converged {
                history_for(circuit, &mid_state, &input_mid)
            } else {
                None
            };
            let mid_charges: Vec<[f64; N]> = mid_evaluations
                .iter()
                .map(|evaluation| evaluation.charges)
                .collect();
            let mut end_converged = false;
            if let Some(mid_history) = mid_history.as_ref() {
                trial_solves += 1;
                candidate.clone_from(&mid_state);
                end_converged = solve_adaptive_candidate(
                    circuit,
                    devices,
                    evaluator,
                    &evaluator_indices,
                    &mut candidate,
                    &mid_charges,
                    &current_charges,
                    &input_now,
                    integrator::gear2_or_be_scaled(half, half),
                    mid_history,
                    &history_current,
                    options.newton,
                    options.newton_budget(&mid_state),
                    &flow,
                    &mut terminal_batch,
                    &mut evaluation_batch,
                    &mut system,
                    &mut pivots,
                    &mut profile,
                );
            }
            if !end_converged {
                control.reject_newton(&mut profile, options.newton.profile);
                continue;
            }
            let Some(end_history) = history_for(circuit, &candidate, &input_now) else {
                break;
            };
            let mid_history = mid_history.expect("mid history exists when the end converged");

            // The halved solution is the accurate one; backward Euler is first
            // order, so its Richardson factor (2^1 - 1) leaves the plain
            // difference as the estimate for the pair.
            let correction: Vec<f64> = candidate
                .iter()
                .zip(&full_state)
                .map(|(half_value, full_value)| half_value - full_value)
                .collect();
            if options.newton.profile {
                profile.lte_estimates += 1;
            }
            let error = control.error_norm(
                &correction,
                &candidate,
                &current,
                circuit.node_count,
                &circuit.lte_excluded,
            );
            if !StepController::within_tolerance(error) {
                control.reject_error(error, &mut profile, options.newton.profile);
                continue;
            }

            // Commit the midpoint sample.
            previous3_charges.clone_from(&previous2_charges);
            predictor.advance(&current, &input_current);
            previous2_charges.clone_from(&current_charges);
            current.clone_from(&mid_state);
            current_charges.clone_from(&mid_charges);
            history3.clone_from(&history2);
            history2.clone_from(&history_current);
            history_current = mid_history;
            input_current = input_mid;
            current_time = midpoint;
            times.push(current_time);
            states.push(current.clone());
            input_history.push(input_current.clone());
            coefficients_history.push(integrator::backward_euler_scaled(half));
            if !recording.is_empty() {
                recording.record(
                    &env,
                    evaluator,
                    &Sample {
                        index: times.len() - 1,
                        time: current_time,
                        state: &current,
                        inputs: &input_current,
                        coefficients: integrator::backward_euler_scaled(half),
                        terminals: &mid_terminals,
                        evaluations: &mid_evaluations,
                        charge1: &previous2_charges,
                        charge2: &previous3_charges,
                    },
                );
            }

            // Commit the endpoint sample.
            previous3_charges.clone_from(&previous2_charges);
            predictor.advance(&current, &input_current);
            previous2_charges.clone_from(&current_charges);
            std::mem::swap(&mut current, &mut candidate);
            for (charges, evaluation) in current_charges.iter_mut().zip(&evaluation_batch) {
                *charges = evaluation.charges;
            }
            history3.clone_from(&history2);
            history2.clone_from(&history_current);
            history_current = end_history;
            input_current = input_now;
            current_time = endpoint;
            times.push(current_time);
            states.push(current.clone());
            input_history.push(input_current.clone());
            coefficients_history.push(integrator::gear2_or_be_scaled(half, half));
            if !recording.is_empty() {
                recording.record(
                    &env,
                    evaluator,
                    &Sample {
                        index: times.len() - 1,
                        time: current_time,
                        state: &current,
                        inputs: &input_current,
                        coefficients: integrator::gear2_or_be_scaled(half, half),
                        terminals: &terminal_batch,
                        evaluations: &evaluation_batch,
                        charge1: &previous2_charges,
                        charge2: &previous3_charges,
                    },
                );
            }

            if control.accept_startup_pair(current_time, half, error) {
                predictor.restart(&current, &input_current);
                previous2_charges.clone_from(&current_charges);
                previous3_charges.clone_from(&current_charges);
                history2.clone_from(&history_current);
                history3.clone_from(&history_current);
            }
            continue;
        }

        let endpoint = current_time + step;
        let input_now = stimulus::inputs_at_time(source_times, source_inputs, endpoint);
        let coefficients = control.coefficients();
        candidate.clone_from(&current);
        if predictor.seed(
            &mut candidate,
            &current,
            &input_now,
            &input_current,
            step,
            control.previous_step(),
            control.previous2_step(),
        ) && options.newton.profile
        {
            profile.gear2_predictor_steps += 1;
        }
        trial_solves += 1;
        let converged = solve_adaptive_candidate(
            circuit,
            devices,
            evaluator,
            &evaluator_indices,
            &mut candidate,
            &current_charges,
            &previous2_charges,
            &input_now,
            coefficients,
            &history_current,
            &history2,
            options.newton,
            options.newton_budget(&current),
            &flow,
            &mut terminal_batch,
            &mut evaluation_batch,
            &mut system,
            &mut pivots,
            &mut profile,
        );
        if !converged {
            control.reject_newton(&mut profile, options.newton.profile);
            continue;
        }
        let Some(candidate_history) = history_for(circuit, &candidate, &input_now) else {
            break;
        };
        // `None` when the history is too short for an estimate: such a trial
        // is accepted and keeps its step.
        let error = control.defect_weights(coefficients).map(|weights| {
            if options.newton.profile {
                profile.lte_estimates += 1;
            }
            let estimate = charge_defect_correction(
                circuit,
                devices,
                &evaluation_batch,
                &current_charges,
                &previous2_charges,
                &previous3_charges,
                &candidate_history,
                &history_current,
                &history2,
                &history3,
                weights,
                &mut system,
                &pivots,
            )
            .then(|| {
                control.error_norm(
                    &system.residual,
                    &candidate,
                    &current,
                    circuit.node_count,
                    &circuit.lte_excluded,
                )
            })
            .filter(|error| error.is_finite());
            if estimate.is_some() && options.newton.profile {
                profile.lte_linear_solves += 1;
            }
            estimate.unwrap_or(f64::INFINITY)
        });
        match error {
            Some(error) if !StepController::within_tolerance(error) => {
                control.reject_error(error, &mut profile, options.newton.profile);
            }
            _ => {
                current_time = endpoint;
                previous3_charges.clone_from(&previous2_charges);
                predictor.advance(&current, &input_current);
                previous2_charges.clone_from(&current_charges);
                std::mem::swap(&mut current, &mut candidate);
                for (charges, evaluation) in current_charges.iter_mut().zip(&evaluation_batch) {
                    *charges = evaluation.charges;
                }
                history3.clone_from(&history2);
                history2.clone_from(&history_current);
                history_current = candidate_history;
                input_current = input_now;
                times.push(current_time);
                states.push(current.clone());
                input_history.push(input_current.clone());
                coefficients_history.push(coefficients);
                if !recording.is_empty() {
                    recording.record(
                        &env,
                        evaluator,
                        &Sample {
                            index: times.len() - 1,
                            time: current_time,
                            state: &current,
                            inputs: &input_current,
                            coefficients,
                            terminals: &terminal_batch,
                            evaluations: &evaluation_batch,
                            charge1: &previous2_charges,
                            charge2: &previous3_charges,
                        },
                    );
                }

                if control.accept(current_time, error) {
                    predictor.restart(&current, &input_current);
                    previous2_charges.clone_from(&current_charges);
                    previous3_charges.clone_from(&current_charges);
                    history2.clone_from(&history_current);
                    history3.clone_from(&history_current);
                }
            }
        }
    }

    AdaptiveResult {
        completed: control.is_done(current_time),
        times,
        states,
        inputs: input_history,
        coefficients: coefficients_history,
        accepted_steps: control.accepted_steps(),
        rejected_steps: control.rejected_steps(),
        trial_solves,
        profile,
    }
}
