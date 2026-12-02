//! Fixed-grid transient: integration coefficients, the one-shot solve (with
//! or without a recording) and the resumable begin/advance driver.

use super::*;

pub(super) fn fixed_grid_step_coefficients(
    times: &[f64],
    sample: usize,
    gear2: bool,
) -> Option<[f64; 3]> {
    if sample == 0 || sample >= times.len() {
        return None;
    }
    let h = times[sample] - times[sample - 1];
    if !h.is_finite() || h <= 0.0 {
        return None;
    }
    if !gear2 || sample < 2 {
        return Some(integrator::backward_euler_scaled(h));
    }
    let h_previous = times[sample - 1] - times[sample - 2];
    if !h_previous.is_finite() || h_previous <= 0.0 {
        return None;
    }
    Some(integrator::gear2_or_be_scaled(h, h_previous))
}

/// Integration coefficients used by every sample of a fixed-grid solve.
///
/// Row zero has no derivative and is `[0, 0, 0]`. Gear2 starts with one
/// backward-Euler step and falls back to backward Euler whenever the new step
/// exceeds twice the previous step.
pub fn fixed_grid_integration_coefficients(times: &[f64], gear2: bool) -> Option<Vec<[f64; 3]>> {
    if times.len() < 2
        || times.iter().any(|value| !value.is_finite())
        || times.windows(2).any(|window| window[1] <= window[0])
    {
        return None;
    }
    let mut coefficients = vec![[0.0; 3]; times.len()];
    for (sample, row) in coefficients.iter_mut().enumerate().skip(1) {
        *row = fixed_grid_step_coefficients(times, sample, gear2)?;
    }
    Some(coefficients)
}

pub fn solve_fixed_grid<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
) -> Result {
    solve_fixed_grid_recording(
        circuit,
        devices,
        evaluator,
        initial,
        times,
        inputs,
        options,
        &RecordSpec::default(),
    )
    .0
}

/// [`solve_fixed_grid`] that hands every accepted sample to the recorders in
/// `spec` (see [`crate::recording`]) and returns them filled, one row per
/// grid sample.
#[allow(clippy::too_many_arguments)]
pub fn solve_fixed_grid_recording<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
    spec: &RecordSpec,
) -> (Result, Recording) {
    let mut recording = Recording::new(spec, circuit, devices, times.len());
    if validate_fixed_grid_input(circuit, devices, initial, times, inputs).is_err()
        || spec.validate(devices.len(), N, inputs.rows()).is_err()
    {
        return (
            Result {
                completed: false,
                states: Vec::new(),
                failures: 0,
                first_failure: Some(0),
                profile: Profile::default(),
            },
            recording,
        );
    }
    let mut profile = Profile::default();
    let mut states = vec![vec![0.0; circuit.size]; times.len()];
    states[0].copy_from_slice(initial);
    let mut workspace = FixedGridWorkspace::new(circuit, devices);
    workspace.recording = std::mem::take(&mut recording);
    let initial_inputs = inputs.sample(0).unwrap_or_default();
    let carry = begin_fixed_grid(
        circuit,
        devices,
        evaluator,
        &mut workspace,
        times[0],
        initial,
        &initial_inputs,
        options,
        &mut profile,
    );
    let (completed, failures, first_failure) = match carry {
        None => (false, 0, Some(0)),
        Some(mut carry) => {
            let completed = advance_fixed_grid(
                circuit,
                devices,
                evaluator,
                &mut workspace,
                &mut states,
                times,
                inputs,
                options,
                1..times.len(),
                &mut carry,
                &mut profile,
            );
            (completed, carry.failures, carry.first_failure)
        }
    };
    let mut recording = std::mem::take(&mut workspace.recording);
    recording.finish(times.len());
    (
        Result {
            completed,
            states,
            failures,
            first_failure,
            profile,
        },
        recording,
    )
}

/// The integrator state a fixed-grid step reads beyond `times`, `inputs`, and
/// the two previous entries of `states`.
///
/// A step needs the two-step device charge history, the converged streak that
/// gates the Gear2 predictor, and the running failure bookkeeping; everything
/// else it derives from the grid and the two previous states. Capturing it
/// explicitly lets a driver stop on a grid point, rewrite the *future* of the
/// stimulus, and resume with a trajectory identical to solving the whole grid
/// against the new stimulus in one pass. The SAR conversion loop does exactly
/// that between bit decisions.
#[derive(Clone, Debug)]
pub struct FixedGridCarry<const N: usize> {
    charge1: Vec<[f64; N]>,
    charge2: Vec<[f64; N]>,
    converged_streak: usize,
    failures: usize,
    first_failure: Option<usize>,
}

impl<const N: usize> FixedGridCarry<N> {
    /// Steps that exhausted their Newton budget so far.
    pub fn failures(&self) -> usize {
        self.failures
    }

    /// Grid index of the first such step, if any.
    pub fn first_failure(&self) -> Option<usize> {
        self.first_failure
    }
}

/// Per-transient scratch reused by every step of a fixed-grid solve.
pub struct FixedGridWorkspace<const N: usize> {
    evaluator_indices: Vec<usize>,
    terminal_batch: Vec<[f64; N]>,
    evaluation_batch: Vec<Evaluation<N>>,
    system: LinearSystem,
    state: Vec<f64>,
    input_now: Vec<f64>,
    input_previous: Vec<f64>,
    input_previous2: Vec<f64>,
    history: HistoryTerms,
    history2: HistoryTerms,
    /// Every accepted sample is handed to these recorders; see
    /// [`crate::recording`]. Empty by default.
    pub recording: Recording,
}

impl<const N: usize> FixedGridWorkspace<N> {
    pub fn new(circuit: &CircuitProblem, devices: &[Device<N>]) -> Self {
        Self {
            evaluator_indices: devices
                .iter()
                .map(|device| device.evaluator_index)
                .collect(),
            terminal_batch: vec![[0.0; N]; devices.len()],
            evaluation_batch: vec![Evaluation::default(); devices.len()],
            system: newton_system(circuit, devices),
            state: vec![0.0; circuit.size],
            input_now: Vec::new(),
            input_previous: Vec::new(),
            input_previous2: Vec::new(),
            history: HistoryTerms::new(circuit),
            history2: HistoryTerms::new(circuit),
            recording: Recording::default(),
        }
    }
}

/// Evaluate the initial point and seed the charge history (grid sample 0).
///
/// Returns `None` when the compact model rejects that point, which is the
/// `first_failure: Some(0)` outcome of a whole-grid solve.
#[allow(clippy::too_many_arguments)]
pub fn begin_fixed_grid<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace<N>,
    start_time: f64,
    initial: &[f64],
    initial_inputs: &[f64],
    options: Options,
    profile: &mut Profile,
) -> Option<FixedGridCarry<N>> {
    workspace.state.clear();
    workspace.state.extend_from_slice(initial);
    if !evaluate_devices(
        evaluator,
        devices,
        &workspace.evaluator_indices,
        &workspace.state,
        initial_inputs,
        &mut workspace.terminal_batch,
        &mut workspace.evaluation_batch,
        profile,
        options.profile,
    ) {
        if options.profile {
            profile.failed_steps.push(0);
        }
        return None;
    }
    let mut carry = FixedGridCarry {
        charge1: vec![[0.0; N]; devices.len()],
        charge2: vec![[0.0; N]; devices.len()],
        converged_streak: 1,
        failures: 0,
        first_failure: None,
    };
    for (position, evaluation) in workspace.evaluation_batch.iter().copied().enumerate() {
        carry.charge1[position] = evaluation.charges;
        carry.charge2[position] = evaluation.charges;
    }
    if !workspace.recording.is_empty() {
        workspace.recording.record(
            &RecordEnv {
                circuit,
                devices,
                gmin: options.gmin,
            },
            evaluator,
            &Sample {
                index: 0,
                time: start_time,
                state: &workspace.state,
                inputs: initial_inputs,
                coefficients: [0.0; 3],
                terminals: &workspace.terminal_batch,
                evaluations: &workspace.evaluation_batch,
                charge1: &carry.charge1,
                charge2: &carry.charge2,
            },
        );
    }
    Some(carry)
}

/// Re-evaluate the devices at an accepted state, restoring what the compact
/// model remembers between calls.
///
/// `eval_vp` is not a pure function of its terminal voltages: a BSIM instance
/// keeps the internal drain/source node solution as the next call's warm start
/// and the `state0` voltages the next load limits against. A whole-grid solve
/// leaves that memory holding the last accepted step, so a driver that solves
/// past a grid point and then resumes from it must put the model back where a
/// solve stopping at that point would have left it — otherwise the next step
/// starts from a different warm start and lands a ULP away.
pub fn resync_evaluator<const N: usize, E: Evaluator<N>>(
    devices: &[Device<N>],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace<N>,
    state: &[f64],
    inputs: &[f64],
    options: Options,
    profile: &mut Profile,
) -> bool {
    evaluate_devices(
        evaluator,
        devices,
        &workspace.evaluator_indices,
        state,
        inputs,
        &mut workspace.terminal_batch,
        &mut workspace.evaluation_batch,
        profile,
        options.profile,
    )
}

/// Advance the grid samples in `samples`, resuming from `carry`.
///
/// `states[samples.start - 1]` and, for a BDF2 step, `states[samples.start - 2]`
/// must already hold the trajectory `carry` was captured at. Returns whether
/// every step completed; `carry` carries the failure bookkeeping either way.
#[allow(clippy::too_many_arguments)]
pub fn advance_fixed_grid<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace<N>,
    states: &mut [Vec<f64>],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
    samples: core::ops::Range<usize>,
    carry: &mut FixedGridCarry<N>,
    profile: &mut Profile,
) -> bool {
    let FixedGridWorkspace {
        evaluator_indices,
        terminal_batch,
        evaluation_batch,
        system,
        state,
        input_now,
        input_previous,
        input_previous2,
        history,
        history2,
        recording,
    } = workspace;
    let FixedGridCarry {
        charge1,
        charge2,
        converged_streak,
        failures,
        first_failure,
    } = carry;
    let predictor = Predictor::new(options.gear2);
    let flow = unknown_is_flow(circuit, devices, evaluator);

    for sample in samples {
        let h = times[sample] - times[sample - 1];
        let Some(coefficients) = fixed_grid_step_coefficients(times, sample, options.gear2) else {
            if options.profile {
                profile.failed_steps.push(sample);
            }
            *first_failure = Some(sample);
            return false;
        };
        if !inputs.sample_into(sample, input_now) || !inputs.sample_into(sample - 1, input_previous)
        {
            if options.profile {
                profile.failed_steps.push(sample);
            }
            *first_failure = Some(sample);
            return false;
        }
        let history2_state = if sample >= 2 {
            if !inputs.sample_into(sample - 2, input_previous2) {
                if options.profile {
                    profile.failed_steps.push(sample);
                }
                *first_failure = Some(sample);
                return false;
            }
            &states[sample - 2]
        } else {
            input_previous2.clone_from(input_previous);
            &states[sample - 1]
        };
        if !fill_history_terms(circuit, &states[sample - 1], input_previous, history)
            || !fill_history_terms(circuit, history2_state, input_previous2, history2)
        {
            if options.profile {
                profile.failed_steps.push(sample);
            }
            *first_failure = Some(sample);
            return false;
        };
        state.clone_from(&states[sample - 1]);
        // The grid's own states array is the predictor's history, so a SAR
        // stop/rewrite/resume sees exactly what a single pass would.
        if sample >= 2
            && *converged_streak >= 2
            && predictor.seed_linear(
                state,
                &states[sample - 1],
                &states[sample - 2],
                input_now,
                input_previous,
                input_previous2,
                h,
                times[sample - 1] - times[sample - 2],
            )
            && options.profile
        {
            profile.gear2_predictor_steps += 1;
        }
        let mut converged = false;
        for _iteration in 0..options.max_iterations {
            if options.profile {
                profile.newton_iterations += 1;
            }
            system.clear();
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
            if evaluated {
                for (position, (device, evaluation)) in devices
                    .iter()
                    .copied()
                    .zip(evaluation_batch.iter().copied())
                    .enumerate()
                {
                    for terminal_row in 0..N {
                        let Some(row) = device.rows[terminal_row] else {
                            continue;
                        };
                        let current = evaluation.currents[terminal_row]
                            + coefficients[0] * evaluation.charges[terminal_row]
                            + coefficients[1] * charge1[position][terminal_row]
                            + coefficients[2] * charge2[position][terminal_row];
                        system.residual[row] += current;
                        for (terminal_col, column) in device.rows.iter().enumerate() {
                            let Some(column) = *column else {
                                continue;
                            };
                            system.add_jacobian(
                                row,
                                column,
                                evaluation.conductance[terminal_row][terminal_col]
                                    + coefficients[0]
                                        * evaluation.capacitance[terminal_row][terminal_col],
                            );
                        }
                    }
                }
            }
            let stamped = evaluated
                && stamp_linear_elements(
                    circuit,
                    state,
                    input_now,
                    coefficients,
                    history,
                    history2,
                    options.gmin,
                    system,
                );
            if !stamped || !system.solve_neg_rhs(DC_PIVOT_TOLERANCE) {
                break;
            }
            let mut peak = 0.0f64;
            // Potentials only, as in `solve_adaptive_candidate`.
            let mut finite = true;
            for (value, &is_flow) in system.residual[..circuit.node_count].iter().zip(&flow) {
                if !value.is_finite() {
                    finite = false;
                    break;
                }
                if !is_flow {
                    peak = peak.max(value.abs());
                }
            }
            if !finite {
                break;
            }
            if peak <= options.voltage_tolerance {
                converged = true;
                break;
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
        if !converged {
            *failures += 1;
            first_failure.get_or_insert(sample);
            *converged_streak = 0;
            if options.profile {
                profile.failed_steps.push(sample);
            }
        } else {
            *converged_streak = converged_streak.saturating_add(1);
        }
        states[sample].copy_from_slice(state);
        // A converged Newton round does not apply its already-sub-tolerance
        // correction, so evaluation_batch is exactly the accepted-state I/G/Q/C.
        // Failed rounds may have updated state after their last evaluation and
        // must refresh before recording history.
        if !converged
            && !evaluate_devices(
                evaluator,
                devices,
                evaluator_indices,
                state,
                input_now,
                terminal_batch,
                evaluation_batch,
                profile,
                options.profile,
            )
        {
            if options.profile && profile.failed_steps.last().copied() != Some(sample) {
                profile.failed_steps.push(sample);
            }
            *first_failure = Some(sample);
            return false;
        }
        if !recording.is_empty() {
            recording.record(
                &RecordEnv {
                    circuit,
                    devices,
                    gmin: options.gmin,
                },
                evaluator,
                &Sample {
                    index: sample,
                    time: times[sample],
                    state,
                    inputs: input_now,
                    coefficients,
                    terminals: terminal_batch,
                    evaluations: evaluation_batch,
                    charge1,
                    charge2,
                },
            );
        }
        for (position, evaluation) in evaluation_batch.iter().copied().enumerate() {
            charge2[position] = charge1[position];
            charge1[position] = evaluation.charges;
        }
    }
    true
}
