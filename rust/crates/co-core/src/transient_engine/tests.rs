use super::*;

fn linear_evaluation(terminals: [f64; 4]) -> Evaluation<4> {
    let current = terminals[0] - terminals[2];
    let mut conductance = [[0.0; 4]; 4];
    conductance[0][0] = 1.0;
    conductance[0][2] = -1.0;
    conductance[2][0] = -1.0;
    conductance[2][2] = 1.0;
    Evaluation {
        currents: [current, 0.0, -current, 0.0],
        conductance,
        ..Evaluation::default()
    }
}

struct LinearEvaluator;

impl Evaluator<4> for LinearEvaluator {
    fn evaluate(&mut self, _index: usize, terminals: [f64; 4]) -> Option<Evaluation<4>> {
        Some(linear_evaluation(terminals))
    }
}

/// An evaluator with memory, standing in for what a BSIM instance keeps
/// between calls: the internal-node warm start and the `state0` voltages the
/// next load limits against. Its answer depends on the previous call, so a
/// driver that solves past a grid point and then resumes from it has to put
/// that memory back.
struct WarmStartEvaluator {
    last: f64,
}

impl Evaluator<4> for WarmStartEvaluator {
    fn evaluate(&mut self, _index: usize, terminals: [f64; 4]) -> Option<Evaluation<4>> {
        let mut evaluation = linear_evaluation(terminals);
        evaluation.currents[0] += 1e-3 * self.last;
        evaluation.currents[2] -= 1e-3 * self.last;
        self.last = terminals[0];
        Some(evaluation)
    }
}

struct BatchOnlyEvaluator {
    calls: usize,
}

impl Evaluator<4> for BatchOnlyEvaluator {
    fn evaluate(&mut self, _index: usize, _terminals: [f64; 4]) -> Option<Evaluation<4>> {
        panic!("fixed-grid transient fell back to scalar device evaluation")
    }

    fn evaluate_batch(
        &mut self,
        indices: &[usize],
        terminals: &[[f64; 4]],
        evaluations: &mut [Evaluation<4>],
    ) -> BatchStatus {
        assert_eq!(indices.len(), terminals.len());
        assert_eq!(indices.len(), evaluations.len());
        self.calls += 1;
        for (&terminal, output) in terminals.iter().zip(evaluations) {
            *output = linear_evaluation(terminal);
        }
        BatchStatus {
            completed: true,
            attempted: terminals.len(),
        }
    }
}

fn linear_problem() -> (CircuitProblem, Vec<Device<4>>) {
    let circuit = CircuitProblem {
        node_count: 1,
        size: 1,
        resistors: Vec::new(),
        capacitors: Vec::new(),
        current_sources: Vec::new(),
        dynamic_current_sources: Vec::new(),
        vccs: Vec::new(),
        voltage_sources: Vec::new(),
        vcvs: Vec::new(),
        cccs: Vec::new(),
        ccvs: Vec::new(),
        lte_excluded: Vec::new(),
    };
    let rail = Term {
        kind: 2,
        reference: 0,
        value: 0.0,
    };
    let devices = vec![Device {
        terms: [
            Term {
                kind: 0,
                reference: 0,
                value: 0.0,
            },
            rail,
            rail,
            rail,
        ],
        rows: [Some(0), None, None, None],
        evaluator_index: 0,
    }];
    (circuit, devices)
}

/// A 1 nA source into 1 GOhm. The old test compared the KCL residual
/// (amperes) with a voltage tolerance, so 1e-9 A at 0 V passed as
/// converged; the residual must meet `iabstol` and the update `vabstol`.
#[test]
fn dc_converges_a_high_impedance_node_by_its_own_units() {
    let mut circuit = rc_problem();
    circuit.resistors[0].conductance = 1e-9;
    circuit.current_sources[0].value = 1e-9;
    let options = DcOptions {
        max_iterations: 20,
        reltol: DcOptions::SPECTRE_RELTOL,
        vabstol: DcOptions::SPECTRE_VABSTOL,
        iabstol: DcOptions::SPECTRE_IABSTOL,
        step_limit: 10.0,
        gmin: 0.0,
    };
    let devices: [Device<4>; 0] = [];
    let result = solve_dc(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[0.0],
        &[],
        options,
    );
    assert!(result.converged);
    assert!((result.state[0] - 1.0).abs() < 1e-12, "{}", result.state[0]);
    // One step to the root, one more to see the update vanish.
    assert_eq!(result.iterations, 2);

    // A step cut by `step_limit` is never the accepted update.
    let limited = solve_dc(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[0.0],
        &[],
        DcOptions {
            step_limit: 0.4,
            ..options
        },
    );
    assert!(limited.converged);
    assert!((limited.state[0] - 1.0).abs() < 1e-12);
    assert_eq!(limited.iterations, 4);

    // Invalid tolerances are refused rather than read as "never converge".
    let refused = solve_dc(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[0.0],
        &[],
        DcOptions {
            iabstol: 0.0,
            ..options
        },
    );
    assert!(!refused.converged && refused.iterations == 0);
}

/// Source stepping needs no starting point: it ramps the 1 mA source
/// from zero into the 1 kOhm load. Newton from a good start wins first.
#[test]
fn dc_homotopy_ramps_sources_and_prefers_newton() {
    let circuit = rc_problem();
    let options = DcOptions {
        max_iterations: 20,
        reltol: DcOptions::SPECTRE_RELTOL,
        vabstol: DcOptions::SPECTRE_VABSTOL,
        iabstol: DcOptions::SPECTRE_IABSTOL,
        step_limit: 10.0,
        gmin: 0.0,
    };
    let homotopy = Homotopy {
        gmin_stepping: true,
        source_stepping: true,
    };
    let devices: [Device<4>; 0] = [];
    let ramped = solve_dc_homotopy(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[],
        &[],
        options,
        homotopy,
    )
    .unwrap();
    assert_eq!(ramped.method, DcMethod::SourceStepping);
    assert_eq!(ramped.start, None);
    assert!((ramped.result.state[0] - 1.0).abs() < 1e-12);

    let direct = solve_dc_homotopy(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[vec![0.0]],
        &[],
        options,
        homotopy,
    )
    .unwrap();
    assert_eq!(direct.method, DcMethod::Newton);
    assert_eq!(direct.start, Some(0));

    // Without source stepping and no start there is nothing to try.
    assert!(
        solve_dc_homotopy(
            &circuit,
            &devices,
            &mut LinearEvaluator,
            &[],
            &[],
            options,
            Homotopy {
                source_stepping: false,
                ..homotopy
            },
        )
        .is_none()
    );
}

fn rc_problem() -> CircuitProblem {
    use crate::transient::{Capacitor, CurrentSource, Resistor};

    let node = Term {
        kind: 0,
        reference: 0,
        value: 0.0,
    };
    let ground = Term {
        kind: 2,
        reference: 0,
        value: 0.0,
    };
    CircuitProblem {
        node_count: 1,
        size: 1,
        resistors: vec![Resistor {
            a: node,
            b: ground,
            ai: Some(0),
            bi: None,
            conductance: 1e-3,
        }],
        capacitors: vec![Capacitor {
            a: node,
            b: ground,
            ai: Some(0),
            bi: None,
            capacitance: 1e-9,
        }],
        current_sources: vec![CurrentSource {
            pi: None,
            qi: Some(0),
            value: 1e-3,
        }],
        dynamic_current_sources: Vec::new(),
        vccs: Vec::new(),
        voltage_sources: Vec::new(),
        vcvs: Vec::new(),
        cccs: Vec::new(),
        ccvs: Vec::new(),
        lte_excluded: Vec::new(),
    }
}

fn solve_adaptive_rc(reltol: f64, voltage_abstol: f64) -> AdaptiveResult {
    let circuit = rc_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    solve_adaptive_gear2(
        &circuit,
        &[],
        &mut LinearEvaluator,
        &[0.0],
        &[0.0, 5e-6],
        waveforms,
        AdaptiveOptions {
            newton: Options {
                gear2: true,
                max_iterations: 4,
                voltage_tolerance: 1e-12,
                step_limit: 10.0,
                gmin: 0.0,
                profile: true,
            },
            max_step: 1e-6,
            reltol,
            voltage_abstol,
            current_abstol: 1e-12,
            max_steps: 10_000,
            initial_step: 1e-9,
            newton_error_fraction: 0.0,
        },
    )
}

/// Startup and post-restart trials used to be accepted blind (no BDF
/// history means no charge-defect estimate). The Richardson double-half
/// trial must reject an oversized startup step instead of committing it.
#[test]
fn an_oversized_startup_step_is_rejected_not_accepted_blind() {
    let circuit = rc_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    let result = solve_adaptive_gear2(
        &circuit,
        &[],
        &mut LinearEvaluator,
        &[0.0],
        &[0.0, 5e-6],
        waveforms,
        AdaptiveOptions {
            newton: Options {
                gear2: true,
                max_iterations: 8,
                voltage_tolerance: 1e-12,
                step_limit: 10.0,
                gmin: 0.0,
                profile: true,
            },
            max_step: -1.0,
            reltol: 1e-4,
            voltage_abstol: 1e-6,
            current_abstol: 1e-12,
            max_steps: 100_000,
            // Five RC time constants in one bite: accurate only to ~10%,
            // far outside reltol, so an error-controlled start must refuse.
            initial_step: 5e-6,
            newton_error_fraction: 0.0,
        },
    );
    assert!(result.completed);
    assert!(
        result.rejected_steps > 0,
        "oversized startup step was accepted blind"
    );
    let first_step = result.times[1] - result.times[0];
    assert!(
        first_step < 4.1e-6,
        "first accepted step {first_step:e} was never shrunk"
    );
}

fn options(max_iterations: usize, profile: bool) -> Options {
    Options {
        gear2: false,
        max_iterations,
        voltage_tolerance: 1e-12,
        step_limit: 10.0,
        gmin: 0.0,
        profile,
    }
}

/// Splitting a fixed grid at an interior point and resuming from the carry
/// must reproduce the whole-grid trajectory bit for bit — the invariant the
/// SAR conversion loop relies on to continue between bit decisions instead
/// of replaying the grid.
#[test]
fn resumed_fixed_grid_matches_the_whole_grid_bit_for_bit() {
    let (circuit, devices) = linear_problem();
    let times: Vec<f64> = (0..9).map(|k| 0.1 * k as f64).collect();
    // Uneven inputs so BDF2, the predictor and the charge history all matter.
    let rows: Vec<f64> = (0..times.len())
        .map(|k| 0.3 + 0.11 * (k as f64) - 0.02 * (k * k) as f64)
        .collect();
    let waveforms = Waveforms::new(&rows, 1, times.len()).unwrap();
    let mut settings = options(8, false);
    settings.gear2 = true;

    let whole = solve_fixed_grid(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &times,
        waveforms,
        settings,
    );
    assert!(whole.completed);

    for split in 1..times.len() {
        let mut states = vec![vec![0.0; circuit.size]; times.len()];
        states[0].copy_from_slice(&[1.0]);
        let mut workspace = FixedGridWorkspace::new(&circuit, &devices);
        let mut profile = Profile::default();
        let initial_inputs = waveforms.sample(0).unwrap();
        let mut carry = begin_fixed_grid(
            &circuit,
            &devices,
            &mut LinearEvaluator,
            &mut workspace,
            times[0],
            &[1.0],
            &initial_inputs,
            settings,
            &mut profile,
        )
        .unwrap();
        for range in [1..split, split..times.len()] {
            if range.is_empty() {
                continue;
            }
            assert!(advance_fixed_grid(
                &circuit,
                &devices,
                &mut LinearEvaluator,
                &mut workspace,
                &mut states,
                &times,
                waveforms,
                settings,
                range,
                &mut carry,
                &mut profile,
            ));
        }
        assert_eq!(states, whole.states, "split at {split} drifted");
        assert_eq!(carry.failures(), whole.failures);
    }
}

/// Recorders key rows by sample index, so a driver that solves past a
/// point, rolls the carry back and re-solves (the SAR continuation) ends
/// with exactly the record of one uninterrupted pass.
#[test]
fn recording_survives_rollback_and_resolve() {
    let (circuit, devices) = linear_problem();
    let times: Vec<f64> = (0..9).map(|k| 0.1 * k as f64).collect();
    let rows: Vec<f64> = (0..times.len())
        .map(|k| 0.3 + 0.11 * (k as f64) - 0.02 * (k * k) as f64)
        .collect();
    let waveforms = Waveforms::new(&rows, 1, times.len()).unwrap();
    let mut settings = options(8, false);
    settings.gear2 = true;
    let spec = RecordSpec {
        device_history: true,
        terminal_sinks: Some((2, vec![(0, 0, 0, -1.0), (0, 2, 1, 0.5)])),
        linearization: Some(LinearizationSpec {
            noise_frequency: None,
            inputs: vec![0],
        }),
    };
    let (whole, reference) = solve_fixed_grid_recording(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &times,
        waveforms,
        settings,
        &spec,
    );
    assert!(whole.completed);

    let mut states = vec![vec![0.0; circuit.size]; times.len()];
    states[0].copy_from_slice(&[1.0]);
    let mut workspace = FixedGridWorkspace::new(&circuit, &devices);
    workspace.recording = Recording::new(&spec, &circuit, &devices, times.len());
    let mut profile = Profile::default();
    let initial_inputs = waveforms.sample(0).unwrap();
    let mut carry = begin_fixed_grid(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &mut workspace,
        times[0],
        &[1.0],
        &initial_inputs,
        settings,
        &mut profile,
    )
    .unwrap();
    for (range, rollback) in [(1..4, false), (4..7, true), (4..times.len(), false)] {
        let saved = carry.clone();
        assert!(advance_fixed_grid(
            &circuit,
            &devices,
            &mut LinearEvaluator,
            &mut workspace,
            &mut states,
            &times,
            waveforms,
            settings,
            range,
            &mut carry,
            &mut profile
        ));
        if rollback {
            carry = saved;
        }
    }
    let mut recording = std::mem::take(&mut workspace.recording);
    recording.finish(times.len());
    let (a, b) = (
        recording.device_history.unwrap(),
        reference.device_history.unwrap(),
    );
    assert_eq!(a.currents, b.currents);
    assert_eq!(a.charges, b.charges);
    assert_eq!(
        recording.terminal_sinks.unwrap().values,
        reference.terminal_sinks.unwrap().values
    );
    let (la, lb) = (
        recording.linearization.unwrap(),
        reference.linearization.unwrap(),
    );
    assert_eq!(la.conductance.values, lb.conductance.values);
    assert_eq!(la.capacitance.values, lb.capacitance.values);
    assert_eq!(la.input_conductance.values, lb.input_conductance.values);
}

/// The SAR loop solves a couple of steps past its resume point to bracket
/// the comparator read, then rolls back and re-solves them against the
/// updated stimulus. Rolling back the host carry is not enough: those extra
/// evaluations also moved the compact model's own memory, and the next step
/// reads it. `resync_evaluator` puts it back.
#[test]
fn resuming_after_bracket_steps_requires_an_evaluator_resync() {
    let (circuit, devices) = linear_problem();
    let times: Vec<f64> = (0..9).map(|k| 0.1 * k as f64).collect();
    let rows: Vec<f64> = (0..times.len())
        .map(|k| 0.3 + 0.11 * (k as f64) - 0.02 * (k * k) as f64)
        .collect();
    let waveforms = Waveforms::new(&rows, 1, times.len()).unwrap();
    let mut settings = options(8, false);
    settings.gear2 = true;
    let split = 4usize;

    let whole = solve_fixed_grid(
        &circuit,
        &devices,
        &mut WarmStartEvaluator { last: 0.0 },
        &[1.0],
        &times,
        waveforms,
        settings,
    );
    assert!(whole.completed);

    let resumed = |resync: bool| {
        let mut evaluator = WarmStartEvaluator { last: 0.0 };
        let mut states = vec![vec![0.0; circuit.size]; times.len()];
        states[0].copy_from_slice(&[1.0]);
        let mut workspace = FixedGridWorkspace::new(&circuit, &devices);
        let mut profile = Profile::default();
        let initial_inputs = waveforms.sample(0).unwrap();
        let mut carry = begin_fixed_grid(
            &circuit,
            &devices,
            &mut evaluator,
            &mut workspace,
            times[0],
            &[1.0],
            &initial_inputs,
            settings,
            &mut profile,
        )
        .unwrap();
        let advance = |evaluator: &mut WarmStartEvaluator,
                       workspace: &mut FixedGridWorkspace<4>,
                       states: &mut Vec<Vec<f64>>,
                       carry: &mut FixedGridCarry<4>,
                       profile: &mut Profile,
                       range: core::ops::Range<usize>| {
            assert!(advance_fixed_grid(
                &circuit, &devices, evaluator, workspace, states, &times, waveforms, settings,
                range, carry, profile,
            ));
        };
        advance(
            &mut evaluator,
            &mut workspace,
            &mut states,
            &mut carry,
            &mut profile,
            1..split,
        );
        let resume_carry = carry.clone();
        // Bracket the read, then discard those steps.
        advance(
            &mut evaluator,
            &mut workspace,
            &mut states,
            &mut carry,
            &mut profile,
            split..split + 1,
        );
        carry = resume_carry;
        if resync {
            let inputs_at_resume = waveforms.sample(split - 1).unwrap();
            assert!(resync_evaluator(
                &devices,
                &mut evaluator,
                &mut workspace,
                &states[split - 1],
                &inputs_at_resume,
                settings,
                &mut profile,
            ));
        }
        advance(
            &mut evaluator,
            &mut workspace,
            &mut states,
            &mut carry,
            &mut profile,
            split..times.len(),
        );
        states
    };

    assert_eq!(
        resumed(true),
        whole.states,
        "resync did not restore the model"
    );
    assert_ne!(
        resumed(false),
        whole.states,
        "the stand-in evaluator has no memory, so this test proves nothing"
    );
}

/// Merging an input's event times into a requested grid can leave two
/// samples a few ULP apart when an event all but coincides with a grid
/// point. Such a gap is not a step the solver could take, so it must not
/// set the adaptive startup step -- doing so drove the step below
/// `min_step`, and the loop then broke before its first trial and reported
/// a failure at t=0 with nothing solved.
#[test]
fn a_degenerate_source_interval_does_not_stall_the_adaptive_start() {
    let circuit = rc_problem();
    let devices: Vec<Device<4>> = Vec::new();
    // 2e-11 appears twice, one ULP apart, exactly as the TSMC28 MDAC deck's
    // clock edge does against its own uniform sample there.
    let edge = 2e-11f64;
    let mut times = vec![0.0, edge, f64::from_bits(edge.to_bits() + 1)];
    times.extend((1..=40).map(|k| k as f64 * 2.5e-10));
    let gap = times[2] - times[1];
    assert!(
        gap > 0.0 && gap < 1e-25,
        "expected a degenerate gap, got {gap:e}"
    );
    let waveforms = Waveforms::new(&[], 0, times.len()).unwrap();
    let mut newton = options(30, false);
    newton.gear2 = true;
    let result = solve_adaptive_gear2(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[0.0],
        &times,
        waveforms,
        AdaptiveOptions {
            newton,
            max_step: -1.0,
            reltol: 1e-4,
            voltage_abstol: 1e-6,
            current_abstol: 1e-12,
            max_steps: 200_000,
            initial_step: -1.0,
            newton_error_fraction: 0.0,
        },
    );

    assert!(
        result.completed,
        "adaptive solve stalled on the degenerate gap"
    );
    assert!(result.accepted_steps > 0, "no step was ever accepted");
    assert_eq!(result.times.first().copied(), Some(0.0));
    let reached = result.times.last().copied().unwrap_or(0.0);
    assert!(
        (reached - times[times.len() - 1]).abs() <= 1e-18,
        "stopped early at {reached:e}"
    );
}

#[test]
fn fixed_grid_profile_counts_newton_and_device_evaluations() {
    let (circuit, devices) = linear_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    let result = solve_fixed_grid(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &[0.0, 1.0],
        waveforms,
        options(4, true),
    );

    assert!(result.completed);
    assert_eq!(result.failures, 0);
    assert_eq!(result.profile.newton_iterations, 2);
    assert_eq!(result.profile.device_evaluations, 3);
    assert_eq!(result.profile.device_batches, 3);
    assert!(result.profile.failed_steps.is_empty());
}

#[test]
fn fixed_grid_coefficients_fall_back_to_be_after_large_step_growth() {
    let times = [0.0, 1.0, 3.0, 8.0, 9.0];
    let coefficients = fixed_grid_integration_coefficients(&times, true).unwrap();

    assert_eq!(coefficients[0], [0.0; 3]);
    assert_eq!(coefficients[1], [1.0, -1.0, 0.0]);
    // h/h_previous == 2 stays on variable-step BDF2.
    assert_eq!(coefficients[2], [5.0 / 6.0, -1.5, 2.0 / 3.0]);
    // h/h_previous == 2.5 falls back to backward Euler.
    assert_eq!(coefficients[3], [0.2, -0.2, 0.0]);
    // Shrinking the step resumes Gear2.
    assert_eq!(coefficients[4], [7.0 / 6.0, -6.0 / 5.0, 1.0 / 30.0]);

    let backward_euler = fixed_grid_integration_coefficients(&times, false).unwrap();
    assert_eq!(backward_euler[2], [0.5, -0.5, 0.0]);
    assert_eq!(backward_euler[3], [0.2, -0.2, 0.0]);
}

#[test]
fn fixed_grid_uses_one_batch_call_per_newton_or_history_evaluation() {
    let (circuit, devices) = linear_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    let mut evaluator = BatchOnlyEvaluator { calls: 0 };
    let solve_options = options(4, true);
    let (result, recording) = solve_fixed_grid_recording(
        &circuit,
        &devices,
        &mut evaluator,
        &[1.0],
        &[0.0, 1.0],
        waveforms,
        solve_options,
        &RecordSpec {
            device_history: true,
            ..RecordSpec::default()
        },
    );

    assert!(result.completed);
    assert_eq!(evaluator.calls, 3);
    assert_eq!(result.profile.device_batches, evaluator.calls);
    assert_eq!(result.profile.device_evaluations, evaluator.calls);
    assert_eq!(
        recording.device_history.unwrap().currents,
        vec![1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn fixed_grid_profile_records_failed_step_and_respects_disable() {
    let (circuit, devices) = linear_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    let failed = solve_fixed_grid(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &[0.0, 1.0],
        waveforms,
        options(1, true),
    );
    assert_eq!(failed.failures, 1);
    assert_eq!(failed.profile.newton_iterations, 1);
    assert_eq!(failed.profile.device_evaluations, 3);
    assert_eq!(failed.profile.device_batches, 3);
    assert_eq!(failed.profile.failed_steps, vec![1]);

    let disabled = solve_fixed_grid(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &[0.0, 1.0],
        waveforms,
        options(4, false),
    );
    assert_eq!(disabled.profile.newton_iterations, 0);
    assert_eq!(disabled.profile.device_evaluations, 0);
    assert_eq!(disabled.profile.device_batches, 0);
    assert!(disabled.profile.failed_steps.is_empty());
}

#[test]
fn newton_budget_scales_each_node_by_its_own_step_tolerance() {
    // reltol 1e-5, vabstol 1e-7: a rail node's budget is 9.1e-6 while a
    // node at zero keeps 1e-7, so the same absolute update is negligible on
    // one and dominant on the other.
    let previous = [0.9, 0.0];
    let budget = NewtonBudget {
        fraction: 0.1,
        reltol: 1e-5,
        voltage_abstol: 1e-7,
        previous_state: &previous,
    };
    let state = [0.9, 0.0];

    // 1e-6 V is 0.11 of the rail node's budget and 10 of the zero node's.
    let peak = budget
        .peak_normalized(&[1e-6, 0.0], &state, 2, &[false, false])
        .expect("finite");
    assert!((peak - 1e-6 / 9.1e-6).abs() < 1e-9, "{peak}");
    assert!(peak > budget.fraction, "rail node is not yet converged");
    let peak = budget
        .peak_normalized(&[0.0, 1e-6], &state, 2, &[false, false])
        .expect("finite");
    assert!((peak - 10.0).abs() < 1e-9, "{peak}");

    // The old absolute criterion stopped both nodes at the same 3e-8 V.
    // That is 0.0033 of the rail node's budget -- 30x past where this
    // criterion stops -- but 0.3 of the zero node's, which is 3x looser
    // than this criterion allows. The weighted rule is not uniformly
    // cheaper: it moves effort to the node that still needs it.
    let rail_only = budget
        .peak_normalized(&[3e-8, 0.0], &state, 2, &[false, false])
        .expect("finite");
    assert!(
        rail_only < budget.fraction,
        "rail node converged: {rail_only}"
    );
    let zero_only = budget
        .peak_normalized(&[0.0, 3e-8], &state, 2, &[false, false])
        .expect("finite");
    assert!(
        zero_only > budget.fraction,
        "zero node not yet: {zero_only}"
    );

    // A non-finite update is reported, never silently accepted.
    assert!(
        budget
            .peak_normalized(&[f64::NAN, 0.0], &state, 2, &[false, false])
            .is_none()
    );
}

#[test]
fn zero_newton_error_fraction_keeps_the_absolute_criterion() {
    let previous = [0.0];
    let mut options = AdaptiveOptions {
        newton: Options {
            gear2: true,
            max_iterations: 4,
            voltage_tolerance: 1e-8,
            step_limit: 10.0,
            gmin: 0.0,
            profile: false,
        },
        max_step: 1e-6,
        reltol: 1e-5,
        voltage_abstol: 1e-7,
        current_abstol: 1e-12,
        max_steps: 10_000,
        initial_step: 1e-9,
        newton_error_fraction: 0.0,
    };
    assert!(options.newton_budget(&previous).is_none());
    options.newton_error_fraction = f64::NAN;
    assert!(options.newton_budget(&previous).is_none());
    options.newton_error_fraction = 0.1;
    assert!(options.newton_budget(&previous).is_some());
}

#[test]
fn adaptive_gear2_returns_nonuniform_history_and_profile() {
    let (circuit, devices) = linear_problem();
    let waveforms = Waveforms::new(&[], 0, 3).unwrap();
    let (result, recording) = solve_adaptive_gear2_recording(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &[0.0, 0.4, 1.0],
        waveforms,
        AdaptiveOptions {
            newton: Options {
                gear2: true,
                max_iterations: 4,
                voltage_tolerance: 1e-12,
                step_limit: 10.0,
                gmin: 0.0,
                profile: true,
            },
            max_step: 0.3,
            reltol: 1e-4,
            voltage_abstol: 1e-8,
            current_abstol: 1e-12,
            max_steps: 100,
            initial_step: 0.05,
            newton_error_fraction: 0.0,
        },
        &RecordSpec {
            device_history: true,
            terminal_sinks: Some((1, vec![(0, 0, 0, -1.0)])),
            linearization: None,
        },
    );

    assert!(result.completed);
    assert_eq!(result.times.first().copied(), Some(0.0));
    assert_eq!(result.times.last().copied(), Some(1.0));
    assert!(result.times.windows(2).all(|pair| pair[1] > pair[0]));
    assert_eq!(result.accepted_steps, result.times.len() - 1);
    assert_eq!(result.coefficients.len(), result.times.len());
    assert_eq!(result.states.len(), result.times.len());
    assert_eq!(result.inputs.len(), result.times.len());
    let history = recording.device_history.as_ref().unwrap();
    let width = devices.len() * 4;
    assert_eq!(history.currents.len(), result.times.len() * width);
    assert_eq!(history.charges.len(), result.times.len() * width);
    // Terminal sums from the same solve equal the history-based
    // reconstruction with the accepted coefficients.
    let sums = recording.terminal_sinks.as_ref().unwrap();
    for k in 0..result.times.len() {
        let [a0, a1, a2] = result.coefficients[k];
        let q = |j: usize| history.charges[j * width];
        let expected = if k == 0 {
            history.currents[0]
        } else {
            history.currents[k * width]
                + (a0 * q(k) + a1 * q(k - 1) + a2 * q(if k > 1 { k - 2 } else { 0 }))
        };
        assert_eq!(sums.values[k], -expected, "sample {k}");
    }
    // A startup/restart trial solves the step whole plus twice as halves,
    // so trials can exceed the accept/reject decision count.
    assert!(
        result.trial_solves >= result.accepted_steps + result.rejected_steps,
        "trials {} < decisions {}",
        result.trial_solves,
        result.accepted_steps + result.rejected_steps
    );
    assert!(result.profile.newton_iterations > 0);
    assert!(result.profile.device_batches > 0);
    assert!(result.profile.lte_estimates > 0);
    // Richardson startup estimates need no defect linear solve, so
    // estimates can exceed the linear-solve count but never trail it.
    assert!(
        result.profile.lte_estimates >= result.profile.lte_linear_solves,
        "estimates {} < linear solves {}",
        result.profile.lte_estimates,
        result.profile.lte_linear_solves
    );
    assert!(
        result
            .states
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
}

#[test]
fn adaptive_gear2_rejects_invalid_tolerances() {
    let (circuit, devices) = linear_problem();
    let waveforms = Waveforms::new(&[], 0, 2).unwrap();
    let result = solve_adaptive_gear2(
        &circuit,
        &devices,
        &mut LinearEvaluator,
        &[1.0],
        &[0.0, 1.0],
        waveforms,
        AdaptiveOptions {
            newton: options(4, true),
            max_step: -1.0,
            reltol: 0.0,
            voltage_abstol: 1e-8,
            current_abstol: 1e-12,
            max_steps: 100,
            initial_step: -1.0,
            newton_error_fraction: 0.0,
        },
    );

    assert!(!result.completed);
    assert!(result.times.is_empty());
}

#[test]
fn charge_defect_lte_tracks_explicit_rc_error_and_tolerance() {
    let loose = solve_adaptive_rc(1e-3, 1e-6);
    let tight = solve_adaptive_rc(1e-5, 1e-8);

    assert!(loose.completed);
    assert!(tight.completed);
    assert!(loose.profile.lte_estimates > 0);
    assert!(tight.profile.lte_estimates > 0);
    let trajectory_error = |result: &AdaptiveResult| {
        result
            .times
            .iter()
            .zip(&result.states)
            .map(|(&time, state)| {
                let exact = 1.0 - (-time / 1e-6).exp();
                (state[0] - exact).abs()
            })
            .fold(0.0, f64::max)
    };
    let loose_error = trajectory_error(&loose);
    let tight_error = trajectory_error(&tight);

    assert!(loose_error < 5e-3, "loose error = {loose_error:e}");
    assert!(tight_error < 5e-4, "tight error = {tight_error:e}");
    assert!(
        tight_error < loose_error / 3.0,
        "loose error = {loose_error:e}, tight error = {tight_error:e}"
    );
    assert!(tight.accepted_steps > loose.accepted_steps);
    assert!(
        tight.trial_solves >= tight.accepted_steps + tight.rejected_steps,
        "trials {} < decisions {}",
        tight.trial_solves,
        tight.accepted_steps + tight.rejected_steps
    );
}

#[test]
fn charge_defect_weights_match_uniform_bdf3_minus_bdf2() {
    let weights =
        integrator::charge_defect_weights(2.0, 2.0, 2.0, integrator::gear2_or_be_scaled(2.0, 2.0))
            .unwrap();
    let expected = [1.0 / 6.0, -0.5, 0.5, -1.0 / 6.0];
    for (actual, expected) in weights.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-14);
    }
    assert!(weights.into_iter().sum::<f64>().abs() < 1e-14);
}
