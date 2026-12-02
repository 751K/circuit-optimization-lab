//! DC operating point: damped Newton ([`solve_dc`]) and the Spectre-style
//! homotopy search over gmin and source stepping ([`solve_dc_homotopy`]).

use super::*;

/// DC Newton controls. Convergence is Spectre's: an iterate is accepted when
/// both
///
/// * every unknown's undamped Newton update satisfies
///   `|dx| <= reltol * max(|x|, |x + dx|) + abstol`, and
/// * every equation's residual satisfies
///   `|f| <= reltol * (largest single contribution to that equation) + abstol`,
///
/// where `abstol` follows the quantity's nature: `vabstol` for a potential
/// (node voltages; the residual of a voltage-defining branch equation) and
/// `iabstol` for a flow (branch currents, a device's flow-valued internal
/// unknowns such as `ddt` variables; the residual of a KCL or flow-defining
/// equation). The accepted state includes that last update.
#[derive(Clone, Copy, Debug)]
pub struct DcOptions {
    pub max_iterations: usize,
    pub reltol: f64,
    pub vabstol: f64,
    pub iabstol: f64,
    pub step_limit: f64,
    pub gmin: f64,
}

impl DcOptions {
    /// Spectre's defaults: `reltol = 1e-3`, `vabstol = 1e-6 V`,
    /// `iabstol = 1e-12 A`.
    pub const SPECTRE_RELTOL: f64 = 1e-3;
    pub const SPECTRE_VABSTOL: f64 = 1e-6;
    pub const SPECTRE_IABSTOL: f64 = 1e-12;

    fn valid(&self) -> bool {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        self.max_iterations > 0
            && positive(self.reltol)
            && positive(self.vabstol)
            && positive(self.iabstol)
            && positive(self.step_limit)
            && self.gmin.is_finite()
            && self.gmin >= 0.0
    }
}

#[derive(Clone, Debug)]
pub struct DcResult {
    pub converged: bool,
    pub state: Vec<f64>,
    pub iterations: usize,
    pub residual_inf: f64,
}

/// `evaluate_device` for the DC-Newton path: routes through `Evaluator<N>::evaluate_dc`
/// so a backend can skip capacitance/charge extraction (D6 acLoad-skip).
pub(super) fn evaluate_device_dc<const N: usize, E: Evaluator<N>>(
    evaluator: &mut E,
    device: Device<N>,
    state: &[f64],
    inputs: &[f64],
) -> Option<Evaluation<N>> {
    let mut terminals = [0.0; N];
    for (position, term) in device.terms.into_iter().enumerate() {
        terminals[position] = term.resolve(state, inputs)?;
    }
    evaluator.evaluate_dc(device.evaluator_index, terminals)
}

pub fn solve_dc<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    initial: &[f64],
    inputs: &[f64],
    options: DcOptions,
) -> DcResult {
    let topology_valid = options.valid()
        && circuit.validate()
        && initial.len() == circuit.size
        && initial.iter().all(|value| value.is_finite())
        && devices.iter().all(|device| {
            device
                .terms
                .iter()
                .all(|term| term.is_valid(circuit.node_count, true))
                && device
                    .rows
                    .iter()
                    .flatten()
                    .all(|row| *row < circuit.node_count)
        });
    if !topology_valid {
        return DcResult {
            converged: false,
            state: initial.to_vec(),
            iterations: 0,
            residual_inf: f64::INFINITY,
        };
    }

    let flow = unknown_is_flow(circuit, devices, evaluator);
    let mut state = initial.to_vec();
    // Sparse above the size threshold: a circuit Jacobian is ~0.1% dense, so
    // beyond a few hundred rows the dense n^3 factorisation dominates every
    // Newton iteration and swamps the device evaluation it exists to serve.
    let mut system = newton_system(circuit, devices);
    system.track_row_scale();
    let history = HistoryTerms::new(circuit);
    let mut residual_inf = f64::INFINITY;
    let failed = |state: Vec<f64>, iterations: usize, residual_inf: f64| DcResult {
        converged: false,
        state,
        iterations,
        residual_inf,
    };
    for iteration in 0..options.max_iterations {
        system.clear();
        let mut evaluation_failed = false;
        for device in devices.iter().copied() {
            let Some(evaluation) = evaluate_device_dc(evaluator, device, &state, inputs) else {
                evaluation_failed = true;
                break;
            };
            for terminal_row in 0..N {
                let Some(row) = device.rows[terminal_row] else {
                    continue;
                };
                system.add_residual(row, evaluation.currents[terminal_row]);
                for (terminal_col, column) in device.rows.iter().enumerate() {
                    let Some(column) = *column else {
                        continue;
                    };
                    system.add_jacobian(
                        row,
                        column,
                        evaluation.conductance[terminal_row][terminal_col],
                    );
                }
            }
        }
        let stamped = !evaluation_failed
            && stamp_linear_elements(
                circuit,
                &state,
                inputs,
                [0.0; 3],
                &history,
                &history,
                options.gmin,
                &mut system,
            );
        if !stamped {
            return failed(state, iteration + 1, residual_inf);
        }
        residual_inf = system
            .residual
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        // Node rows are KCL (or a flow unknown's defining equation): amperes.
        // Branch rows are the voltage-defining equations: volts.
        let residual_ok = system
            .residual
            .iter()
            .zip(&system.row_scale)
            .enumerate()
            .all(|(row, (value, scale))| {
                let abstol = if row < circuit.node_count {
                    options.iabstol
                } else {
                    options.vabstol
                };
                value.abs() <= options.reltol * scale + abstol
            });
        if !system.solve_neg_rhs(DC_PIVOT_TOLERANCE) {
            return failed(state, iteration + 1, residual_inf);
        }
        let delta = &mut system.residual;
        if !delta.iter().all(|step| step.is_finite()) {
            return failed(state, iteration + 1, residual_inf);
        }
        let mut peak_step = 0.0f64;
        let mut update_ok = true;
        for ((value, step), &is_flow) in state.iter().zip(delta.iter()).zip(&flow) {
            peak_step = peak_step.max(step.abs());
            let abstol = if is_flow {
                options.iabstol
            } else {
                options.vabstol
            };
            update_ok &=
                step.abs() <= options.reltol * value.abs().max((value + step).abs()) + abstol;
        }
        if peak_step > options.step_limit {
            let scale = options.step_limit / peak_step;
            for value in delta.iter_mut() {
                *value *= scale;
            }
        }
        for (value, step) in state.iter_mut().zip(delta.iter()) {
            *value += step;
        }
        // A limited step was not the Newton update the test is about.
        if residual_ok && update_ok && peak_step <= options.step_limit {
            return DcResult {
                converged: true,
                state,
                iterations: iteration + 1,
                residual_inf,
            };
        }
    }
    failed(state, options.max_iterations, residual_inf)
}

/// Which continuation methods [`solve_dc_homotopy`] may fall back to once
/// plain Newton fails from every starting point.
#[derive(Clone, Copy, Debug)]
pub struct Homotopy {
    /// Re-solve each starting point with a large node-to-ground conductance
    /// and walk it down a decade at a time to the target `gmin`. It stays in
    /// the starting point's basin, so it is safe for a seed that chooses one.
    pub gmin_stepping: bool,
    /// Ramp every independent source from zero to its value, tracking the
    /// power-up solution. It ignores the starting points, so a caller probing
    /// one basin with a seed turns it off.
    pub source_stepping: bool,
}

/// How [`solve_dc_homotopy`] reached its root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DcMethod {
    Newton,
    GminStepping,
    SourceStepping,
}

impl DcMethod {
    pub fn name(self) -> &'static str {
        match self {
            DcMethod::Newton => "newton",
            DcMethod::GminStepping => "gmin_stepping",
            DcMethod::SourceStepping => "source_stepping",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HomotopyResult {
    pub result: DcResult,
    pub method: DcMethod,
    /// The starting point the root came from; `None` for source stepping,
    /// which starts from zero.
    pub start: Option<usize>,
}

/// Largest node-to-ground conductance gmin stepping starts from.
pub(super) const GMIN_STEPPING_START: f64 = 1e-3;
/// Source stepping's first ramp increment, its cap, and the smallest
/// increment before it gives up.
pub(super) const SOURCE_STEP_INITIAL: f64 = 0.1;
pub(super) const SOURCE_STEP_MAX: f64 = 0.5;
pub(super) const SOURCE_STEP_MIN: f64 = 1e-4;
/// Ramp solves source stepping may spend before it gives up.
pub(super) const SOURCE_STEP_BUDGET: usize = 1000;

/// The DC operating point the way Spectre looks for it: Newton from each
/// starting point in order; then, if every one fails, gmin stepping from each
/// starting point; then source stepping from zero. Every stage is the same
/// [`solve_dc`] with its own convergence test, so a root reached by
/// continuation is converged exactly like one Newton found directly.
/// `iterations` in the result counts every Newton iteration spent.
#[allow(clippy::too_many_arguments)]
pub fn solve_dc_homotopy<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &mut E,
    starts: &[Vec<f64>],
    inputs: &[f64],
    options: DcOptions,
    homotopy: Homotopy,
) -> Option<HomotopyResult> {
    let mut spent = 0usize;
    let finish = |result: DcResult, method, start, spent: usize| {
        Some(HomotopyResult {
            result: DcResult {
                iterations: spent,
                ..result
            },
            method,
            start,
        })
    };
    for (index, start) in starts.iter().enumerate() {
        let result = solve_dc(circuit, devices, evaluator, start, inputs, options);
        spent += result.iterations;
        if result.converged {
            return finish(result, DcMethod::Newton, Some(index), spent);
        }
    }
    if homotopy.gmin_stepping && options.gmin < GMIN_STEPPING_START {
        'starts: for (index, start) in starts.iter().enumerate() {
            let mut state = start.clone();
            let mut decade = 0;
            loop {
                // 1e-3, 1e-4, ... down to the target; the last step is the
                // target itself (which may be zero).
                let step_gmin = GMIN_STEPPING_START * 10f64.powi(-decade);
                let gmin = if step_gmin <= options.gmin * (1.0 + 1e-9) || step_gmin < 1e-12 {
                    options.gmin
                } else {
                    step_gmin
                };
                let result = solve_dc(
                    circuit,
                    devices,
                    evaluator,
                    &state,
                    inputs,
                    DcOptions { gmin, ..options },
                );
                spent += result.iterations;
                if !result.converged {
                    continue 'starts;
                }
                if gmin == options.gmin {
                    return finish(result, DcMethod::GminStepping, Some(index), spent);
                }
                state = result.state;
                decade += 1;
            }
        }
    }
    if homotopy.source_stepping {
        let mut state = vec![0.0; circuit.size];
        let mut level = 0.0f64;
        let mut step = SOURCE_STEP_INITIAL;
        let mut first = true;
        for _ in 0..SOURCE_STEP_BUDGET {
            let target = if first { 0.0 } else { (level + step).min(1.0) };
            let (scaled_circuit, scaled_devices, scaled_inputs) =
                scale_sources(circuit, devices, inputs, target);
            let result = solve_dc(
                &scaled_circuit,
                &scaled_devices,
                evaluator,
                &state,
                &scaled_inputs,
                options,
            );
            spent += result.iterations;
            if result.converged {
                if target == 1.0 {
                    return finish(result, DcMethod::SourceStepping, None, spent);
                }
                state = result.state;
                level = target;
                if !first {
                    step = (step * 2.0).min(SOURCE_STEP_MAX);
                }
                first = false;
            } else if first {
                break;
            } else {
                step *= 0.5;
                if step < SOURCE_STEP_MIN {
                    break;
                }
            }
        }
    }
    None
}

/// The circuit with every independent source scaled by `level`: fixed-value
/// terminals (rails), voltage-source EMFs, current sources and the waveform
/// inputs. Element values and controlled-source gains are untouched.
pub(super) fn scale_sources<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    inputs: &[f64],
    level: f64,
) -> (CircuitProblem, Vec<Device<N>>, Vec<f64>) {
    let term = |value: Term| {
        if value.kind == 2 {
            Term {
                value: value.value * level,
                ..value
            }
        } else {
            value
        }
    };
    let mut out = circuit.clone();
    for item in &mut out.resistors {
        item.a = term(item.a);
        item.b = term(item.b);
    }
    for item in &mut out.capacitors {
        item.a = term(item.a);
        item.b = term(item.b);
    }
    for item in &mut out.current_sources {
        item.value *= level;
    }
    for item in &mut out.vccs {
        item.cp = term(item.cp);
        item.cn = term(item.cn);
    }
    for item in &mut out.voltage_sources {
        item.a = term(item.a);
        item.b = term(item.b);
        item.emf *= level;
    }
    for item in &mut out.vcvs {
        item.a = term(item.a);
        item.b = term(item.b);
        item.cp = term(item.cp);
        item.cn = term(item.cn);
    }
    for item in &mut out.ccvs {
        item.a = term(item.a);
        item.b = term(item.b);
    }
    let devices = devices
        .iter()
        .map(|device| Device {
            terms: device.terms.map(term),
            ..*device
        })
        .collect();
    let inputs = inputs.iter().map(|value| value * level).collect();
    (out, devices, inputs)
}
