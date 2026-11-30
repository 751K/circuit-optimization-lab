//! Fixed-grid four-terminal compact-model transient orchestration.

use crate::integrator::{
    self, ADAPTIVE_ACCEPT_WRMS, ADAPTIVE_ERR_FLOOR, ADAPTIVE_SCALE_FLOOR, charge_defect_weights,
};
use crate::stimulus;
use crate::transient::{HistoryTerms, Problem as CircuitProblem, Waveforms, fill_history_terms};
/// Diagonal-preference threshold for sparse pivoting.
///
/// 1.0 is strict partial pivoting. Accepting the diagonal when it is within a
/// tenth of the best candidate keeps an MNA factorisation close to its
/// fill-reducing ordering, which is where the speedup lives; conductance
/// matrices are diagonally dominant enough that this costs no accuracy in
/// practice, and a failed factorisation is reported rather than papered over.
const DC_PIVOT_TOLERANCE: f64 = 0.1;

use crate::{
    CoreError,
    mna::{DenseSystem, Term},
};

#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub terms: [Term; 4],
    pub rows: [Option<usize>; 4],
    pub evaluator_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Evaluation {
    pub currents: [f64; 4],
    pub conductance: [f64; 16],
    pub charges: [f64; 4],
    pub capacitance: [f64; 16],
}

pub trait Evaluator {
    fn evaluate(&mut self, index: usize, terminals: [f64; 4]) -> Option<Evaluation>;

    fn evaluate_batch(
        &mut self,
        indices: &[usize],
        terminals: &[[f64; 4]],
        evaluations: &mut [Evaluation],
    ) -> BatchStatus {
        if indices.len() != terminals.len() || indices.len() != evaluations.len() {
            return BatchStatus::default();
        }
        let mut attempted = 0;
        for ((&index, &terminal), output) in indices.iter().zip(terminals).zip(evaluations) {
            attempted += 1;
            let Some(evaluation) = self.evaluate(index, terminal) else {
                return BatchStatus {
                    completed: false,
                    attempted,
                };
            };
            *output = evaluation;
        }
        BatchStatus {
            completed: true,
            attempted,
        }
    }

    /// DC-Newton variant used inside `solve_dc`, which consumes only the currents
    /// and conductance. A small-signal device backend may skip capacitance/charge
    /// extraction here (D6 acLoad-skip) — the returned `charges`/`capacitance` are
    /// then unspecified and must not be read. The default runs the full
    /// `evaluate`, so implementors that do not override this are unaffected.
    fn evaluate_dc(&mut self, index: usize, terminals: [f64; 4]) -> Option<Evaluation> {
        self.evaluate(index, terminals)
    }

    /// Drain-source channel noise `[white, flicker]` (A^2/Hz, the `[0, 0]`
    /// terminal entry) at `frequency_hz`, for the device last evaluated at
    /// `terminals`. Backends without a noise model return `None`.
    fn noise_ds(&mut self, _index: usize, _terminals: [f64; 4], _frequency_hz: f64)
        -> Option<[f64; 2]> {
        None
    }
}

/// Small-signal record of a fixed-grid solve: at every accepted grid sample the
/// circuit-level dense conductance `G` and capacitance `C` (`size x size`,
/// row-major; devices, linear elements, ideal-source rows and gmin) and, when a
/// noise frequency is set, each device's drain-source `[white, flicker]` PSD.
/// This is exactly the linearization the integrator converged on, so an LTV
/// noise or small-signal analysis needs no device re-evaluation.
#[derive(Clone, Debug, Default)]
pub struct Linearization {
    pub size: usize,
    pub devices: usize,
    pub noise_frequency: Option<f64>,
    /// samples * size * size
    pub conductance: Vec<f64>,
    /// samples * size * size
    pub capacitance: Vec<f64>,
    /// samples * devices, `[white, flicker]`; empty without a noise frequency
    pub noise: Vec<[f64; 2]>,
    /// Waveform-input indices whose coupling is recorded, in column order.
    pub inputs: Vec<usize>,
    /// samples * size * inputs: d(KCL residual)/d(input) and d(charge)/d(input),
    /// so a small input step obeys (G + sC) dx = -(Gin + s Cin) du.
    pub input_conductance: Vec<f64>,
    pub input_capacitance: Vec<f64>,
    /// false when a noise evaluation failed (the noise record is then partial)
    pub noise_ok: bool,
}

impl Linearization {
    pub fn new(size: usize, devices: usize, samples: usize, noise_frequency: Option<f64>) -> Self {
        Self::with_inputs(size, devices, samples, noise_frequency, Vec::new())
    }

    pub fn with_inputs(size: usize, devices: usize, samples: usize,
                       noise_frequency: Option<f64>, inputs: Vec<usize>) -> Self {
        let block = samples * size * size;
        let in_block = samples * size * inputs.len();
        Self {
            input_conductance: vec![0.0; in_block],
            input_capacitance: vec![0.0; in_block],
            inputs,
            size,
            devices,
            noise_frequency,
            conductance: vec![0.0; block],
            capacitance: vec![0.0; block],
            noise: if noise_frequency.is_some() { vec![[0.0; 2]; samples * devices] } else { Vec::new() },
            noise_ok: true,
        }
    }

    fn record_inputs(&mut self, sample: usize, circuit: &CircuitProblem, devices: &[Device],
                     evaluations: &[Evaluation]) {
        let (n, ni) = (self.size, self.inputs.len());
        let base = sample * n * ni;
        let col = |term: Term, inputs: &[usize]| -> Option<usize> {
            (term.kind == 1).then(|| inputs.iter().position(|&i| i == term.reference)).flatten()
        };
        let inputs = self.inputs.clone();
        let (gi, ci) = (&mut self.input_conductance[base..base + n * ni],
                        &mut self.input_capacitance[base..base + n * ni]);
        for (device, evaluation) in devices.iter().zip(evaluations) {
            for (tr, row) in device.rows.iter().enumerate() {
                let Some(row) = *row else { continue };
                for tc in 0..4 {
                    if let Some(j) = col(device.terms[tc], &inputs) {
                        gi[row * ni + j] += evaluation.conductance[tr * 4 + tc];
                        ci[row * ni + j] += evaluation.capacitance[tr * 4 + tc];
                    }
                }
            }
        }
        // a two-terminal element of value v between a and b: d/d(va) of
        // residual(ai) is +v and of residual(bi) is -v; the b side mirrors.
        let two = |m: &mut [f64], a: Term, b: Term, ai: Option<usize>, bi: Option<usize>, v: f64| {
            for (term, sign) in [(a, 1.0), (b, -1.0)] {
                let Some(j) = col(term, &inputs) else { continue };
                if let Some(r) = ai {
                    m[r * ni + j] += sign * v;
                }
                if let Some(r) = bi {
                    m[r * ni + j] -= sign * v;
                }
            }
        };
        for r in &circuit.resistors {
            two(gi, r.a, r.b, r.ai, r.bi, r.conductance);
        }
        for c in &circuit.capacitors {
            two(ci, c.a, c.b, c.ai, c.bi, c.capacitance);
        }
        for s in &circuit.vccs {
            for (term, sign) in [(s.cp, 1.0), (s.cn, -1.0)] {
                let Some(j) = col(term, &inputs) else { continue };
                if let Some(r) = s.pi {
                    gi[r * ni + j] -= sign * s.gm;
                }
                if let Some(r) = s.qi {
                    gi[r * ni + j] += sign * s.gm;
                }
            }
        }
        for s in &circuit.vcvs {
            for (term, v) in [(s.a, 1.0), (s.b, -1.0), (s.cp, -s.mu), (s.cn, s.mu)] {
                if let Some(j) = col(term, &inputs) {
                    gi[s.branch * ni + j] += v;
                }
            }
        }
        for s in &circuit.ccvs {
            for (term, v) in [(s.a, 1.0), (s.b, -1.0)] {
                if let Some(j) = col(term, &inputs) {
                    gi[s.branch * ni + j] += v;
                }
            }
        }
        for s in &circuit.voltage_sources {
            if let Some(j) = s.input_index.and_then(|index| inputs.iter().position(|&i| i == index)) {
                gi[s.branch * ni + j] -= 1.0;
            }
        }
        for s in &circuit.dynamic_current_sources {
            if let Some(j) = inputs.iter().position(|&i| i == s.input_index) {
                if let Some(r) = s.pi {
                    gi[r * ni + j] += 1.0;
                }
                if let Some(r) = s.qi {
                    gi[r * ni + j] -= 1.0;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record<E: Evaluator>(
        &mut self,
        sample: usize,
        circuit: &CircuitProblem,
        devices: &[Device],
        evaluator: &mut E,
        terminals: &[[f64; 4]],
        evaluations: &[Evaluation],
        gmin: f64,
    ) {
        let n = self.size;
        let base = sample * n * n;
        let (g, c) = (&mut self.conductance[base..base + n * n],
                      &mut self.capacitance[base..base + n * n]);
        g.iter_mut().for_each(|x| *x = 0.0);
        c.iter_mut().for_each(|x| *x = 0.0);
        for (device, evaluation) in devices.iter().zip(evaluations) {
            for (tr, row) in device.rows.iter().enumerate() {
                let Some(row) = *row else { continue };
                for (tc, column) in device.rows.iter().enumerate() {
                    let Some(column) = *column else { continue };
                    g[row * n + column] += evaluation.conductance[tr * 4 + tc];
                    c[row * n + column] += evaluation.capacitance[tr * 4 + tc];
                }
            }
        }
        let pair = |m: &mut [f64], a: Option<usize>, b: Option<usize>, v: f64| {
            if let Some(a) = a {
                m[a * n + a] += v;
                if let Some(b) = b {
                    m[a * n + b] -= v;
                }
            }
            if let Some(b) = b {
                m[b * n + b] += v;
                if let Some(a) = a {
                    m[b * n + a] -= v;
                }
            }
        };
        for r in &circuit.resistors {
            pair(g, r.ai, r.bi, r.conductance);
        }
        for cap in &circuit.capacitors {
            pair(c, cap.ai, cap.bi, cap.capacitance);
        }
        let mut put = |row: usize, column: usize, v: f64| g[row * n + column] += v;
        for s in &circuit.voltage_sources {
            if let Some(p) = s.pi {
                put(p, s.branch, 1.0);
                put(s.branch, p, 1.0);
            }
            if let Some(q) = s.qi {
                put(q, s.branch, -1.0);
                put(s.branch, q, -1.0);
            }
        }
        for s in &circuit.vccs {
            for (row, sign) in [(s.pi, -1.0), (s.qi, 1.0)] {
                let Some(row) = row else { continue };
                if let Some(cp) = s.cpi {
                    put(row, cp, sign * s.gm);
                }
                if let Some(cn) = s.cni {
                    put(row, cn, -sign * s.gm);
                }
            }
        }
        for s in &circuit.vcvs {
            if let Some(p) = s.pi {
                put(p, s.branch, 1.0);
                put(s.branch, p, 1.0);
            }
            if let Some(q) = s.qi {
                put(q, s.branch, -1.0);
                put(s.branch, q, -1.0);
            }
            if let Some(cp) = s.cpi {
                put(s.branch, cp, -s.mu);
            }
            if let Some(cn) = s.cni {
                put(s.branch, cn, s.mu);
            }
        }
        for s in &circuit.cccs {
            if let Some(p) = s.pi {
                put(p, s.control_branch, -s.beta);
            }
            if let Some(q) = s.qi {
                put(q, s.control_branch, s.beta);
            }
        }
        for s in &circuit.ccvs {
            if let Some(p) = s.pi {
                put(p, s.branch, 1.0);
                put(s.branch, p, 1.0);
            }
            if let Some(q) = s.qi {
                put(q, s.branch, -1.0);
                put(s.branch, q, -1.0);
            }
            put(s.branch, s.control_branch, -s.gamma);
        }
        for row in 0..circuit.node_count {
            put(row, row, gmin);
        }
        if !self.inputs.is_empty() {
            self.record_inputs(sample, circuit, devices, evaluations);
        }
        if let Some(frequency) = self.noise_frequency {
            let off = sample * self.devices;
            for (position, device) in devices.iter().enumerate() {
                match evaluator.noise_ds(device.evaluator_index, terminals[position], frequency) {
                    Some(v) => self.noise[off + position] = v,
                    None => self.noise_ok = false,
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BatchStatus {
    pub completed: bool,
    pub attempted: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub gear2: bool,
    pub max_iterations: usize,
    pub voltage_tolerance: f64,
    pub step_limit: f64,
    pub gmin: f64,
    pub record_device_history: bool,
    pub profile: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub newton_iterations: usize,
    pub bsim_evaluations: usize,
    pub bsim_batches: usize,
    pub gear2_predictor_steps: usize,
    pub lte_estimates: usize,
    pub lte_linear_solves: usize,
    pub lte_rejections: usize,
    pub newton_rejections: usize,
    pub failed_steps: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Result {
    pub completed: bool,
    pub states: Vec<Vec<f64>>,
    /// Sample-major terminal histories with one `[d, g, s, b]` row per device.
    /// Empty when `Options::record_device_history` is false.
    pub device_currents: Vec<[f64; 4]>,
    pub device_charges: Vec<[f64; 4]>,
    pub failures: usize,
    pub first_failure: Option<usize>,
    pub profile: Profile,
}

#[derive(Clone, Copy, Debug)]
pub struct DcOptions {
    pub max_iterations: usize,
    pub voltage_tolerance: f64,
    pub step_limit: f64,
    pub gmin: f64,
}

#[derive(Clone, Debug)]
pub struct DcResult {
    pub converged: bool,
    pub state: Vec<f64>,
    pub iterations: usize,
    pub residual_inf: f64,
}

pub fn validate_fixed_grid_input(
    circuit: &CircuitProblem,
    devices: &[Device],
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
) -> std::result::Result<(), CoreError> {
    let topology_valid = circuit.validate()
        && circuit.devices.is_empty()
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
        return Err(CoreError::InvalidTopology {
            analysis: "BSIM4 transient topology",
        });
    }
    let input_valid = times.len() >= 2
        && initial.len() == circuit.size
        && inputs.columns() == times.len()
        && initial.iter().all(|value| value.is_finite())
        && times.iter().all(|value| value.is_finite())
        && times.windows(2).all(|window| window[1] > window[0]);
    input_valid.then_some(()).ok_or(CoreError::InvalidInput {
        analysis: "BSIM4 transient",
        detail: "state, time, or input dimensions are invalid",
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_devices<E: Evaluator>(
    evaluator: &mut E,
    devices: &[Device],
    evaluator_indices: &[usize],
    state: &[f64],
    inputs: &[f64],
    terminals: &mut [[f64; 4]],
    evaluations: &mut [Evaluation],
    profile: &mut Profile,
    profile_enabled: bool,
) -> bool {
    if devices.len() != evaluator_indices.len()
        || devices.len() != terminals.len()
        || devices.len() != evaluations.len()
    {
        return false;
    }
    for (device, terminal_values) in devices.iter().zip(terminals.iter_mut()) {
        for (position, term) in device.terms.into_iter().enumerate() {
            let Some(value) = term.resolve(state, inputs) else {
                return false;
            };
            terminal_values[position] = value;
        }
    }
    let status = evaluator.evaluate_batch(evaluator_indices, terminals, evaluations);
    if profile_enabled {
        profile.bsim_batches += 1;
        profile.bsim_evaluations += status.attempted;
    }
    status.completed
}

/// `evaluate_device` for the DC-Newton path: routes through `Evaluator::evaluate_dc`
/// so a backend can skip capacitance/charge extraction (D6 acLoad-skip).
fn evaluate_device_dc<E: Evaluator>(
    evaluator: &mut E,
    device: Device,
    state: &[f64],
    inputs: &[f64],
) -> Option<Evaluation> {
    let mut terminals = [0.0; 4];
    for (position, term) in device.terms.into_iter().enumerate() {
        terminals[position] = term.resolve(state, inputs)?;
    }
    evaluator.evaluate_dc(device.evaluator_index, terminals)
}

fn history_for(circuit: &CircuitProblem, state: &[f64], inputs: &[f64]) -> Option<HistoryTerms> {
    let mut history = HistoryTerms::new(circuit);
    if fill_history_terms(circuit, &mut [], state, inputs, 0, &mut history) {
        Some(history)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_linear_elements(
    circuit: &CircuitProblem,
    state: &[f64],
    input_now: &[f64],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    gmin: f64,
    system: &mut DenseSystem,
) -> bool {
    for resistor in &circuit.resistors {
        let Some(va) = resistor.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vb) = resistor.b.resolve(state, input_now) else {
            return false;
        };
        let current = resistor.conductance * (va - vb);
        if let Some(row) = resistor.ai {
            system.residual[row] += current;
            system.add_jacobian(row, row, resistor.conductance);
            if let Some(column) = resistor.bi {
                system.add_jacobian(row, column, -resistor.conductance);
            }
        }
        if let Some(row) = resistor.bi {
            system.residual[row] -= current;
            system.add_jacobian(row, row, resistor.conductance);
            if let Some(column) = resistor.ai {
                system.add_jacobian(row, column, -resistor.conductance);
            }
        }
    }

    for (position, capacitor) in circuit.capacitors.iter().enumerate() {
        let Some(va) = capacitor.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vb) = capacitor.b.resolve(state, input_now) else {
            return false;
        };
        let current = capacitor.capacitance
            * (coefficients[0] * (va - vb)
                + coefficients[1] * history.capacitor_dv[position]
                + coefficients[2] * history2.capacitor_dv[position]);
        let admittance = capacitor.capacitance * coefficients[0];
        if let Some(row) = capacitor.ai {
            system.residual[row] += current;
            system.add_jacobian(row, row, admittance);
            if let Some(column) = capacitor.bi {
                system.add_jacobian(row, column, -admittance);
            }
        }
        if let Some(row) = capacitor.bi {
            system.residual[row] -= current;
            system.add_jacobian(row, row, admittance);
            if let Some(column) = capacitor.ai {
                system.add_jacobian(row, column, -admittance);
            }
        }
    }

    for source in &circuit.current_sources {
        if let Some(row) = source.pi {
            system.residual[row] += source.value;
        }
        if let Some(row) = source.qi {
            system.residual[row] -= source.value;
        }
    }
    for source in &circuit.dynamic_current_sources {
        let Some(current) = input_now.get(source.input_index) else {
            return false;
        };
        if let Some(row) = source.pi {
            system.residual[row] += current;
        }
        if let Some(row) = source.qi {
            system.residual[row] -= current;
        }
    }

    for source in &circuit.voltage_sources {
        let branch_current = state[source.branch];
        let emf = match source.input_index {
            Some(index) => match input_now.get(index) {
                Some(value) => *value,
                None => return false,
            },
            None => source.emf,
        };
        let mut vp = 0.0;
        let mut vq = 0.0;
        if let Some(row) = source.pi {
            vp = state[row];
            system.residual[row] += branch_current;
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            vq = state[row];
            system.residual[row] -= branch_current;
            system.add_jacobian(row, source.branch, -1.0);
        }
        system.residual[source.branch] += vp - vq - emf;
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
    }

    for source in &circuit.vccs {
        let Some(vcp) = source.cp.resolve(state, input_now) else {
            return false;
        };
        let Some(vcn) = source.cn.resolve(state, input_now) else {
            return false;
        };
        let current = source.gm * (vcp - vcn);
        if let Some(row) = source.pi {
            system.residual[row] -= current;
            if let Some(column) = source.cpi {
                system.add_jacobian(row, column, -source.gm);
            }
            if let Some(column) = source.cni {
                system.add_jacobian(row, column, source.gm);
            }
        }
        if let Some(row) = source.qi {
            system.residual[row] += current;
            if let Some(column) = source.cpi {
                system.add_jacobian(row, column, source.gm);
            }
            if let Some(column) = source.cni {
                system.add_jacobian(row, column, -source.gm);
            }
        }
    }

    for source in &circuit.vcvs {
        let branch_current = state[source.branch];
        if let Some(row) = source.pi {
            system.residual[row] += branch_current;
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            system.residual[row] -= branch_current;
            system.add_jacobian(row, source.branch, -1.0);
        }
        let Some(vp) = source.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vq) = source.b.resolve(state, input_now) else {
            return false;
        };
        let Some(vcp) = source.cp.resolve(state, input_now) else {
            return false;
        };
        let Some(vcn) = source.cn.resolve(state, input_now) else {
            return false;
        };
        system.residual[source.branch] += vp - vq - source.mu * (vcp - vcn);
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
        if let Some(column) = source.cpi {
            system.add_jacobian(source.branch, column, -source.mu);
        }
        if let Some(column) = source.cni {
            system.add_jacobian(source.branch, column, source.mu);
        }
    }

    for source in &circuit.cccs {
        let current = source.beta * state[source.control_branch];
        if let Some(row) = source.pi {
            system.residual[row] -= current;
            system.add_jacobian(row, source.control_branch, -source.beta);
        }
        if let Some(row) = source.qi {
            system.residual[row] += current;
            system.add_jacobian(row, source.control_branch, source.beta);
        }
    }

    for source in &circuit.ccvs {
        let branch_current = state[source.branch];
        if let Some(row) = source.pi {
            system.residual[row] += branch_current;
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            system.residual[row] -= branch_current;
            system.add_jacobian(row, source.branch, -1.0);
        }
        let Some(vp) = source.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vq) = source.b.resolve(state, input_now) else {
            return false;
        };
        system.residual[source.branch] += vp - vq - source.gamma * state[source.control_branch];
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
        system.add_jacobian(source.branch, source.control_branch, -source.gamma);
    }

    for (row, voltage) in state.iter().copied().take(circuit.node_count).enumerate() {
        system.residual[row] += gmin * voltage;
        system.add_jacobian(row, row, gmin);
    }
    true
}

pub fn solve_dc<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    initial: &[f64],
    inputs: &[f64],
    options: DcOptions,
) -> DcResult {
    let topology_valid = circuit.validate()
        && circuit.devices.is_empty()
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

    let mut state = initial.to_vec();
    // Sparse above the size threshold: a circuit Jacobian is ~0.1% dense, so
    // beyond a few hundred rows the dense n^3 factorisation dominates every
    // Newton iteration and swamps the device evaluation it exists to serve.
    let mut system = DenseSystem::new_auto(circuit.size);
    let history = HistoryTerms::new(circuit);
    let mut residual_inf = f64::INFINITY;
    for iteration in 0..options.max_iterations {
        system.clear();
        let mut evaluation_failed = false;
        for device in devices.iter().copied() {
            let Some(evaluation) = evaluate_device_dc(evaluator, device, &state, inputs) else {
                evaluation_failed = true;
                break;
            };
            for terminal_row in 0..4 {
                let Some(row) = device.rows[terminal_row] else {
                    continue;
                };
                system.residual[row] += evaluation.currents[terminal_row];
                for (terminal_col, column) in device.rows.iter().enumerate() {
                    let Some(column) = *column else {
                        continue;
                    };
                    system.add_jacobian(
                        row,
                        column,
                        evaluation.conductance[terminal_row * 4 + terminal_col],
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
            return DcResult {
                converged: false,
                state,
                iterations: iteration + 1,
                residual_inf,
            };
        }
        residual_inf = system
            .residual
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        if residual_inf <= options.voltage_tolerance {
            return DcResult {
                converged: true,
                state,
                iterations: iteration + 1,
                residual_inf,
            };
        }
        if !system.solve_neg_rhs(DC_PIVOT_TOLERANCE) {
            return DcResult {
                converged: false,
                state,
                iterations: iteration + 1,
                residual_inf,
            };
        }
        let peak_step = system
            .residual
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        if !peak_step.is_finite() {
            return DcResult {
                converged: false,
                state,
                iterations: iteration + 1,
                residual_inf,
            };
        }
        if peak_step > options.step_limit {
            let scale = options.step_limit / peak_step;
            for value in &mut system.residual {
                *value *= scale;
            }
        }
        for (value, delta) in state.iter_mut().zip(&system.residual) {
            *value += delta;
        }
    }
    DcResult {
        converged: false,
        state,
        iterations: options.max_iterations,
        residual_inf,
    }
}

fn fixed_grid_step_coefficients(times: &[f64], sample: usize, gear2: bool) -> Option<[f64; 3]> {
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

/// Whether Newton gets an extrapolated seed for variable-step solves.
///
/// The seed is a quadratic extrapolation of accepted state; it has nothing to
/// do with which BDF row the corrector uses, and a bad seed costs iterations
/// rather than accuracy. The environment variable keeps its historical
/// spelling because it is documented and user-facing.
fn newton_seed_predictor_enabled() -> bool {
    std::env::var("CIRCUITOPT_BSIM_GEAR2_PREDICTOR")
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

/// Seed Newton for one variable-step solve by extrapolating accepted state.
///
/// This is a *predictor* only: it chooses where Newton starts, never how the
/// step is discretized. The integration row comes from the integrator module.
///
/// A visible input-slope discontinuity disables prediction for the edge and the
/// following sample. This avoids carrying a pre-edge state slope across clock
/// or DAC-code transitions while retaining the predictor on smooth waveforms.
#[allow(clippy::too_many_arguments)]
fn predict_newton_seed(
    state: &mut [f64],
    previous: &[f64],
    previous2: &[f64],
    input_now: &[f64],
    input_previous: &[f64],
    input_previous2: &[f64],
    h: f64,
    h_previous: f64,
) -> bool {
    if state.len() != previous.len()
        || state.len() != previous2.len()
        || input_now.len() != input_previous.len()
        || input_now.len() != input_previous2.len()
        || !h.is_finite()
        || !h_previous.is_finite()
        || h <= 0.0
        || h_previous <= 0.0
    {
        return false;
    }
    let ratio = h / h_previous;
    if !ratio.is_finite() || ratio > integrator::PREDICTOR_MAX_STEP_RATIO {
        return false;
    }
    for ((&now, &previous_input), &previous2_input) in
        input_now.iter().zip(input_previous).zip(input_previous2)
    {
        let actual_delta = now - previous_input;
        let predicted_delta = ratio * (previous_input - previous2_input);
        let curvature = (actual_delta - predicted_delta).abs();
        let activity = actual_delta.abs() + predicted_delta.abs();
        if !curvature.is_finite()
            || curvature > integrator::PREDICTOR_INPUT_CURVATURE * activity.max(1e-12)
        {
            return false;
        }
    }
    for ((output, &previous_value), &previous2_value) in
        state.iter_mut().zip(previous).zip(previous2)
    {
        *output = previous_value + ratio * (previous_value - previous2_value);
        if !output.is_finite() {
            state.copy_from_slice(previous);
            return false;
        }
    }
    true
}

/// Upgrade the linear predictor to a variable-step quadratic extrapolation
/// when three accepted states are available.
///
/// The linear predictor performs all dimension, step-ratio, and input-edge
/// guards first. Missing or ill-conditioned older history simply keeps that
/// already-valid linear seed.
#[allow(clippy::too_many_arguments)]
fn predict_adaptive_newton_seed(
    state: &mut [f64],
    previous: &[f64],
    previous2: &[f64],
    previous3: &[f64],
    input_now: &[f64],
    input_previous: &[f64],
    input_previous2: &[f64],
    h: f64,
    h_previous: f64,
    h_previous2: f64,
) -> bool {
    if !predict_newton_seed(
        state,
        previous,
        previous2,
        input_now,
        input_previous,
        input_previous2,
        h,
        h_previous,
    ) {
        return false;
    }
    if previous3.len() != previous.len()
        || !h_previous2.is_finite()
        || h_previous2 <= 0.0
        || h_previous / h_previous2 > integrator::PREDICTOR_MAX_STEP_RATIO
    {
        return true;
    }

    let span = h_previous + h_previous2;
    let c0 = (h + h_previous) * (h + span) / (h_previous * span);
    let c1 = -h * (h + span) / (h_previous * h_previous2);
    let c2 = h * (h + h_previous) / (h_previous2 * span);
    if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() {
        return true;
    }
    for (((output, &value0), &value1), &value2) in
        state.iter_mut().zip(previous).zip(previous2).zip(previous3)
    {
        let predicted = c0 * value0 + c1 * value1 + c2 * value2;
        if !predicted.is_finite() {
            return predict_newton_seed(
                state,
                previous,
                previous2,
                input_now,
                input_previous,
                input_previous2,
                h,
                h_previous,
            );
        }
        *output = predicted;
    }
    true
}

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
    fn newton_budget<'a>(&self, previous_state: &'a [f64]) -> Option<NewtonBudget<'a>> {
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
    pub device_currents: Vec<[f64; 4]>,
    pub device_charges: Vec<[f64; 4]>,
    pub coefficients: Vec<[f64; 3]>,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub trial_solves: usize,
    pub profile: Profile,
}

fn projected_lte_wrms(
    correction: &[f64],
    state: &[f64],
    previous: &[f64],
    node_count: usize,
    reltol: f64,
    voltage_abstol: f64,
) -> f64 {
    let controlled_count = node_count
        .min(correction.len())
        .min(state.len())
        .min(previous.len());
    if controlled_count == 0 {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    for index in 0..controlled_count {
        let scale = (reltol * state[index].abs().max(previous[index].abs()) + voltage_abstol)
            .max(ADAPTIVE_SCALE_FLOOR);
        let normalized = correction[index] / scale;
        sum += normalized * normalized;
    }
    (sum / controlled_count as f64).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn stamp_adaptive_candidate_system(
    circuit: &CircuitProblem,
    devices: &[Device],
    state: &[f64],
    input_now: &[f64],
    evaluations: &[Evaluation],
    previous_charges: &[[f64; 4]],
    previous2_charges: &[[f64; 4]],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    gmin: f64,
    system: &mut DenseSystem,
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
        for terminal_row in 0..4 {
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
                let offset = terminal_row * 4 + terminal_col;
                system.add_jacobian(
                    row,
                    column,
                    evaluation.conductance[offset]
                        + coefficients[0] * evaluation.capacitance[offset],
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

#[allow(clippy::too_many_arguments)]
fn charge_defect_lte(
    circuit: &CircuitProblem,
    devices: &[Device],
    state: &[f64],
    previous_state: &[f64],
    evaluations: &[Evaluation],
    charges1: &[[f64; 4]],
    charges2: &[[f64; 4]],
    charges3: &[[f64; 4]],
    history_now: &HistoryTerms,
    history1: &HistoryTerms,
    history2: &HistoryTerms,
    history3: &HistoryTerms,
    defect_weights: [f64; 4],
    options: AdaptiveOptions,
    system: &mut DenseSystem,
    pivots: &[usize],
) -> Option<f64> {
    // `solve_adaptive_candidate` leaves the converged candidate Jacobian in
    // pivoted-LU form. LTE changes only the right-hand side, so reuse that
    // factorization instead of stamping and decomposing the same matrix again.
    system.residual.fill(0.0);
    if devices.len() != charges3.len() {
        return None;
    }
    for (position, (device, evaluation)) in devices
        .iter()
        .copied()
        .zip(evaluations.iter().copied())
        .enumerate()
    {
        for terminal in 0..4 {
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
        return None;
    }
    // Reuse the factors the Newton correction already produced: same matrix,
    // second right-hand side.
    let mut estimate = std::mem::take(&mut system.residual);
    let solved = system.solve_with_factors(pivots, &mut estimate);
    system.residual = estimate;
    if !solved {
        return None;
    }
    let error = projected_lte_wrms(
        &system.residual,
        state,
        previous_state,
        circuit.node_count,
        options.reltol,
        options.voltage_abstol,
    );
    error.is_finite().then_some(error)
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
struct NewtonBudget<'a> {
    fraction: f64,
    reltol: f64,
    voltage_abstol: f64,
    previous_state: &'a [f64],
}

impl NewtonBudget<'_> {
    /// Largest node update measured in units of that node's step budget.
    fn peak_normalized(&self, update: &[f64], state: &[f64], node_count: usize) -> Option<f64> {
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
fn solve_adaptive_candidate<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    evaluator_indices: &[usize],
    state: &mut [f64],
    previous_charges: &[[f64; 4]],
    previous2_charges: &[[f64; 4]],
    input_now: &[f64],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    options: Options,
    budget: Option<NewtonBudget<'_>>,
    terminal_batch: &mut [[f64; 4]],
    evaluation_batch: &mut [Evaluation],
    system: &mut DenseSystem,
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
        let mut peak = 0.0f64;
        for value in &system.residual[..circuit.node_count] {
            if !value.is_finite() {
                return false;
            }
            peak = peak.max(value.abs());
        }
        let converged = match budget {
            None => peak <= options.voltage_tolerance,
            Some(budget) => {
                match budget.peak_normalized(&system.residual, state, circuit.node_count) {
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

pub fn solve_fixed_grid<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
) -> Result {
    solve_fixed_grid_impl(circuit, devices, evaluator, initial, times, inputs, options, None).0
}

/// [`solve_fixed_grid`] that also returns the per-sample small-signal
/// [`Linearization`] (and device noise at `noise_frequency`, if given).
#[allow(clippy::too_many_arguments)]
pub fn solve_fixed_grid_recorded<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
    noise_frequency: Option<f64>,
    record_inputs: Vec<usize>,
) -> (Result, Linearization) {
    let record = Linearization::with_inputs(
        circuit.size, devices.len(), times.len(), noise_frequency, record_inputs);
    let (result, record) = solve_fixed_grid_impl(
        circuit, devices, evaluator, initial, times, inputs, options, Some(record));
    (result, record.unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn solve_fixed_grid_impl<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
    record: Option<Linearization>,
) -> (Result, Option<Linearization>) {
    if validate_fixed_grid_input(circuit, devices, initial, times, inputs).is_err() {
        return (Result {
            completed: false,
            states: Vec::new(),
            device_currents: Vec::new(),
            device_charges: Vec::new(),
            failures: 0,
            first_failure: Some(0),
            profile: Profile::default(),
        }, record);
    }
    let mut profile = Profile::default();
    let mut states = vec![vec![0.0; circuit.size]; times.len()];
    states[0].copy_from_slice(initial);
    let history_len = times.len().saturating_mul(devices.len());
    let (mut device_currents, mut device_charges) = if options.record_device_history {
        (vec![[0.0; 4]; history_len], vec![[0.0; 4]; history_len])
    } else {
        (Vec::new(), Vec::new())
    };
    let mut workspace = FixedGridWorkspace::new(circuit, devices);
    workspace.linearization = record;
    let initial_inputs = inputs.sample(0).unwrap_or_default();
    let Some(mut carry) = begin_fixed_grid(
        devices,
        evaluator,
        &mut workspace,
        initial,
        &initial_inputs,
        options,
        &mut device_currents,
        &mut device_charges,
        &mut profile,
    ) else {
        return (Result {
            completed: false,
            states,
            device_currents,
            device_charges,
            failures: 0,
            first_failure: Some(0),
            profile,
        }, workspace.linearization.take());
    };
    if let Some(record) = workspace.linearization.as_mut() {
        record.record(0, circuit, devices, evaluator, &workspace.terminal_batch,
                      &workspace.evaluation_batch, options.gmin);
    }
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
        &mut device_currents,
        &mut device_charges,
        &mut profile,
    );
    (Result {
        completed,
        states,
        device_currents,
        device_charges,
        failures: carry.failures,
        first_failure: carry.first_failure,
        profile,
    }, workspace.linearization.take())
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
pub struct FixedGridCarry {
    charge1: Vec<[f64; 4]>,
    charge2: Vec<[f64; 4]>,
    converged_streak: usize,
    failures: usize,
    first_failure: Option<usize>,
}

impl FixedGridCarry {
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
pub struct FixedGridWorkspace {
    evaluator_indices: Vec<usize>,
    terminal_batch: Vec<[f64; 4]>,
    evaluation_batch: Vec<Evaluation>,
    system: DenseSystem,
    state: Vec<f64>,
    input_now: Vec<f64>,
    input_previous: Vec<f64>,
    input_previous2: Vec<f64>,
    history: HistoryTerms,
    history2: HistoryTerms,
    /// When set, every accepted sample's small-signal G/C (and device noise) is
    /// recorded here; see [`Linearization`].
    pub linearization: Option<Linearization>,
}

impl FixedGridWorkspace {
    pub fn new(circuit: &CircuitProblem, devices: &[Device]) -> Self {
        Self {
            evaluator_indices: devices
                .iter()
                .map(|device| device.evaluator_index)
                .collect(),
            terminal_batch: vec![[0.0; 4]; devices.len()],
            evaluation_batch: vec![Evaluation::default(); devices.len()],
            system: DenseSystem::new_auto(circuit.size),
            state: vec![0.0; circuit.size],
            input_now: Vec::new(),
            input_previous: Vec::new(),
            input_previous2: Vec::new(),
            history: HistoryTerms::new(circuit),
            history2: HistoryTerms::new(circuit),
            linearization: None,
        }
    }
}

/// Evaluate the initial point and seed the charge history (grid sample 0).
///
/// Returns `None` when the compact model rejects that point, which is the
/// `first_failure: Some(0)` outcome of a whole-grid solve.
#[allow(clippy::too_many_arguments)]
pub fn begin_fixed_grid<E: Evaluator>(
    devices: &[Device],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace,
    initial: &[f64],
    initial_inputs: &[f64],
    options: Options,
    device_currents: &mut [[f64; 4]],
    device_charges: &mut [[f64; 4]],
    profile: &mut Profile,
) -> Option<FixedGridCarry> {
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
        charge1: vec![[0.0; 4]; devices.len()],
        charge2: vec![[0.0; 4]; devices.len()],
        converged_streak: 1,
        failures: 0,
        first_failure: None,
    };
    for (position, evaluation) in workspace.evaluation_batch.iter().copied().enumerate() {
        carry.charge1[position] = evaluation.charges;
        carry.charge2[position] = evaluation.charges;
        if options.record_device_history {
            device_currents[position] = evaluation.currents;
            device_charges[position] = evaluation.charges;
        }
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
pub fn resync_evaluator<E: Evaluator>(
    devices: &[Device],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace,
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
pub fn advance_fixed_grid<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    workspace: &mut FixedGridWorkspace,
    states: &mut [Vec<f64>],
    times: &[f64],
    inputs: Waveforms<'_>,
    options: Options,
    samples: core::ops::Range<usize>,
    carry: &mut FixedGridCarry,
    device_currents: &mut [[f64; 4]],
    device_charges: &mut [[f64; 4]],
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
        linearization,
    } = workspace;
    let FixedGridCarry {
        charge1,
        charge2,
        converged_streak,
        failures,
        first_failure,
    } = carry;
    let predictor_enabled = options.gear2 && newton_seed_predictor_enabled();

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
        if !fill_history_terms(
            circuit,
            &mut [],
            &states[sample - 1],
            input_previous,
            0,
            history,
        ) || !fill_history_terms(
            circuit,
            &mut [],
            history2_state,
            input_previous2,
            0,
            history2,
        ) {
            if options.profile {
                profile.failed_steps.push(sample);
            }
            *first_failure = Some(sample);
            return false;
        };
        state.clone_from(&states[sample - 1]);
        if predictor_enabled
            && sample >= 2
            && *converged_streak >= 2
            && predict_newton_seed(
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
                    for terminal_row in 0..4 {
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
                            let offset = terminal_row * 4 + terminal_col;
                            system.add_jacobian(
                                row,
                                column,
                                evaluation.conductance[offset]
                                    + coefficients[0] * evaluation.capacitance[offset],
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
            let mut finite = true;
            for value in &system.residual[..circuit.node_count] {
                if !value.is_finite() {
                    finite = false;
                    break;
                }
                peak = peak.max(value.abs());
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
        for (position, evaluation) in evaluation_batch.iter().copied().enumerate() {
            charge2[position] = charge1[position];
            charge1[position] = evaluation.charges;
            if options.record_device_history {
                let offset = sample * devices.len() + position;
                device_currents[offset] = evaluation.currents;
                device_charges[offset] = evaluation.charges;
            }
        }
        if let Some(record) = linearization.as_mut() {
            record.record(sample, circuit, devices, evaluator, terminal_batch,
                          evaluation_batch, options.gmin);
        }
    }
    true
}

/// Adaptive variable-step Gear2 using a charge-history defect LTE estimate.
pub fn solve_adaptive_gear2<E: Evaluator>(
    circuit: &CircuitProblem,
    devices: &[Device],
    evaluator: &mut E,
    initial: &[f64],
    source_times: &[f64],
    source_inputs: Waveforms<'_>,
    options: AdaptiveOptions,
) -> AdaptiveResult {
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
            device_currents: Vec::new(),
            device_charges: Vec::new(),
            coefficients: Vec::new(),
            accepted_steps: 0,
            rejected_steps: 0,
            trial_solves: 0,
            profile: Profile::default(),
        };
    }

    let planner = integrator::StepPlanner::new(
        source_times,
        stimulus::critical_times(source_times, source_inputs),
        options.max_step,
    );
    let start = planner.start();
    let min_step = planner.min_step();
    let mut step = if options.initial_step > 0.0 {
        options.initial_step
    } else {
        planner.startup_step(source_times, integrator::BSIM_STARTUP_FRACTION)
    };
    if step <= 0.0 || !step.is_finite() {
        step = planner.span() / 100.0;
    }
    step = step.min(planner.max_step());
    let restart_step = step;
    let predictor_enabled = newton_seed_predictor_enabled();

    let capacity = source_times.len().max(16);
    let mut times = Vec::with_capacity(capacity);
    let mut states = Vec::with_capacity(capacity);
    let mut input_history = Vec::with_capacity(capacity);
    let mut coefficients_history = Vec::with_capacity(capacity);
    let mut device_currents = Vec::with_capacity(capacity.saturating_mul(devices.len()));
    let mut device_charges = Vec::with_capacity(capacity.saturating_mul(devices.len()));
    let mut current = initial.to_vec();
    let mut previous2 = initial.to_vec();
    let mut previous3 = initial.to_vec();
    let mut input_current = stimulus::inputs_at_time(source_times, source_inputs, start);
    let mut input_previous2 = input_current.clone();
    let mut current_time = start;
    let mut previous_step = -1.0;
    let mut previous2_step = -1.0;
    let mut previous_accepted_error = None;
    let mut follows_rejection = false;
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut trial_solves = 0usize;
    let mut profile = Profile::default();
    let evaluator_indices: Vec<usize> = devices
        .iter()
        .map(|device| device.evaluator_index)
        .collect();
    let mut terminal_batch = vec![[0.0; 4]; devices.len()];
    let mut evaluation_batch = vec![Evaluation::default(); devices.len()];
    let mut candidate = current.clone();
    // Sparse above the threshold like the fixed-grid path. The factor-once /
    // solve-again pattern this loop needs goes through
    // `DenseSystem::factor_neg_rhs` + `solve_with_factors`, which dispatch on
    // the storage rather than reaching into `jacobian`.
    let mut system = DenseSystem::new_auto(circuit.size);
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
            device_currents,
            device_charges,
            coefficients: coefficients_history,
            accepted_steps,
            rejected_steps,
            trial_solves,
            profile,
        };
    }
    let mut current_charges: Vec<[f64; 4]> = evaluation_batch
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
            device_currents,
            device_charges,
            coefficients: coefficients_history,
            accepted_steps,
            rejected_steps,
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
    for evaluation in &evaluation_batch {
        device_currents.push(evaluation.currents);
        device_charges.push(evaluation.charges);
    }

    while accepted_steps + rejected_steps < options.max_steps && !planner.is_done(current_time) {
        let Some(planned) = planner.propose(current_time, step, previous_step) else {
            break;
        };
        step = planned;

        if previous_step <= 0.0 {
            // Startup or post-restart: no BDF history exists, so the
            // charge-defect estimator is undefined and this trial used to be
            // accepted blind at whatever size `restart_step` happened to be --
            // right after a clock edge, the stiffest moment of the window.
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
                &mut terminal_batch,
                &mut evaluation_batch,
                &mut system,
                &mut pivots,
                &mut profile,
            );
            let full_state = candidate.clone();

            let mut mid_state = Vec::new();
            let mut mid_evaluations = Vec::new();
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
                    &mut terminal_batch,
                    &mut evaluation_batch,
                    &mut system,
                    &mut pivots,
                    &mut profile,
                );
                if mid_converged {
                    mid_state = candidate.clone();
                    mid_evaluations = evaluation_batch.clone();
                }
            }
            let mid_history = if mid_converged {
                history_for(circuit, &mid_state, &input_mid)
            } else {
                None
            };
            let mid_charges: Vec<[f64; 4]> = mid_evaluations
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
                    &mut terminal_batch,
                    &mut evaluation_batch,
                    &mut system,
                    &mut pivots,
                    &mut profile,
                );
            }
            if !end_converged {
                rejected_steps += 1;
                follows_rejection = true;
                if options.newton.profile {
                    profile.newton_rejections += 1;
                }
                step = integrator::rejected_step(step, f64::INFINITY, true).max(min_step);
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
            let error = projected_lte_wrms(
                &correction,
                &candidate,
                &current,
                circuit.node_count,
                options.reltol,
                options.voltage_abstol,
            );
            if error > ADAPTIVE_ACCEPT_WRMS {
                rejected_steps += 1;
                follows_rejection = true;
                if options.newton.profile {
                    profile.lte_rejections += 1;
                }
                step = integrator::rejected_step(step, error, false).max(min_step);
                continue;
            }

            // Commit the midpoint sample.
            previous3_charges.clone_from(&previous2_charges);
            previous3.clone_from(&previous2);
            previous2.clone_from(&current);
            previous2_charges.clone_from(&current_charges);
            current.clone_from(&mid_state);
            current_charges.clone_from(&mid_charges);
            history3.clone_from(&history2);
            history2.clone_from(&history_current);
            history_current = mid_history;
            input_previous2.clone_from(&input_current);
            input_current = input_mid;
            current_time = midpoint;
            accepted_steps += 1;
            times.push(current_time);
            states.push(current.clone());
            input_history.push(input_current.clone());
            coefficients_history.push(integrator::backward_euler_scaled(half));
            for evaluation in &mid_evaluations {
                device_currents.push(evaluation.currents);
                device_charges.push(evaluation.charges);
            }

            // Commit the endpoint sample.
            previous3_charges.clone_from(&previous2_charges);
            previous3.clone_from(&previous2);
            previous2.clone_from(&current);
            previous2_charges.clone_from(&current_charges);
            std::mem::swap(&mut current, &mut candidate);
            for (charges, evaluation) in current_charges.iter_mut().zip(&evaluation_batch) {
                *charges = evaluation.charges;
            }
            history3.clone_from(&history2);
            history2.clone_from(&history_current);
            history_current = end_history;
            input_previous2.clone_from(&input_current);
            input_current = input_now;
            current_time = endpoint;
            accepted_steps += 1;
            times.push(current_time);
            states.push(current.clone());
            input_history.push(input_current.clone());
            coefficients_history.push(integrator::gear2_or_be_scaled(half, half));
            for evaluation in &evaluation_batch {
                device_currents.push(evaluation.currents);
                device_charges.push(evaluation.charges);
            }

            let hit_critical = planner.hit_critical(current_time);
            if hit_critical {
                previous2.clone_from(&current);
                previous3.clone_from(&current);
                previous2_charges.clone_from(&current_charges);
                previous3_charges.clone_from(&current_charges);
                history2.clone_from(&history_current);
                history3.clone_from(&history_current);
                input_previous2.clone_from(&input_current);
                previous_step = -1.0;
                previous2_step = -1.0;
                previous_accepted_error = None;
                step = restart_step.min(planner.max_step());
            } else {
                previous2_step = half;
                previous_step = half;
                let next = integrator::pi_accepted_step(
                    half,
                    error,
                    previous_accepted_error,
                    follows_rejection,
                );
                previous_accepted_error = Some(error.max(ADAPTIVE_ERR_FLOOR));
                step = next;
            }
            follows_rejection = false;
            continue;
        }

        let endpoint = current_time + step;
        let input_now = stimulus::inputs_at_time(source_times, source_inputs, endpoint);
        let coefficients = integrator::gear2_or_be_scaled(step, previous_step);
        candidate.clone_from(&current);
        if predictor_enabled
            && previous_step > 0.0
            && predict_adaptive_newton_seed(
                &mut candidate,
                &current,
                &previous2,
                &previous3,
                &input_now,
                &input_current,
                &input_previous2,
                step,
                previous_step,
                previous2_step,
            )
            && options.newton.profile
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
            &mut terminal_batch,
            &mut evaluation_batch,
            &mut system,
            &mut pivots,
            &mut profile,
        );
        if !converged {
            rejected_steps += 1;
            follows_rejection = true;
            if options.newton.profile {
                profile.newton_rejections += 1;
            }
            step = integrator::rejected_step(step, f64::INFINITY, true).max(min_step);
            continue;
        }
        let Some(candidate_history) = history_for(circuit, &candidate, &input_now) else {
            break;
        };
        let defect_weights =
            charge_defect_weights(step, previous_step, previous2_step, coefficients);
        let error = if let Some(weights) = defect_weights {
            if options.newton.profile {
                profile.lte_estimates += 1;
            }
            let estimate = charge_defect_lte(
                circuit,
                devices,
                &candidate,
                &current,
                &evaluation_batch,
                &current_charges,
                &previous2_charges,
                &previous3_charges,
                &candidate_history,
                &history_current,
                &history2,
                &history3,
                weights,
                options,
                &mut system,
                &pivots,
            );
            if estimate.is_some() && options.newton.profile {
                profile.lte_linear_solves += 1;
            }
            estimate.unwrap_or(f64::INFINITY)
        } else {
            0.0
        };
        if defect_weights.is_none() || error <= ADAPTIVE_ACCEPT_WRMS {
            current_time = endpoint;
            accepted_steps += 1;
            previous3_charges.clone_from(&previous2_charges);
            previous3.clone_from(&previous2);
            previous2.clone_from(&current);
            previous2_charges.clone_from(&current_charges);
            std::mem::swap(&mut current, &mut candidate);
            for (charges, evaluation) in current_charges.iter_mut().zip(&evaluation_batch) {
                *charges = evaluation.charges;
            }
            history3.clone_from(&history2);
            history2.clone_from(&history_current);
            history_current = candidate_history;
            input_previous2.clone_from(&input_current);
            input_current = input_now;
            times.push(current_time);
            states.push(current.clone());
            input_history.push(input_current.clone());
            coefficients_history.push(coefficients);
            for evaluation in &evaluation_batch {
                device_currents.push(evaluation.currents);
                device_charges.push(evaluation.charges);
            }

            let hit_critical = planner.hit_critical(current_time);
            if hit_critical {
                previous2.clone_from(&current);
                previous3.clone_from(&current);
                previous2_charges.clone_from(&current_charges);
                previous3_charges.clone_from(&current_charges);
                history2.clone_from(&history_current);
                history3.clone_from(&history_current);
                input_previous2.clone_from(&input_current);
                previous_step = -1.0;
                previous2_step = -1.0;
                previous_accepted_error = None;
            } else {
                previous2_step = previous_step;
                previous_step = step;
            }
            step = if hit_critical {
                restart_step.min(planner.max_step())
            } else if defect_weights.is_some() {
                let next = integrator::pi_accepted_step(
                    step,
                    error,
                    previous_accepted_error,
                    follows_rejection,
                );
                previous_accepted_error = Some(error.max(ADAPTIVE_ERR_FLOOR));
                next
            } else {
                step
            };
            follows_rejection = false;
        } else {
            rejected_steps += 1;
            follows_rejection = true;
            if options.newton.profile {
                profile.lte_rejections += 1;
            }
            step = integrator::rejected_step(step, error, false).max(min_step);
        }
    }

    AdaptiveResult {
        completed: planner.is_done(current_time),
        times,
        states,
        inputs: input_history,
        device_currents,
        device_charges,
        coefficients: coefficients_history,
        accepted_steps,
        rejected_steps,
        trial_solves,
        profile,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_evaluation(terminals: [f64; 4]) -> Evaluation {
        let current = terminals[0] - terminals[2];
        let mut conductance = [0.0; 16];
        conductance[0] = 1.0;
        conductance[2] = -1.0;
        conductance[8] = -1.0;
        conductance[10] = 1.0;
        Evaluation {
            currents: [current, 0.0, -current, 0.0],
            conductance,
            ..Evaluation::default()
        }
    }

    struct LinearEvaluator;

    impl Evaluator for LinearEvaluator {
        fn evaluate(&mut self, _index: usize, terminals: [f64; 4]) -> Option<Evaluation> {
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

    impl Evaluator for WarmStartEvaluator {
        fn evaluate(&mut self, _index: usize, terminals: [f64; 4]) -> Option<Evaluation> {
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

    impl Evaluator for BatchOnlyEvaluator {
        fn evaluate(&mut self, _index: usize, _terminals: [f64; 4]) -> Option<Evaluation> {
            panic!("fixed-grid transient fell back to scalar device evaluation")
        }

        fn evaluate_batch(
            &mut self,
            indices: &[usize],
            terminals: &[[f64; 4]],
            evaluations: &mut [Evaluation],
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

    fn linear_problem() -> (CircuitProblem, Vec<Device>) {
        let circuit = CircuitProblem {
            node_count: 1,
            size: 1,
            devices: Vec::new(),
            resistors: Vec::new(),
            capacitors: Vec::new(),
            current_sources: Vec::new(),
            dynamic_current_sources: Vec::new(),
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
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
            devices: Vec::new(),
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
                    record_device_history: false,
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
                    record_device_history: false,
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
            record_device_history: false,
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
            let mut sink: [[f64; 4]; 0] = [];
            let mut sink2: [[f64; 4]; 0] = [];
            let initial_inputs = waveforms.sample(0).unwrap();
            let mut carry = begin_fixed_grid(
                &devices,
                &mut LinearEvaluator,
                &mut workspace,
                &[1.0],
                &initial_inputs,
                settings,
                &mut sink,
                &mut sink2,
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
                    &mut sink,
                    &mut sink2,
                    &mut profile,
                ));
            }
            assert_eq!(states, whole.states, "split at {split} drifted");
            assert_eq!(carry.failures(), whole.failures);
        }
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
            let mut sink: [[f64; 4]; 0] = [];
            let mut sink2: [[f64; 4]; 0] = [];
            let initial_inputs = waveforms.sample(0).unwrap();
            let mut carry = begin_fixed_grid(
                &devices,
                &mut evaluator,
                &mut workspace,
                &[1.0],
                &initial_inputs,
                settings,
                &mut sink,
                &mut sink2,
                &mut profile,
            )
            .unwrap();
            let mut advance = |evaluator: &mut WarmStartEvaluator,
                               workspace: &mut FixedGridWorkspace,
                               states: &mut Vec<Vec<f64>>,
                               carry: &mut FixedGridCarry,
                               profile: &mut Profile,
                               range: core::ops::Range<usize>| {
                assert!(advance_fixed_grid(
                    &circuit, &devices, evaluator, workspace, states, &times, waveforms, settings,
                    range, carry, &mut sink, &mut sink2, profile,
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
        let devices: Vec<Device> = Vec::new();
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
        assert_eq!(result.profile.bsim_evaluations, 3);
        assert_eq!(result.profile.bsim_batches, 3);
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
        let mut solve_options = options(4, true);
        solve_options.record_device_history = true;
        let result = solve_fixed_grid(
            &circuit,
            &devices,
            &mut evaluator,
            &[1.0],
            &[0.0, 1.0],
            waveforms,
            solve_options,
        );

        assert!(result.completed);
        assert_eq!(evaluator.calls, 3);
        assert_eq!(result.profile.bsim_batches, evaluator.calls);
        assert_eq!(result.profile.bsim_evaluations, evaluator.calls);
        assert_eq!(
            result.device_currents,
            vec![[1.0, 0.0, -1.0, 0.0], [0.0; 4]]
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
        assert_eq!(failed.profile.bsim_evaluations, 3);
        assert_eq!(failed.profile.bsim_batches, 3);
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
        assert_eq!(disabled.profile.bsim_evaluations, 0);
        assert_eq!(disabled.profile.bsim_batches, 0);
        assert!(disabled.profile.failed_steps.is_empty());
    }

    #[test]
    fn gear2_predictor_extrapolates_variable_step_state() {
        let mut state = [0.0, 0.0];
        assert!(predict_newton_seed(
            &mut state,
            &[2.0, -1.0],
            &[1.0, -0.5],
            &[0.6],
            &[0.4],
            &[0.3],
            2.0,
            1.0,
        ));
        assert_eq!(state, [4.0, -2.0]);
    }

    #[test]
    fn gear2_predictor_rejects_input_edges_and_extreme_step_growth() {
        let previous = [2.0];
        let previous2 = [1.0];
        let mut edge_state = previous;
        assert!(!predict_newton_seed(
            &mut edge_state,
            &previous,
            &previous2,
            &[1.0],
            &[0.0],
            &[0.0],
            1.0,
            1.0,
        ));
        assert_eq!(edge_state, previous);

        let mut growth_state = previous;
        assert!(!predict_newton_seed(
            &mut growth_state,
            &previous,
            &previous2,
            &[],
            &[],
            &[],
            5.0,
            1.0,
        ));
        assert_eq!(growth_state, previous);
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
            .peak_normalized(&[1e-6, 0.0], &state, 2)
            .expect("finite");
        assert!((peak - 1e-6 / 9.1e-6).abs() < 1e-9, "{peak}");
        assert!(peak > budget.fraction, "rail node is not yet converged");
        let peak = budget
            .peak_normalized(&[0.0, 1e-6], &state, 2)
            .expect("finite");
        assert!((peak - 10.0).abs() < 1e-9, "{peak}");

        // The old absolute criterion stopped both nodes at the same 3e-8 V.
        // That is 0.0033 of the rail node's budget -- 30x past where this
        // criterion stops -- but 0.3 of the zero node's, which is 3x looser
        // than this criterion allows. The weighted rule is not uniformly
        // cheaper: it moves effort to the node that still needs it.
        let rail_only = budget
            .peak_normalized(&[3e-8, 0.0], &state, 2)
            .expect("finite");
        assert!(
            rail_only < budget.fraction,
            "rail node converged: {rail_only}"
        );
        let zero_only = budget
            .peak_normalized(&[0.0, 3e-8], &state, 2)
            .expect("finite");
        assert!(
            zero_only > budget.fraction,
            "zero node not yet: {zero_only}"
        );

        // A non-finite update is reported, never silently accepted.
        assert!(
            budget
                .peak_normalized(&[f64::NAN, 0.0], &state, 2)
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
                record_device_history: false,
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
    fn adaptive_predictor_uses_quadratic_history_and_linear_fallback() {
        // Samples of x=t^2 at t=2,1,0 extrapolate exactly to x(3)=9.
        let mut quadratic = [0.0];
        assert!(predict_adaptive_newton_seed(
            &mut quadratic,
            &[4.0],
            &[1.0],
            &[0.0],
            &[],
            &[],
            &[],
            1.0,
            1.0,
            1.0,
        ));
        assert_eq!(quadratic, [9.0]);

        // A restart has no third step yet, so retain the valid linear seed.
        let mut fallback = [0.0];
        assert!(predict_adaptive_newton_seed(
            &mut fallback,
            &[4.0],
            &[1.0],
            &[0.0],
            &[],
            &[],
            &[],
            1.0,
            1.0,
            -1.0,
        ));
        assert_eq!(fallback, [7.0]);
    }

    #[test]
    fn adaptive_gear2_returns_nonuniform_history_and_profile() {
        let (circuit, devices) = linear_problem();
        let waveforms = Waveforms::new(&[], 0, 3).unwrap();
        let result = solve_adaptive_gear2(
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
                    record_device_history: true,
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
        );

        assert!(result.completed);
        assert_eq!(result.times.first().copied(), Some(0.0));
        assert_eq!(result.times.last().copied(), Some(1.0));
        assert!(result.times.windows(2).all(|pair| pair[1] > pair[0]));
        assert_eq!(result.accepted_steps, result.times.len() - 1);
        assert_eq!(result.coefficients.len(), result.times.len());
        assert_eq!(result.states.len(), result.times.len());
        assert_eq!(result.inputs.len(), result.times.len());
        assert_eq!(
            result.device_currents.len(),
            result.times.len() * devices.len()
        );
        assert_eq!(
            result.device_charges.len(),
            result.times.len() * devices.len()
        );
        // A startup/restart trial solves the step whole plus twice as halves,
        // so trials can exceed the accept/reject decision count.
        assert!(
            result.trial_solves >= result.accepted_steps + result.rejected_steps,
            "trials {} < decisions {}",
            result.trial_solves,
            result.accepted_steps + result.rejected_steps
        );
        assert!(result.profile.newton_iterations > 0);
        assert!(result.profile.bsim_batches > 0);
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
            charge_defect_weights(2.0, 2.0, 2.0, integrator::gear2_or_be_scaled(2.0, 2.0)).unwrap();
        let expected = [1.0 / 6.0, -0.5, 0.5, -1.0 / 6.0];
        for (actual, expected) in weights.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14);
        }
        assert!(weights.into_iter().sum::<f64>().abs() < 1e-14);
    }

    #[test]
    fn projected_lte_excludes_algebraic_branch_currents() {
        let correction = [1e-7, 1.0e-3];
        let state = [0.5, 1.0e-3];
        let previous = [0.5, -1.0e-3];
        let error = projected_lte_wrms(&correction, &state, &previous, 1, 1e-4, 1e-6);

        assert!(error < ADAPTIVE_ACCEPT_WRMS);
    }
}
