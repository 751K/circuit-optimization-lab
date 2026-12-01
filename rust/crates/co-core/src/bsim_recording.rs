//! Per-sample recorders for the four-terminal compact-model transients.
//!
//! Every BSIM transient driver -- the fixed grid ([`super::bsim_transient::
//! solve_fixed_grid_recording`]), adaptive Gear2 ([`super::bsim_transient::
//! solve_adaptive_gear2_recording`]) and the SAR continuation
//! ([`crate::sar::run_conversion`]) -- hands each accepted sample to one
//! [`Recording`] as a [`Sample`]. What gets kept is a [`RecordSpec`], not a
//! property of the driver, so every recorder works on every driver and a new
//! recorder is written once:
//!
//! * [`DeviceHistory`] -- each device's terminal currents and charges;
//! * [`TerminalSinks`] -- weighted sums of terminal currents (conduction plus
//!   the integrator's charge derivative), e.g. rail and source currents,
//!   without any per-device history;
//! * [`Linearization`] -- the circuit-level small-signal `G`/`C`, input
//!   couplings and device noise the integrator converged on, packed at the
//!   topology's structural nonzeros.
//!
//! Recording is by sample index and overwrites: a driver that rolls back and
//! re-solves samples (the SAR continuation does around every decision) simply
//! records them again. [`Recorder::finish`] sizes every buffer to the final
//! sample count.

use crate::bsim_transient::{Device, Evaluation, Evaluator};
use crate::mna::Term;
use crate::transient::Problem as CircuitProblem;

/// One accepted sample, as a driver hands it to the recorders.
#[derive(Clone, Copy, Debug)]
pub struct Sample<'a, const N: usize> {
    /// Accepted-sample index (a grid index on the fixed grid).
    pub index: usize,
    pub time: f64,
    pub state: &'a [f64],
    pub inputs: &'a [f64],
    /// The step's scaled integration coefficients `[a0, a1, a2]`
    /// (`dq/dt ~ a0 q_k + a1 q_{k-1} + a2 q_{k-2}`); zero at the first sample.
    pub coefficients: [f64; 3],
    /// Each device's node voltages (`[d, g, s, b]` for a BSIM4 device).
    pub terminals: &'a [[f64; N]],
    /// Each device's I/G/Q/C at the accepted state.
    pub evaluations: &'a [Evaluation<N>],
    /// The device charges at the two previous samples the coefficients act on.
    pub charge1: &'a [[f64; N]],
    pub charge2: &'a [[f64; N]],
}

/// What a recorder may read besides the sample: the circuit and its devices.
#[derive(Clone, Copy, Debug)]
pub struct RecordEnv<'a, const N: usize> {
    pub circuit: &'a CircuitProblem,
    pub devices: &'a [Device<N>],
    pub gmin: f64,
}

/// Something that keeps a per-sample record of a transient.
pub trait Recorder {
    /// Record `sample`, overwriting whatever an earlier solve of the same
    /// index left. `evaluator` is the solve's own (for extra model queries
    /// such as noise, at the sample's terminals).
    fn record<const N: usize, E: Evaluator<N>>(
        &mut self,
        env: &RecordEnv<'_, N>,
        evaluator: &mut E,
        sample: &Sample<'_, N>,
    );

    /// Size every buffer to exactly `samples` rows.
    fn finish(&mut self, samples: usize);
}

/// A `(device position, device node (d g s b for BSIM4), column, weight)` tap of
/// [`TerminalSinks`].
pub type Tap = (usize, usize, usize, f64);

/// A request for a [`Linearization`].
#[derive(Clone, Debug, Default)]
pub struct LinearizationSpec {
    /// Also record each device's drain-source `[white, flicker]` PSD here.
    pub noise_frequency: Option<f64>,
    /// Waveform-input indices whose coupling is recorded, in column order.
    pub inputs: Vec<usize>,
}

/// What to record during a transient; see the module docs.
#[derive(Clone, Debug, Default)]
pub struct RecordSpec {
    pub device_history: bool,
    /// `(columns, taps)`
    pub terminal_sinks: Option<(usize, Vec<Tap>)>,
    pub linearization: Option<LinearizationSpec>,
}

impl RecordSpec {
    /// Check the request against a circuit with `devices` devices and
    /// `inputs` waveform inputs.
    pub fn validate(&self, devices: usize, nodes: usize, inputs: usize) -> Result<(), String> {
        if let Some((columns, taps)) = &self.terminal_sinks {
            let bad = taps.iter().any(|&(device, terminal, column, weight)| {
                device >= devices || terminal >= nodes || column >= *columns || !weight.is_finite()
            });
            if bad {
                return Err(
                    "terminal_sinks taps must be (device < devices, node < device nodes, \
                            column < columns, finite weight)"
                        .into(),
                );
            }
        }
        if let Some(spec) = &self.linearization {
            if spec
                .noise_frequency
                .is_some_and(|f| !(f.is_finite() && f > 0.0))
            {
                return Err("noise_frequency must be positive and finite".into());
            }
            if spec.inputs.iter().any(|&i| i >= inputs) {
                return Err("linearization inputs must be waveform-input indices".into());
            }
        }
        Ok(())
    }
}

/// The recorders a [`RecordSpec`] asked for, filled by a solve.
#[derive(Clone, Debug, Default)]
pub struct Recording {
    pub device_history: Option<DeviceHistory>,
    pub terminal_sinks: Option<TerminalSinks>,
    pub linearization: Option<Linearization>,
}

impl Recording {
    /// Empty recorders for `spec`, with room for `samples` rows (a hint: they
    /// grow as needed).
    pub fn new<const N: usize>(
        spec: &RecordSpec,
        circuit: &CircuitProblem,
        devices: &[Device<N>],
        samples: usize,
    ) -> Self {
        Self {
            device_history: spec
                .device_history
                .then(|| DeviceHistory::new(devices.len(), N, samples)),
            terminal_sinks: spec
                .terminal_sinks
                .as_ref()
                .map(|(columns, taps)| TerminalSinks::new(*columns, taps.clone(), samples)),
            linearization: spec.linearization.as_ref().map(|lin| {
                Linearization::with_inputs(
                    circuit,
                    devices,
                    samples,
                    lin.noise_frequency,
                    lin.inputs.clone(),
                )
            }),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.device_history.is_none()
            && self.terminal_sinks.is_none()
            && self.linearization.is_none()
    }
}

impl Recorder for Recording {
    fn record<const N: usize, E: Evaluator<N>>(
        &mut self,
        env: &RecordEnv<'_, N>,
        evaluator: &mut E,
        sample: &Sample<'_, N>,
    ) {
        if let Some(r) = self.device_history.as_mut() {
            r.record(env, evaluator, sample);
        }
        if let Some(r) = self.terminal_sinks.as_mut() {
            r.record(env, evaluator, sample);
        }
        if let Some(r) = self.linearization.as_mut() {
            r.record(env, evaluator, sample);
        }
    }

    fn finish(&mut self, samples: usize) {
        if let Some(r) = self.device_history.as_mut() {
            r.finish(samples);
        }
        if let Some(r) = self.terminal_sinks.as_mut() {
            r.finish(samples);
        }
        if let Some(r) = self.linearization.as_mut() {
            r.finish(samples);
        }
    }
}

/// Row `index` of a row-major buffer with `width` columns, grown if needed.
fn row_mut(buffer: &mut Vec<f64>, width: usize, index: usize) -> &mut [f64] {
    let end = (index + 1) * width;
    if buffer.len() < end {
        buffer.resize(end, 0.0);
    }
    &mut buffer[index * width..end]
}

/// Each device's terminal currents and charges at every sample
/// (sample-major, then device-major).
#[derive(Clone, Debug, Default)]
pub struct DeviceHistory {
    pub devices: usize,
    /// Nodes per device (4 for BSIM4).
    pub nodes: usize,
    /// Row-major `samples x devices x nodes`.
    pub currents: Vec<f64>,
    pub charges: Vec<f64>,
}

impl DeviceHistory {
    pub fn new(devices: usize, nodes: usize, samples: usize) -> Self {
        Self {
            devices,
            nodes,
            currents: Vec::with_capacity(samples * devices * nodes),
            charges: Vec::with_capacity(samples * devices * nodes),
        }
    }
}

impl Recorder for DeviceHistory {
    fn record<const N: usize, E: Evaluator<N>>(
        &mut self,
        _env: &RecordEnv<'_, N>,
        _evaluator: &mut E,
        sample: &Sample<'_, N>,
    ) {
        debug_assert_eq!(self.nodes, N);
        let width = self.devices * N;
        let currents = row_mut(&mut self.currents, width, sample.index);
        for (k, evaluation) in sample.evaluations.iter().enumerate() {
            currents[k * N..(k + 1) * N].copy_from_slice(&evaluation.currents);
        }
        let charges = row_mut(&mut self.charges, width, sample.index);
        for (k, evaluation) in sample.evaluations.iter().enumerate() {
            charges[k * N..(k + 1) * N].copy_from_slice(&evaluation.charges);
        }
    }

    fn finish(&mut self, samples: usize) {
        let width = self.devices * self.nodes;
        self.currents.resize(samples * width, 0.0);
        self.charges.resize(samples * width, 0.0);
    }
}

/// Per-sample weighted sums of device terminal currents, so a caller that only
/// needs rail / source currents keeps no per-device history.
///
/// A terminal's current at sample `k` is its conduction current plus the
/// integrator's charge derivative, `I_k + (a0 Q_k + a1 Q_{k-1} + a2 Q_{k-2})`
/// with the step's own scaled coefficients (zero at the first sample) -- the
/// same arithmetic, in the same order, as reconstructing it from a
/// [`DeviceHistory`].
#[derive(Clone, Debug, Default)]
pub struct TerminalSinks {
    pub columns: usize,
    /// Applied in order.
    pub taps: Vec<Tap>,
    /// Row-major `samples x columns`.
    pub values: Vec<f64>,
}

impl TerminalSinks {
    pub fn new(columns: usize, taps: Vec<Tap>, samples: usize) -> Self {
        Self {
            columns,
            taps,
            values: Vec::with_capacity(samples * columns),
        }
    }
}

impl Recorder for TerminalSinks {
    fn record<const N: usize, E: Evaluator<N>>(
        &mut self,
        _env: &RecordEnv<'_, N>,
        _evaluator: &mut E,
        sample: &Sample<'_, N>,
    ) {
        let [a0, a1, a2] = sample.coefficients;
        let row = row_mut(&mut self.values, self.columns, sample.index);
        row.iter_mut().for_each(|x| *x = 0.0);
        for &(device, terminal, column, weight) in &self.taps {
            let evaluation = &sample.evaluations[device];
            let total = evaluation.currents[terminal]
                + (a0 * evaluation.charges[terminal]
                    + a1 * sample.charge1[device][terminal]
                    + a2 * sample.charge2[device][terminal]);
            row[column] += weight * total;
        }
    }

    fn finish(&mut self, samples: usize) {
        self.values.resize(samples * self.columns, 0.0);
    }
}

/// Which linearization matrix a stamp lands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mat {
    G,
    C,
}

/// Every circuit-level small-signal stamp at one sample: devices (their
/// solved rows x solved columns), linear elements, ideal-source rows and gmin,
/// as `put(matrix, row, column, value)` in a fixed order. With zero-valued
/// evaluations it enumerates the structural nonzeros.
fn stamp_linearization<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluations: &[Evaluation<N>],
    gmin: f64,
    mut put: impl FnMut(Mat, usize, usize, f64),
) {
    for (device, evaluation) in devices.iter().zip(evaluations) {
        for (tr, row) in device.rows.iter().enumerate() {
            let Some(row) = *row else { continue };
            for (tc, column) in device.rows.iter().enumerate() {
                let Some(column) = *column else { continue };
                put(Mat::G, row, column, evaluation.conductance[tr][tc]);
                put(Mat::C, row, column, evaluation.capacitance[tr][tc]);
            }
        }
    }
    let mut pair = |m: Mat, a: Option<usize>, b: Option<usize>, v: f64| {
        if let Some(a) = a {
            put(m, a, a, v);
            if let Some(b) = b {
                put(m, a, b, -v);
            }
        }
        if let Some(b) = b {
            put(m, b, b, v);
            if let Some(a) = a {
                put(m, b, a, -v);
            }
        }
    };
    for r in &circuit.resistors {
        pair(Mat::G, r.ai, r.bi, r.conductance);
    }
    for cap in &circuit.capacitors {
        pair(Mat::C, cap.ai, cap.bi, cap.capacitance);
    }
    let mut g = |row: usize, column: usize, v: f64| put(Mat::G, row, column, v);
    for s in &circuit.voltage_sources {
        if let Some(p) = s.pi {
            g(p, s.branch, 1.0);
            g(s.branch, p, 1.0);
        }
        if let Some(q) = s.qi {
            g(q, s.branch, -1.0);
            g(s.branch, q, -1.0);
        }
    }
    for s in &circuit.vccs {
        for (row, sign) in [(s.pi, -1.0), (s.qi, 1.0)] {
            let Some(row) = row else { continue };
            if let Some(cp) = s.cpi {
                g(row, cp, sign * s.gm);
            }
            if let Some(cn) = s.cni {
                g(row, cn, -sign * s.gm);
            }
        }
    }
    for s in &circuit.vcvs {
        if let Some(p) = s.pi {
            g(p, s.branch, 1.0);
            g(s.branch, p, 1.0);
        }
        if let Some(q) = s.qi {
            g(q, s.branch, -1.0);
            g(s.branch, q, -1.0);
        }
        if let Some(cp) = s.cpi {
            g(s.branch, cp, -s.mu);
        }
        if let Some(cn) = s.cni {
            g(s.branch, cn, s.mu);
        }
    }
    for s in &circuit.cccs {
        if let Some(p) = s.pi {
            g(p, s.control_branch, -s.beta);
        }
        if let Some(q) = s.qi {
            g(q, s.control_branch, s.beta);
        }
    }
    for s in &circuit.ccvs {
        if let Some(p) = s.pi {
            g(p, s.branch, 1.0);
            g(s.branch, p, 1.0);
        }
        if let Some(q) = s.qi {
            g(q, s.branch, -1.0);
            g(s.branch, q, -1.0);
        }
        g(s.branch, s.control_branch, -s.gamma);
    }
    for row in 0..circuit.node_count {
        g(row, row, gmin);
    }
}

/// The input-coupling stamps: d(KCL residual)/d(input) into `G` and
/// d(charge)/d(input) into `C`, as `put(matrix, row, input column, value)`
/// for the waveform inputs listed in `inputs` (column order).
fn stamp_input_coupling<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluations: &[Evaluation<N>],
    inputs: &[usize],
    mut put: impl FnMut(Mat, usize, usize, f64),
) {
    let col = |term: Term| -> Option<usize> {
        (term.kind == 1)
            .then(|| inputs.iter().position(|&i| i == term.reference))
            .flatten()
    };
    for (device, evaluation) in devices.iter().zip(evaluations) {
        for (tr, row) in device.rows.iter().enumerate() {
            let Some(row) = *row else { continue };
            for tc in 0..N {
                if let Some(j) = col(device.terms[tc]) {
                    put(Mat::G, row, j, evaluation.conductance[tr][tc]);
                    put(Mat::C, row, j, evaluation.capacitance[tr][tc]);
                }
            }
        }
    }
    // a two-terminal element of value v between a and b: d/d(va) of
    // residual(ai) is +v and of residual(bi) is -v; the b side mirrors.
    let mut two = |m: Mat, a: Term, b: Term, ai: Option<usize>, bi: Option<usize>, v: f64| {
        for (term, sign) in [(a, 1.0), (b, -1.0)] {
            let Some(j) = col(term) else { continue };
            if let Some(r) = ai {
                put(m, r, j, sign * v);
            }
            if let Some(r) = bi {
                put(m, r, j, -(sign * v));
            }
        }
    };
    for r in &circuit.resistors {
        two(Mat::G, r.a, r.b, r.ai, r.bi, r.conductance);
    }
    for c in &circuit.capacitors {
        two(Mat::C, c.a, c.b, c.ai, c.bi, c.capacitance);
    }
    for s in &circuit.vccs {
        for (term, sign) in [(s.cp, 1.0), (s.cn, -1.0)] {
            let Some(j) = col(term) else { continue };
            if let Some(r) = s.pi {
                put(Mat::G, r, j, -(sign * s.gm));
            }
            if let Some(r) = s.qi {
                put(Mat::G, r, j, sign * s.gm);
            }
        }
    }
    for s in &circuit.vcvs {
        for (term, v) in [(s.a, 1.0), (s.b, -1.0), (s.cp, -s.mu), (s.cn, s.mu)] {
            if let Some(j) = col(term) {
                put(Mat::G, s.branch, j, v);
            }
        }
    }
    for s in &circuit.ccvs {
        for (term, v) in [(s.a, 1.0), (s.b, -1.0)] {
            if let Some(j) = col(term) {
                put(Mat::G, s.branch, j, v);
            }
        }
    }
    for s in &circuit.voltage_sources {
        if let Some(j) = s
            .input_index
            .and_then(|index| inputs.iter().position(|&i| i == index))
        {
            put(Mat::G, s.branch, j, -1.0);
        }
    }
    for s in &circuit.dynamic_current_sources {
        if let Some(j) = inputs.iter().position(|&i| i == s.input_index) {
            if let Some(r) = s.pi {
                put(Mat::G, r, j, 1.0);
            }
            if let Some(r) = s.qi {
                put(Mat::G, r, j, -1.0);
            }
        }
    }
}

/// One packed matrix stack of a [`Linearization`]: the values at the fixed
/// structural positions `index` (flat row-major in `rows x cols`) per sample.
#[derive(Clone, Debug, Default)]
pub struct PackedStack {
    pub rows: usize,
    pub cols: usize,
    /// Sorted flat positions that any sample can make nonzero.
    pub index: Vec<usize>,
    /// samples * index.len()
    pub values: Vec<f64>,
    /// Dense rows x cols scratch the sample is stamped into before packing.
    scratch: Vec<f64>,
}

impl PackedStack {
    fn new(rows: usize, cols: usize, mask: &[bool], samples: usize) -> Self {
        let index: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
        Self {
            rows,
            cols,
            values: Vec::with_capacity(samples * index.len()),
            index,
            scratch: vec![0.0; rows * cols],
        }
    }

    fn clear(&mut self) {
        self.scratch.iter_mut().for_each(|x| *x = 0.0);
    }

    fn add(&mut self, row: usize, col: usize, v: f64) {
        self.scratch[row * self.cols + col] += v;
    }

    fn pack(&mut self, sample: usize) {
        let out = row_mut(&mut self.values, self.index.len(), sample);
        for (o, &i) in out.iter_mut().zip(&self.index) {
            *o = self.scratch[i];
        }
    }

    fn finish(&mut self, samples: usize) {
        self.values.resize(samples * self.index.len(), 0.0);
    }

    /// Sample `k` as a dense row-major `rows x cols` matrix.
    pub fn dense(&self, k: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.rows * self.cols];
        let nnz = self.index.len();
        for (&i, &v) in self.index.iter().zip(&self.values[k * nnz..(k + 1) * nnz]) {
            out[i] = v;
        }
        out
    }
}

/// The circuit-level small-signal record: at every sample the conductance `G`
/// and capacitance `C` (`size x size`; devices, linear elements, ideal-source
/// rows and gmin), the coupling of selected waveform inputs (`Gin`, `Cin`,
/// `size x inputs`: d(KCL residual)/d(input) and d(charge)/d(input), so a
/// small input step obeys (G + sC) dx = -(Gin + s Cin) du) and, when a noise
/// frequency is set, each device's drain-source white and flicker PSD. This is
/// exactly the linearization the integrator converged on, so an LTV noise or
/// small-signal analysis needs no device re-evaluation.
///
/// The matrices are stored packed ([`PackedStack`]): the topology fixes which
/// entries can ever be nonzero, so only those are kept per sample. The packed
/// values are bit-identical to dense stamping.
#[derive(Clone, Debug, Default)]
pub struct Linearization {
    pub size: usize,
    pub devices: usize,
    pub noise_frequency: Option<f64>,
    pub conductance: PackedStack,
    pub capacitance: PackedStack,
    /// samples * devices; empty without a noise frequency
    pub noise_white: Vec<f64>,
    pub noise_flicker: Vec<f64>,
    pub inputs: Vec<usize>,
    pub input_conductance: PackedStack,
    pub input_capacitance: PackedStack,
    /// false when a noise evaluation failed (the noise record is then partial)
    pub noise_ok: bool,
}

impl Linearization {
    pub fn new<const N: usize>(
        circuit: &CircuitProblem,
        devices: &[Device<N>],
        samples: usize,
        noise_frequency: Option<f64>,
    ) -> Self {
        Self::with_inputs(circuit, devices, samples, noise_frequency, Vec::new())
    }

    pub fn with_inputs<const N: usize>(
        circuit: &CircuitProblem,
        devices: &[Device<N>],
        samples: usize,
        noise_frequency: Option<f64>,
        inputs: Vec<usize>,
    ) -> Self {
        let (n, ni) = (circuit.size, inputs.len());
        let zero = vec![Evaluation::default(); devices.len()];
        let (mut gm, mut cm) = (vec![false; n * n], vec![false; n * n]);
        stamp_linearization(circuit, devices, &zero, 0.0, |m, r, c, _| match m {
            Mat::G => gm[r * n + c] = true,
            Mat::C => cm[r * n + c] = true,
        });
        let (mut gim, mut cim) = (vec![false; n * ni], vec![false; n * ni]);
        stamp_input_coupling(circuit, devices, &zero, &inputs, |m, r, j, _| match m {
            Mat::G => gim[r * ni + j] = true,
            Mat::C => cim[r * ni + j] = true,
        });
        let noise = || {
            if noise_frequency.is_some() {
                Vec::with_capacity(samples * devices.len())
            } else {
                Vec::new()
            }
        };
        Self {
            size: n,
            devices: devices.len(),
            noise_frequency,
            conductance: PackedStack::new(n, n, &gm, samples),
            capacitance: PackedStack::new(n, n, &cm, samples),
            noise_white: noise(),
            noise_flicker: noise(),
            input_conductance: PackedStack::new(n, ni, &gim, samples),
            input_capacitance: PackedStack::new(n, ni, &cim, samples),
            inputs,
            noise_ok: true,
        }
    }
}

impl Recorder for Linearization {
    fn record<const N: usize, E: Evaluator<N>>(
        &mut self,
        env: &RecordEnv<'_, N>,
        evaluator: &mut E,
        sample: &Sample<'_, N>,
    ) {
        let (circuit, devices) = (env.circuit, env.devices);
        let (g, c) = (&mut self.conductance, &mut self.capacitance);
        g.clear();
        c.clear();
        stamp_linearization(
            circuit,
            devices,
            sample.evaluations,
            env.gmin,
            |m, r, col, v| match m {
                Mat::G => g.add(r, col, v),
                Mat::C => c.add(r, col, v),
            },
        );
        g.pack(sample.index);
        c.pack(sample.index);
        if !self.inputs.is_empty() {
            let (gi, ci) = (&mut self.input_conductance, &mut self.input_capacitance);
            gi.clear();
            ci.clear();
            stamp_input_coupling(
                circuit,
                devices,
                sample.evaluations,
                &self.inputs,
                |m, r, j, v| match m {
                    Mat::G => gi.add(r, j, v),
                    Mat::C => ci.add(r, j, v),
                },
            );
            gi.pack(sample.index);
            ci.pack(sample.index);
        }
        if let Some(frequency) = self.noise_frequency {
            let base = sample.index * self.devices;
            row_mut(&mut self.noise_white, self.devices, sample.index);
            row_mut(&mut self.noise_flicker, self.devices, sample.index);
            for (position, device) in devices.iter().enumerate() {
                match evaluator.noise_ds(
                    device.evaluator_index,
                    sample.terminals[position],
                    frequency,
                ) {
                    Some([white, flicker]) => {
                        self.noise_white[base + position] = white;
                        self.noise_flicker[base + position] = flicker;
                    }
                    None => self.noise_ok = false,
                }
            }
        }
    }

    fn finish(&mut self, samples: usize) {
        for stack in [
            &mut self.conductance,
            &mut self.capacitance,
            &mut self.input_conductance,
            &mut self.input_capacitance,
        ] {
            stack.finish(samples);
        }
        if self.noise_frequency.is_some() {
            self.noise_white.resize(samples * self.devices, 0.0);
            self.noise_flicker.resize(samples * self.devices, 0.0);
        }
    }
}
