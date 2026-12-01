//! Transient bindings: BDF rows, the circuit problem, and the device-family
//! transient problem every family shares.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::c_abi::OK;
use crate::convert::CapacitorRecord;
use crate::convert::CccsRecord;
use crate::convert::CcvsRecord;
use crate::convert::CurrentSourceRecord;
use crate::convert::DynamicSourceRecord;
use crate::convert::ResistorRecord;
use crate::convert::TermRecord;
use crate::convert::VccsRecord;
use crate::convert::VcvsRecord;
use crate::convert::VoltageSourceRecord;
use crate::convert::core_error;
use crate::convert::optional_index;
use crate::convert::required;
use crate::convert::rows_into_array2;
use crate::convert::term;
use crate::devices::otft_params;
use crate::recording;
use co_bsim4::CoBsim4;
use co_core::{integrator, mna, otft, otft_va, transient, transient_engine};

/// Per-sample BDF derivative rows for a fixed time grid.
///
/// One shared rule for every engine: row 0 is `[0, 0, 0]`, row 1 is backward
/// Euler, later rows use variable-step BDF2 unless the step grew past twice
/// its predecessor. `scaled=True` returns rows with the `1/h` factor applied
/// (the BSIM convention); `scaled=False` returns the dimensionless rows the
/// LTI PSS/PAC companion maps consume.
#[pyfunction]
#[pyo3(signature = (times, integration_method="gear2", scaled=true))]
pub(crate) fn integration_rows<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<'py, f64>,
    integration_method: &str,
    scaled: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let gear2 = match integration_method {
        "be" => false,
        "gear2" | "bdf2" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown integration method {other:?}"
            )));
        }
    };
    let times = times
        .as_slice()
        .map_err(|_| PyValueError::new_err("times must be a contiguous float64 array"))?;
    let rows = if scaled {
        transient_engine::fixed_grid_integration_coefficients(times, gear2)
    } else {
        integrator::integration_rows_dimensionless(times, gear2)
    }
    .ok_or_else(|| {
        PyValueError::new_err("integration times must be finite and strictly increasing")
    })?;
    rows_into_array2(
        py,
        rows.into_iter().map(|values| values.to_vec()).collect(),
        3,
        "integration rows",
    )
}

/// An immutable circuit: linear elements, sources and controlled sources as
/// compiled MNA records. Transistors are added by `DeviceTransientProblem`
/// (transient / DC) or by the campaign templates; the `devices` records here
/// are the condensed-OTFT records the compiled campaigns still read.
#[pyclass(frozen)]
pub(crate) struct CircuitProblem {
    pub(crate) problem: transient::Problem,
}

pub(crate) struct RustBsimEvaluator {
    workspace: co_bsim4::EvalBatchWorkspace,
    /// Per device: its handle is also used by another device, so the handle's
    /// last evaluation may belong to that one (noise then re-evaluates first).
    shared: Vec<bool>,
}

const _: () = {
    assert!(
        std::mem::size_of::<transient_engine::Evaluation<4>>()
            == std::mem::size_of::<co_bsim4::EvalBatchResult>()
    );
    assert!(
        std::mem::align_of::<transient_engine::Evaluation<4>>()
            == std::mem::align_of::<co_bsim4::EvalBatchResult>()
    );
};

impl RustBsimEvaluator {
    /// # Safety
    ///
    /// Handles must be non-zero and live for this evaluator's lifetime. Repeated
    /// handles are permitted; the workspace serializes each repeated group.
    pub(crate) unsafe fn new(handles: Vec<usize>) -> Self {
        unsafe { Self::new_with_final_load_tolerance(handles, 0.0) }
    }

    /// # Safety
    ///
    /// Same handle lifetime and exclusivity contract as [`Self::new`].
    pub(crate) unsafe fn new_with_final_load_tolerance(
        handles: Vec<usize>,
        final_load_tolerance: f64,
    ) -> Self {
        unsafe { Self::new_with_transient_tolerances(handles, final_load_tolerance, 0.0) }
    }

    /// # Safety
    ///
    /// Same handle lifetime and exclusivity contract as [`Self::new`].
    pub(crate) unsafe fn new_with_transient_tolerances(
        handles: Vec<usize>,
        final_load_tolerance: f64,
        bypass_voltage_tolerance: f64,
    ) -> Self {
        let shared = handles
            .iter()
            .map(|h| handles.iter().filter(|other| *other == h).count() > 1)
            .collect();
        Self {
            workspace: unsafe {
                co_bsim4::EvalBatchWorkspace::new_with_transient_tolerances(
                    handles,
                    final_load_tolerance,
                    bypass_voltage_tolerance,
                )
            },
            shared,
        }
    }
}

impl transient_engine::Evaluator<4> for RustBsimEvaluator {
    fn noise_ds(
        &mut self,
        index: usize,
        terminals: [f64; 4],
        frequency_hz: f64,
    ) -> Option<[f64; 2]> {
        let handle = self.workspace.handle(index)? as *mut CoBsim4;
        if self.shared.get(index).copied().unwrap_or(true) {
            self.evaluate(index, terminals)?;
        }
        let (mut tr, mut ti, mut fr, mut fi) = ([0.0; 16], [0.0; 16], [0.0; 16], [0.0; 16]);
        let status = unsafe {
            co_bsim4::noise(
                handle,
                frequency_hz,
                tr.as_mut_ptr(),
                ti.as_mut_ptr(),
                fr.as_mut_ptr(),
                fi.as_mut_ptr(),
            )
        };
        (status == OK && tr[0].is_finite() && fr[0].is_finite()).then_some([tr[0] - fr[0], fr[0]])
    }

    fn evaluate(
        &mut self,
        index: usize,
        terminals: [f64; 4],
    ) -> Option<transient_engine::Evaluation<4>> {
        let handle = self.workspace.handle(index)? as *mut CoBsim4;
        let mut evaluation = transient_engine::Evaluation::<4>::default();
        let status = unsafe {
            co_bsim4::eval_vp_transient(
                handle,
                terminals.as_ptr(),
                evaluation.currents.as_mut_ptr(),
                evaluation.conductance.as_flattened_mut().as_mut_ptr(),
                evaluation.charges.as_mut_ptr(),
                evaluation.capacitance.as_flattened_mut().as_mut_ptr(),
            )
        };
        (status == OK).then_some(evaluation)
    }

    fn evaluate_batch(
        &mut self,
        indices: &[usize],
        terminals: &[[f64; 4]],
        evaluations: &mut [transient_engine::Evaluation<4>],
    ) -> transient_engine::BatchStatus {
        let count = indices.len();
        if count != terminals.len()
            || count != evaluations.len()
            || count != self.workspace.len()
            || indices
                .iter()
                .copied()
                .enumerate()
                .any(|(position, index)| position != index)
        {
            return transient_engine::BatchStatus::default();
        }
        if count == 0 {
            return transient_engine::BatchStatus {
                completed: true,
                attempted: 0,
            };
        }
        // The problem constructor rejects null handles, and the Python wrappers
        // retain ownership until this detached solve returns. The workspace
        // serializes repeated cached handles within one worker.
        // Both structs are repr(C) with the same four array fields in the same
        // order, so the solver's persistent result array is a valid output view.
        let result_slots = unsafe {
            std::slice::from_raw_parts_mut(
                evaluations.as_mut_ptr().cast::<co_bsim4::EvalBatchResult>(),
                evaluations.len(),
            )
        };
        let status = unsafe {
            co_bsim4::eval_batch_into_transient(&mut self.workspace, terminals, result_slots)
        };
        if status != OK {
            return transient_engine::BatchStatus {
                completed: false,
                attempted: count,
            };
        }
        transient_engine::BatchStatus {
            completed: true,
            attempted: count,
        }
    }

    /// DC-Newton eval (D6 acLoad-skip): skip the small-signal capacitance/charge
    /// extraction unless `CIRCUIT_BSIM4_FULL_EVAL` forces the full path. `solve_dc`
    /// consumes only currents+conductance, which are bit-for-bit identical.
    fn evaluate_dc(
        &mut self,
        index: usize,
        terminals: [f64; 4],
    ) -> Option<transient_engine::Evaluation<4>> {
        let handle = self.workspace.handle(index)? as *mut CoBsim4;
        let mut evaluation = transient_engine::Evaluation::<4>::default();
        let status = unsafe {
            co_bsim4::eval_vp_dc_transient(
                handle,
                terminals.as_ptr(),
                evaluation.currents.as_mut_ptr(),
                evaluation.conductance.as_flattened_mut().as_mut_ptr(),
                evaluation.charges.as_mut_ptr(),
                evaluation.capacitance.as_flattened_mut().as_mut_ptr(),
                co_bsim4::full_eval_forced(),
            )
        };
        (status == OK).then_some(evaluation)
    }
}

/// One device family's devices and model data, all solved by the shared
/// `transient_engine` through that family's `Evaluator`.
#[derive(Clone)]
enum Family {
    /// Four-terminal native BSIM4 devices on caller-owned handles.
    Bsim4 {
        devices: Vec<transient_engine::Device<4>>,
        handles: Vec<usize>,
    },
    /// Verilog-A OTFTs (`co_core::otft_va`): three terminals, three internal
    /// nodes and two `ddt` unknowns per device.
    Otft {
        devices: Vec<transient_engine::Device<{ otft_va::NODES }>>,
        params: Vec<otft::Params>,
        /// Empty, or one entry per device when channel noise is requested.
        noise: Vec<otft_va::NoiseConstants>,
    },
}

/// Unknowns each OTFT adds to the circuit (`d1 s1 gate1 xs xd`).
const OTFT_INTERNAL: usize = otft_va::NODES - 3;

/// Run `$body` with `$devices` / `$evaluator` bound to the family's devices and
/// evaluator. The body is compiled once per family, so the engine is
/// monomorphised per device type with no dispatch in its loops.
macro_rules! with_family {
    ($family:expr, $tolerances:expr, |$devices:ident, $evaluator:ident| $body:expr) => {
        match $family {
            Family::Bsim4 {
                devices: $devices,
                handles,
            } => {
                let (final_load, bypass) = $tolerances;
                // The constructor rejects null handles; Python owns them
                // through the solve.
                let mut $evaluator = unsafe {
                    RustBsimEvaluator::new_with_transient_tolerances(handles, final_load, bypass)
                };
                $body
            }
            Family::Otft {
                devices: $devices,
                params,
                noise,
            } => {
                let mut $evaluator = otft_va::OtftEvaluator {
                    params: &params,
                    noise: &noise,
                };
                $body
            }
        }
    };
}

/// A circuit and its devices for the shared transient / DC engine.
///
/// Python sees the circuit's own unknowns (`outer_size`: nodes then branch
/// currents). Device-internal unknowns live between the nodes and the branch
/// currents of the solved system; states are expanded on the way in and
/// compressed on the way out, so they never cross the boundary.
#[pyclass(frozen)]
pub(crate) struct DeviceTransientProblem {
    circuit: transient::Problem,
    family: Family,
    outer_nodes: usize,
    outer_size: usize,
}

/// The fixed-grid solve result handed to Python (see `solve_fixed_grid`):
/// `(completed, states, failures, first_failure, newton_iterations,
/// device_evaluations, device_batches, gear2_predictor_steps, failed_steps,
/// recording)` with `recording` the `record=` result dict (`recording.rs`).
type FixedGridTuple<'py> = (
    bool,
    Bound<'py, PyArray2<f64>>,
    usize,
    i64,
    usize,
    usize,
    usize,
    usize,
    Vec<usize>,
    Bound<'py, PyDict>,
);

fn parse_gear2(integration_method: &str) -> PyResult<bool> {
    match integration_method {
        "be" => Ok(false),
        "gear2" | "bdf2" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "unknown integration method {other:?}"
        ))),
    }
}

fn parse_devices<const N: usize>(
    records: Vec<(Vec<TermRecord>, Vec<i64>)>,
    family: &str,
) -> PyResult<Vec<transient_engine::Device<N>>> {
    records
        .into_iter()
        .enumerate()
        .map(|(index, (terms, rows))| {
            if terms.len() != N || rows.len() != N {
                return Err(PyValueError::new_err(format!(
                    "each {family} device needs {N} terms and rows"
                )));
            }
            let mut device = transient_engine::Device {
                terms: [term((2, 0, 0.0)); N],
                rows: [None; N],
                evaluator_index: index,
            };
            for k in 0..N {
                device.terms[k] = term(terms[k]);
                device.rows[k] = optional_index(rows[k])?;
            }
            Ok(device)
        })
        .collect()
}

fn devices_valid<const N: usize>(
    circuit: &transient::Problem,
    devices: &[transient_engine::Device<N>],
) -> bool {
    devices.iter().all(|device| {
        device
            .terms
            .iter()
            .all(|value| value.is_valid(circuit.node_count, true))
            && device
                .rows
                .iter()
                .flatten()
                .all(|index| *index < circuit.node_count)
    })
}

/// Evaluate every device once at `state` and append its `G`/`C` rows (and
/// channel noise) in slot order; `Some(position)` names a device that failed.
#[allow(clippy::too_many_arguments)]
fn small_signal_rows<const N: usize, E: transient_engine::Evaluator<N>>(
    devices: &[transient_engine::Device<N>],
    evaluator: &mut E,
    state: &[f64],
    inputs: &[f64],
    noise_frequency: Option<f64>,
    g: &mut Vec<f64>,
    c: &mut Vec<f64>,
    currents: &mut Vec<f64>,
    mut noise: Option<&mut Vec<f64>>,
) -> Option<usize> {
    for (position, device) in devices.iter().enumerate() {
        let mut values = [0.0; N];
        for (slot, term) in device.terms.iter().enumerate() {
            match term.resolve(state, inputs) {
                Some(value) => values[slot] = value,
                None => return Some(position),
            }
        }
        let evaluation = match evaluator.evaluate(device.evaluator_index, values) {
            Some(evaluation) => evaluation,
            None => return Some(position),
        };
        for row in 0..N {
            g.extend_from_slice(&evaluation.conductance[row]);
            c.extend_from_slice(&evaluation.capacitance[row]);
        }
        currents.extend_from_slice(&evaluation.currents);
        if let (Some(out), Some(f)) = (noise.as_deref_mut(), noise_frequency) {
            match evaluator.noise_ds(device.evaluator_index, values, f) {
                Some(pair) => out.extend_from_slice(&pair),
                None => return Some(position),
            }
        }
    }
    None
}

/// Terminal-reduced small-signal records (see
/// [`transient_engine::reduce_to_terminals`]), appended point by point.
#[derive(Default)]
struct TerminalRecords {
    g: Vec<f64>,
    c: Vec<f64>,
    currents: Vec<f64>,
    saturation: Vec<f64>,
    values: Vec<f64>,
}

impl TerminalRecords {
    fn push<const N: usize, E: transient_engine::Evaluator<N>>(
        &mut self,
        evaluator: &mut E,
        index: usize,
        values: [f64; N],
        terminals: usize,
    ) -> bool {
        let Some(evaluation) = evaluator.evaluate(index, values) else {
            return false;
        };
        let Some((g, c)) = transient_engine::reduce_to_terminals(&evaluation, terminals) else {
            return false;
        };
        self.g.extend_from_slice(&g);
        self.c.extend_from_slice(&c);
        self.currents
            .extend_from_slice(&evaluation.currents[..terminals]);
        self.saturation.extend_from_slice(
            &evaluator
                .saturation(index, values)
                .unwrap_or([f64::NAN, f64::NAN]),
        );
        self.values.extend_from_slice(&values);
        true
    }
}

/// The slot values of `device` in the expanded `state`.
fn device_values<const N: usize>(
    device: &transient_engine::Device<N>,
    state: &[f64],
    inputs: &[f64],
) -> Option<[f64; N]> {
    let mut values = [0.0; N];
    for (slot, term) in device.terms.iter().enumerate() {
        values[slot] = term.resolve(state, inputs)?;
    }
    Some(values)
}

/// `device` at each row of `rows` (terminal voltages, `terminals` per row):
/// its internal unknowns re-solved at DC with the terminals held, starting
/// from its slots in `state` and then from the previous row.
fn sweep_terminals<const N: usize, E: transient_engine::Evaluator<N>>(
    device: &transient_engine::Device<N>,
    evaluator: &mut E,
    state: &[f64],
    inputs: &[f64],
    terminals: usize,
    rows: &[f64],
    out: &mut TerminalRecords,
) -> bool {
    let Some(mut values) = device_values(device, state, inputs) else {
        return false;
    };
    let internal: Vec<usize> = (terminals..N)
        .filter(|&slot| device.rows[slot].is_some())
        .collect();
    for row in rows.chunks_exact(terminals) {
        values[..terminals].copy_from_slice(row);
        let settled = transient_engine::settle_device(
            evaluator,
            device.evaluator_index,
            &mut values,
            &internal,
            transient_engine::SettleOptions::default(),
        );
        if settled != Some(true) || !out.push(evaluator, device.evaluator_index, values, terminals)
        {
            return false;
        }
    }
    true
}

impl DeviceTransientProblem {
    /// Terminals per device: `(d, g, s, b)` for BSIM4, `(d, g, s)` for the
    /// OTFT (whose other slots are internal unknowns).
    fn terminal_count(&self) -> usize {
        match self.family {
            Family::Bsim4 { .. } => 4,
            Family::Otft { .. } => 3,
        }
    }

    fn record_nodes(&self) -> usize {
        match self.family {
            Family::Bsim4 { .. } => 4,
            Family::Otft { .. } => otft_va::NODES,
        }
    }

    fn device_count(&self) -> usize {
        match &self.family {
            Family::Bsim4 { devices, .. } => devices.len(),
            Family::Otft { devices, .. } => devices.len(),
        }
    }

    /// A circuit-sized state with every internal unknown filled in: seeded
    /// from the terminals (OTFT `d1 = d`, `s1 = s`, `gate1 = gate`, `ddt`
    /// unknowns zero), then solved at DC with the terminals held, so a solve
    /// starts from a consistent device state.
    fn expand(&self, outer: &[f64], inputs: &[f64]) -> PyResult<Vec<f64>> {
        if outer.len() != self.outer_size {
            return Err(PyValueError::new_err(format!(
                "state has {} entries, expected {}",
                outer.len(),
                self.outer_size
            )));
        }
        let extra = self.circuit.size - self.outer_size;
        let mut state = Vec::with_capacity(self.circuit.size);
        state.extend_from_slice(&outer[..self.outer_nodes]);
        state.resize(self.outer_nodes + extra, 0.0);
        state.extend_from_slice(&outer[self.outer_nodes..]);
        if let Family::Otft { devices, .. } = &self.family {
            for device in devices {
                for (internal, terminal) in [
                    (otft_va::D1, otft_va::D),
                    (otft_va::S1, otft_va::S),
                    (otft_va::G1, otft_va::G),
                ] {
                    if let (Some(row), Some(value)) = (
                        device.rows[internal],
                        device.terms[terminal].resolve(&state, inputs),
                    ) {
                        state[row] = value;
                    }
                }
            }
        }
        if extra > 0 {
            let mut settled = state.clone();
            let internal = self.outer_nodes..self.outer_nodes + extra;
            let ok = with_family!(self.family.clone(), (0.0, 0.0), |devices, evaluator| {
                transient_engine::settle_internal_unknowns(
                    &devices,
                    &mut evaluator,
                    &mut settled,
                    inputs,
                    internal,
                    transient_engine::SettleOptions::default(),
                )
            });
            // A block that does not settle keeps its seed; the circuit Newton
            // owns convergence from there.
            if ok {
                state = settled;
            }
        }
        Ok(state)
    }

    /// The circuit's own unknowns of a solved state.
    fn compress(&self, state: &[f64]) -> Vec<f64> {
        let extra = self.circuit.size - self.outer_size;
        let mut outer = Vec::with_capacity(self.outer_size);
        outer.extend_from_slice(&state[..self.outer_nodes]);
        outer.extend_from_slice(&state[self.outer_nodes + extra..]);
        outer
    }

    fn compress_rows(&self, states: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        if self.circuit.size == self.outer_size {
            return states;
        }
        states.iter().map(|state| self.compress(state)).collect()
    }

    fn check_tolerances(
        final_load_tolerance: f64,
        model_bypass_tolerance: f64,
        voltage_tolerance: f64,
    ) -> PyResult<()> {
        if !final_load_tolerance.is_finite() || !(0.0..=1.0e-12).contains(&final_load_tolerance) {
            return Err(PyValueError::new_err(
                "final_load_tolerance must be finite and within [0, 1e-12] V",
            ));
        }
        if !model_bypass_tolerance.is_finite()
            || !(0.0..=voltage_tolerance).contains(&model_bypass_tolerance)
        {
            return Err(PyValueError::new_err(
                "model_bypass_tolerance must be finite and within \
                 [0, voltage_tolerance] V",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl DeviceTransientProblem {
    /// Native BSIM4 devices: `devices` are `(terms[4], rows[4])` in
    /// `(d, g, s, b)` order, one non-null handle each.
    #[staticmethod]
    fn bsim4(
        circuit: PyRef<'_, CircuitProblem>,
        devices: Vec<(Vec<TermRecord>, Vec<i64>)>,
        handles: Vec<usize>,
    ) -> PyResult<Self> {
        if devices.len() != handles.len() {
            return Err(PyValueError::new_err(
                "BSIM4 devices and handle arrays must have equal length",
            ));
        }
        let devices = parse_devices::<4>(devices, "BSIM4")?;
        let circuit = circuit.problem.clone();
        if !circuit.validate() || !devices_valid(&circuit, &devices) || handles.contains(&0) {
            return Err(PyValueError::new_err(
                "invalid BSIM4 transient topology or null handle",
            ));
        }
        Ok(Self {
            outer_nodes: circuit.node_count,
            outer_size: circuit.size,
            circuit,
            family: Family::Bsim4 { devices, handles },
        })
    }

    /// Verilog-A OTFTs: `devices` are `(terms[3], rows[3])` in `(d, g, s)`
    /// order and `params` the 16-scalar parameter vector of each. `noise`,
    /// when given, is `(temperature K, CI, w m, l m)` per device for the
    /// channel-noise sources. The internal unknowns are allocated here.
    #[staticmethod]
    #[pyo3(signature = (circuit, devices, params, noise=None))]
    fn otft(
        circuit: PyRef<'_, CircuitProblem>,
        devices: Vec<(Vec<TermRecord>, Vec<i64>)>,
        params: Vec<Vec<f64>>,
        noise: Option<Vec<(f64, f64, f64, f64)>>,
    ) -> PyResult<Self> {
        if devices.len() != params.len() {
            return Err(PyValueError::new_err(
                "OTFT devices and parameter arrays must have equal length",
            ));
        }
        let noise: Vec<otft_va::NoiseConstants> = noise
            .unwrap_or_default()
            .into_iter()
            .map(|(temperature, ci, w_m, l_m)| otft_va::NoiseConstants {
                temperature,
                ci,
                w_m,
                l_m,
            })
            .collect();
        if !noise.is_empty() && noise.len() != devices.len() {
            return Err(PyValueError::new_err(
                "OTFT noise constants must be empty or one per device",
            ));
        }
        let outer = circuit.problem.clone();
        let terminals = parse_devices::<3>(devices, "OTFT")?;
        if !outer.validate() || !devices_valid(&outer, &terminals) {
            return Err(PyValueError::new_err("invalid OTFT transient topology"));
        }
        let params = params
            .into_iter()
            .map(otft_params)
            .collect::<PyResult<Vec<_>>>()?;
        // The internal unknowns join `lte_excluded` (see `Problem::lte_excluded`).
        let circuit = outer.with_internal_unknowns(OTFT_INTERNAL * terminals.len());
        let shifted = |value: mna::Term| {
            if value.kind == 0 && value.reference >= outer.node_count {
                mna::Term {
                    reference: value.reference + (circuit.size - outer.size),
                    ..value
                }
            } else {
                value
            }
        };
        let devices = terminals
            .iter()
            .enumerate()
            .map(|(k, terminal)| {
                let base = outer.node_count + OTFT_INTERNAL * k;
                let mut device = transient_engine::Device {
                    terms: [mna::Term {
                        kind: 0,
                        reference: 0,
                        value: 0.0,
                    }; otft_va::NODES],
                    rows: [None; otft_va::NODES],
                    evaluator_index: k,
                };
                for slot in 0..3 {
                    device.terms[slot] = shifted(terminal.terms[slot]);
                    device.rows[slot] = terminal.rows[slot];
                }
                for (offset, slot) in (3..otft_va::NODES).enumerate() {
                    device.terms[slot].reference = base + offset;
                    device.rows[slot] = Some(base + offset);
                }
                device
            })
            .collect();
        Ok(Self {
            outer_nodes: outer.node_count,
            outer_size: outer.size,
            circuit,
            family: Family::Otft {
                devices,
                params,
                noise,
            },
        })
    }

    /// `(outer unknowns, solved unknowns)`; they differ by the devices'
    /// internal unknowns.
    #[getter]
    fn sizes(&self) -> (usize, usize) {
        (self.outer_size, self.circuit.size)
    }

    #[pyo3(signature = (
        initial, inputs, max_iterations=80,
        reltol=transient_engine::DcOptions::SPECTRE_RELTOL,
        vabstol=transient_engine::DcOptions::SPECTRE_VABSTOL,
        iabstol=transient_engine::DcOptions::SPECTRE_IABSTOL,
        step_limit=0.25, gmin=1e-12
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_dc<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray1<'py, f64>,
        max_iterations: usize,
        reltol: f64,
        vabstol: f64,
        iabstol: f64,
        step_limit: f64,
        gmin: f64,
    ) -> PyResult<(bool, Bound<'py, PyArray1<f64>>, usize, f64)> {
        let initial = initial
            .as_slice()
            .map_err(|_| PyValueError::new_err("initial must be a contiguous float64 array"))?;
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        let initial = self.expand(initial, inputs)?;
        let circuit = self.circuit.clone();
        let family = self.family.clone();
        let result = py.detach(move || {
            with_family!(family, (0.0, 0.0), |devices, evaluator| {
                transient_engine::solve_dc(
                    &circuit,
                    &devices,
                    &mut evaluator,
                    &initial,
                    inputs,
                    transient_engine::DcOptions {
                        max_iterations,
                        reltol,
                        vabstol,
                        iabstol,
                        step_limit,
                        gmin,
                    },
                )
            })
        });
        Ok((
            result.converged,
            self.compress(&result.state).into_pyarray(py),
            result.iterations,
            result.residual_inf,
        ))
    }

    /// The DC operating point the way Spectre searches for it (see
    /// `co_core::transient_engine::solve_dc_homotopy`): Newton from each of
    /// `guesses` (the circuit's own unknowns) in order, then gmin stepping
    /// from each, then source stepping from zero. Returns
    /// `(converged, state, iterations, residual_inf, method, guess_index)`;
    /// `method` is `"newton"`, `"gmin_stepping"` or `"source_stepping"`
    /// (`None` when nothing converged) and `guess_index` the guess the root
    /// came from (`None` for source stepping).
    #[pyo3(signature = (
        guesses, inputs, max_iterations=80,
        reltol=transient_engine::DcOptions::SPECTRE_RELTOL,
        vabstol=transient_engine::DcOptions::SPECTRE_VABSTOL,
        iabstol=transient_engine::DcOptions::SPECTRE_IABSTOL,
        step_limit=0.25, gmin=1e-12, gmin_stepping=true, source_stepping=true
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_dc_homotopy<'py>(
        &self,
        py: Python<'py>,
        guesses: Vec<Vec<f64>>,
        inputs: PyReadonlyArray1<'py, f64>,
        max_iterations: usize,
        reltol: f64,
        vabstol: f64,
        iabstol: f64,
        step_limit: f64,
        gmin: f64,
        gmin_stepping: bool,
        source_stepping: bool,
    ) -> PyResult<(
        bool,
        Bound<'py, PyArray1<f64>>,
        usize,
        f64,
        Option<&'static str>,
        Option<usize>,
    )> {
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        let starts = guesses
            .iter()
            .map(|guess| self.expand(guess, inputs))
            .collect::<PyResult<Vec<_>>>()?;
        let circuit = self.circuit.clone();
        let family = self.family.clone();
        let options = transient_engine::DcOptions {
            max_iterations,
            reltol,
            vabstol,
            iabstol,
            step_limit,
            gmin,
        };
        let homotopy = transient_engine::Homotopy {
            gmin_stepping,
            source_stepping,
        };
        let found = py.detach(|| {
            with_family!(family, (0.0, 0.0), |devices, evaluator| {
                transient_engine::solve_dc_homotopy(
                    &circuit,
                    &devices,
                    &mut evaluator,
                    &starts,
                    inputs,
                    options,
                    homotopy,
                )
            })
        });
        Ok(match found {
            Some(found) => (
                true,
                self.compress(&found.result.state).into_pyarray(py),
                found.result.iterations,
                found.result.residual_inf,
                Some(found.method.name()),
                found.start,
            ),
            None => (
                false,
                vec![0.0; self.outer_size].into_pyarray(py),
                0,
                f64::INFINITY,
                None,
                None,
            ),
        })
    }

    /// Every device's small-signal matrices at a solved DC `state` (the
    /// circuit's own unknowns): internal unknowns are settled with the
    /// terminals held, then each device is evaluated once. Returns
    /// `(slots, G, C, currents, noise)`: `G`/`C` are `(devices, slots, slots)`
    /// flattened in the device's slot order (terminals first, then its
    /// internal unknowns), `currents` `(devices, slots)` the DC current
    /// leaving each slot's node into the device, and `noise`, when
    /// `noise_frequency` is given, `(devices, 2)` drain-source
    /// `[white, flicker]` at that frequency.
    #[pyo3(signature = (state, inputs, noise_frequency=None))]
    #[allow(clippy::type_complexity)]
    fn device_small_signal<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray1<'py, f64>,
        noise_frequency: Option<f64>,
    ) -> PyResult<(
        usize,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Option<Bound<'py, PyArray1<f64>>>,
    )> {
        let state = state
            .as_slice()
            .map_err(|_| PyValueError::new_err("state must be a contiguous float64 array"))?;
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        if let Some(f) = noise_frequency
            && !(f.is_finite() && f > 0.0)
        {
            return Err(PyValueError::new_err(
                "noise_frequency must be positive and finite",
            ));
        }
        let full = self.expand(state, inputs)?;
        let slots = self.record_nodes();
        let count = self.device_count();
        let mut g = Vec::with_capacity(count * slots * slots);
        let mut c = Vec::with_capacity(count * slots * slots);
        let mut currents = Vec::with_capacity(count * slots);
        let mut noise = noise_frequency.map(|_| Vec::with_capacity(2 * count));
        let failed = with_family!(self.family.clone(), (0.0, 0.0), |devices, evaluator| {
            small_signal_rows(
                &devices,
                &mut evaluator,
                &full,
                inputs,
                noise_frequency,
                &mut g,
                &mut c,
                &mut currents,
                noise.as_mut(),
            )
        });
        if let Some(position) = failed {
            return Err(PyValueError::new_err(format!(
                "device {position}: small-signal evaluation failed"
            )));
        }
        Ok((
            slots,
            g.into_pyarray(py),
            c.into_pyarray(py),
            currents.into_pyarray(py),
            noise.map(|n| n.into_pyarray(py)),
        ))
    }

    /// Every device at the DC `state` reduced onto its own terminals (its
    /// internal unknowns eliminated, see
    /// `co_core::transient_engine::reduce_to_terminals`): returns
    /// `(terminals, slots, G, C, currents, saturation, values)` with `G`/`C`
    /// flat `devices x terminals x terminals`, `currents` the DC current
    /// leaving each terminal node into the device, `saturation` the
    /// family's `[vds, vdsat]` (NaN where it defines none) and `values` every
    /// slot's value (internal unknowns included).
    #[allow(clippy::type_complexity)]
    fn terminal_small_signal<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(
        usize,
        usize,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let state = state
            .as_slice()
            .map_err(|_| PyValueError::new_err("state must be a contiguous float64 array"))?;
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        let full = self.expand(state, inputs)?;
        let terminals = self.terminal_count();
        let mut out = TerminalRecords::default();
        let failed = with_family!(self.family.clone(), (0.0, 0.0), |devices, evaluator| {
            devices.iter().position(|device| {
                device_values(device, &full, inputs).is_none_or(|values| {
                    !out.push(&mut evaluator, device.evaluator_index, values, terminals)
                })
            })
        });
        if let Some(position) = failed {
            return Err(PyValueError::new_err(format!(
                "device {position}: terminal small-signal evaluation failed"
            )));
        }
        Ok((
            terminals,
            self.record_nodes(),
            out.g.into_pyarray(py),
            out.c.into_pyarray(py),
            out.currents.into_pyarray(py),
            out.saturation.into_pyarray(py),
            out.values.into_pyarray(py),
        ))
    }

    /// Device `device` at each row of `terminal_values` (`points x
    /// terminals`): its internal unknowns re-solved at DC with the terminals
    /// held (warm-started from its slots in the DC `state`, then from the
    /// previous row), reduced onto its terminals. Returns `(G, C, currents,
    /// saturation, values)` laid out as in `terminal_small_signal`, one entry
    /// per row.
    #[allow(clippy::type_complexity)]
    fn terminal_sweep<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray1<'py, f64>,
        device: usize,
        terminal_values: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let state = state
            .as_slice()
            .map_err(|_| PyValueError::new_err("state must be a contiguous float64 array"))?;
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        let terminals = self.terminal_count();
        if terminal_values.as_array().ncols() != terminals {
            return Err(PyValueError::new_err(format!(
                "terminal_values must have {terminals} columns"
            )));
        }
        let rows = terminal_values.as_slice().map_err(|_| {
            PyValueError::new_err("terminal_values must be a contiguous float64 array")
        })?;
        if device >= self.device_count() {
            return Err(PyValueError::new_err("device index out of range"));
        }
        let full = self.expand(state, inputs)?;
        let mut out = TerminalRecords::default();
        let ok = with_family!(self.family.clone(), (0.0, 0.0), |devices, evaluator| {
            sweep_terminals(
                &devices[device],
                &mut evaluator,
                &full,
                inputs,
                terminals,
                rows,
                &mut out,
            )
        });
        if !ok {
            return Err(PyValueError::new_err(format!(
                "device {device}: terminal sweep did not settle"
            )));
        }
        Ok((
            out.g.into_pyarray(py),
            out.c.into_pyarray(py),
            out.currents.into_pyarray(py),
            out.saturation.into_pyarray(py),
            out.values.into_pyarray(py),
        ))
    }

    /// Fixed-grid solve; `record=` asks for per-sample recorders (see
    /// `recording.rs`), returned as the last tuple entry. Recorders see the
    /// solved system, internal unknowns included.
    #[pyo3(signature = (
        initial, times, inputs, integration_method="be", max_iterations=40,
        voltage_tolerance=1e-8, step_limit=0.25, gmin=1e-12,
        final_load_tolerance=0.0, model_bypass_tolerance=0.0, profile=false,
        record=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_fixed_grid<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        times: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray2<'py, f64>,
        integration_method: &str,
        max_iterations: usize,
        voltage_tolerance: f64,
        step_limit: f64,
        gmin: f64,
        final_load_tolerance: f64,
        model_bypass_tolerance: f64,
        profile: bool,
        record: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<FixedGridTuple<'py>> {
        let gear2 = parse_gear2(integration_method)?;
        let initial = initial
            .as_slice()
            .map_err(|_| PyValueError::new_err("initial must be a contiguous float64 array"))?;
        let times = times
            .as_slice()
            .map_err(|_| PyValueError::new_err("times must be a contiguous float64 array"))?;
        let input_view = inputs.as_array();
        let input_shape = input_view.dim();
        if !input_view.is_standard_layout() {
            return Err(PyValueError::new_err(
                "inputs must be a C-contiguous float64 array",
            ));
        }
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a C-contiguous float64 array"))?;
        let waveforms = transient::Waveforms::new(inputs, input_shape.0, input_shape.1)
            .ok_or_else(|| PyValueError::new_err("invalid inputs shape"))?;
        let first_inputs: Vec<f64> = waveforms.sample(0).unwrap_or_default();
        let initial = self.expand(initial, &first_inputs)?;
        Self::check_tolerances(
            final_load_tolerance,
            model_bypass_tolerance,
            voltage_tolerance,
        )?;
        let circuit = self.circuit.clone();
        let family = self.family.clone();
        let sample_count = times.len();
        let spec = recording::checked_record_spec(
            record,
            self.device_count(),
            self.record_nodes(),
            input_shape.0,
        )?;
        let options = transient_engine::Options {
            gear2,
            max_iterations,
            voltage_tolerance,
            step_limit,
            gmin,
            profile,
        };
        let (result, recording) = py
            .detach(move || {
                with_family!(
                    family,
                    (final_load_tolerance, model_bypass_tolerance),
                    |devices, evaluator| {
                        transient_engine::validate_fixed_grid_input(
                            &circuit, &devices, &initial, times, waveforms,
                        )?;
                        Ok(transient_engine::solve_fixed_grid_recording(
                            &circuit,
                            &devices,
                            &mut evaluator,
                            &initial,
                            times,
                            waveforms,
                            options,
                            &spec,
                        ))
                    }
                )
            })
            .map_err(core_error)?;
        let states = rows_into_array2(
            py,
            self.compress_rows(result.states),
            self.outer_size,
            "transient states",
        )?;
        Ok((
            result.completed,
            states,
            result.failures,
            result.first_failure.map_or(-1, |value| value as i64),
            result.profile.newton_iterations,
            result.profile.device_evaluations,
            result.profile.device_batches,
            result.profile.gear2_predictor_steps,
            result.profile.failed_steps,
            recording::recording_dict(py, recording, sample_count)?,
        ))
    }

    #[pyo3(signature = (times, integration_method="be"))]
    fn fixed_grid_coefficients<'py>(
        &self,
        py: Python<'py>,
        times: PyReadonlyArray1<'py, f64>,
        integration_method: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let gear2 = parse_gear2(integration_method)?;
        let times = times
            .as_slice()
            .map_err(|_| PyValueError::new_err("times must be a contiguous float64 array"))?;
        let coefficients = transient_engine::fixed_grid_integration_coefficients(times, gear2)
            .ok_or_else(|| {
                PyValueError::new_err(
                    "fixed-grid coefficient times must be finite and strictly increasing",
                )
            })?;
        rows_into_array2(
            py,
            coefficients
                .into_iter()
                .map(|values| values.to_vec())
                .collect(),
            3,
            "fixed-grid coefficients",
        )
    }

    #[pyo3(signature = (
        initial, times, inputs, max_step=-1.0, reltol=1e-4,
        voltage_abstol=1e-6, current_abstol=1e-12, max_steps=200000,
        initial_step=-1.0, max_iterations=40, voltage_tolerance=1e-8,
        step_limit=0.25, gmin=1e-12, final_load_tolerance=0.0,
        model_bypass_tolerance=0.0, newton_error_fraction=0.0, profile=false,
        record=None
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_adaptive_gear2<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        times: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray2<'py, f64>,
        max_step: f64,
        reltol: f64,
        voltage_abstol: f64,
        current_abstol: f64,
        max_steps: usize,
        initial_step: f64,
        max_iterations: usize,
        voltage_tolerance: f64,
        step_limit: f64,
        gmin: f64,
        final_load_tolerance: f64,
        model_bypass_tolerance: f64,
        newton_error_fraction: f64,
        profile: bool,
        record: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(
        bool,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
        Bound<'py, PyDict>,
    )> {
        let initial = initial
            .as_slice()
            .map_err(|_| PyValueError::new_err("initial must be a contiguous float64 array"))?;
        let times = times
            .as_slice()
            .map_err(|_| PyValueError::new_err("times must be a contiguous float64 array"))?;
        let input_view = inputs.as_array();
        let input_shape = input_view.dim();
        if !input_view.is_standard_layout() {
            return Err(PyValueError::new_err(
                "inputs must be a C-contiguous float64 array",
            ));
        }
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a C-contiguous float64 array"))?;
        let waveforms = transient::Waveforms::new(inputs, input_shape.0, input_shape.1)
            .ok_or_else(|| PyValueError::new_err("invalid inputs shape"))?;
        let first_inputs: Vec<f64> = waveforms.sample(0).unwrap_or_default();
        let initial = self.expand(initial, &first_inputs)?;
        Self::check_tolerances(
            final_load_tolerance,
            model_bypass_tolerance,
            voltage_tolerance,
        )?;
        // 1.0 would let Newton stop exactly at the error the step controller
        // is about to measure, leaving no margin between the two.
        if !newton_error_fraction.is_finite() || !(0.0..=1.0).contains(&newton_error_fraction) {
            return Err(PyValueError::new_err(
                "newton_error_fraction must be finite and within [0, 1]",
            ));
        }
        let circuit = self.circuit.clone();
        let family = self.family.clone();
        let input_count = input_shape.0;
        let spec = recording::checked_record_spec(
            record,
            self.device_count(),
            self.record_nodes(),
            input_count,
        )?;
        let options = transient_engine::AdaptiveOptions {
            newton: transient_engine::Options {
                gear2: true,
                max_iterations,
                voltage_tolerance,
                step_limit,
                gmin,
                profile,
            },
            max_step,
            reltol,
            voltage_abstol,
            current_abstol,
            max_steps,
            initial_step,
            newton_error_fraction,
        };
        let (result, recording) = py
            .detach(move || {
                with_family!(
                    family,
                    (final_load_tolerance, model_bypass_tolerance),
                    |devices, evaluator| {
                        transient_engine::validate_fixed_grid_input(
                            &circuit, &devices, &initial, times, waveforms,
                        )?;
                        Ok(transient_engine::solve_adaptive_gear2_recording(
                            &circuit,
                            &devices,
                            &mut evaluator,
                            &initial,
                            times,
                            waveforms,
                            options,
                            &spec,
                        ))
                    }
                )
            })
            .map_err(core_error)?;
        let sample_count = result.times.len();
        let states = rows_into_array2(
            py,
            self.compress_rows(result.states),
            self.outer_size,
            "adaptive states",
        )?;
        let accepted_inputs = rows_into_array2(py, result.inputs, input_count, "adaptive inputs")?;
        let coefficients = rows_into_array2(
            py,
            result
                .coefficients
                .into_iter()
                .map(|values| values.to_vec())
                .collect(),
            3,
            "adaptive coefficients",
        )?;
        Ok((
            result.completed,
            result.times.into_pyarray(py),
            states,
            accepted_inputs,
            coefficients,
            (
                result.accepted_steps,
                result.rejected_steps,
                result.trial_solves,
                result.profile.newton_iterations,
                result.profile.device_evaluations,
                result.profile.device_batches,
                result.profile.gear2_predictor_steps,
                result.profile.lte_estimates,
                result.profile.lte_linear_solves,
                result.profile.lte_rejections,
                result.profile.newton_rejections,
            ),
            recording::recording_dict(py, recording, sample_count)?,
        ))
    }
}

#[pymethods]
impl CircuitProblem {
    #[new]
    fn new(spec: &Bound<'_, PyDict>) -> PyResult<Self> {
        let resistors: Vec<ResistorRecord> = required(spec, "resistors")?;
        let capacitors: Vec<CapacitorRecord> = required(spec, "capacitors")?;
        let current_sources: Vec<CurrentSourceRecord> = required(spec, "current_sources")?;
        let dynamic_sources: Vec<DynamicSourceRecord> = required(spec, "dynamic_sources")?;
        let vccs: Vec<VccsRecord> = required(spec, "vccs")?;
        let voltage_sources: Vec<VoltageSourceRecord> = required(spec, "voltage_sources")?;
        let vcvs: Vec<VcvsRecord> = required(spec, "vcvs")?;
        let cccs: Vec<CccsRecord> = required(spec, "cccs")?;
        let ccvs: Vec<CcvsRecord> = required(spec, "ccvs")?;
        let problem = transient::Problem {
            lte_excluded: Vec::new(),
            node_count: required(spec, "node_count")?,
            size: required(spec, "size")?,
            resistors: resistors
                .into_iter()
                .map(|record| {
                    Ok(transient::Resistor {
                        a: term(record.0),
                        b: term(record.1),
                        ai: optional_index(record.2)?,
                        bi: optional_index(record.3)?,
                        conductance: record.4,
                    })
                })
                .collect::<PyResult<_>>()?,
            capacitors: capacitors
                .into_iter()
                .map(|record| {
                    Ok(transient::Capacitor {
                        a: term(record.0),
                        b: term(record.1),
                        ai: optional_index(record.2)?,
                        bi: optional_index(record.3)?,
                        capacitance: record.4,
                    })
                })
                .collect::<PyResult<_>>()?,
            current_sources: current_sources
                .into_iter()
                .map(|record| {
                    Ok(transient::CurrentSource {
                        pi: optional_index(record.0)?,
                        qi: optional_index(record.1)?,
                        value: record.2,
                    })
                })
                .collect::<PyResult<_>>()?,
            dynamic_current_sources: dynamic_sources
                .into_iter()
                .map(|record| {
                    Ok(transient::DynamicCurrentSource {
                        pi: optional_index(record.0)?,
                        qi: optional_index(record.1)?,
                        input_index: record.2,
                    })
                })
                .collect::<PyResult<_>>()?,
            vccs: vccs
                .into_iter()
                .map(|record| {
                    Ok(transient::Vccs {
                        pi: optional_index(record.0)?,
                        qi: optional_index(record.1)?,
                        cp: term(record.2),
                        cn: term(record.3),
                        cpi: optional_index(record.4)?,
                        cni: optional_index(record.5)?,
                        gm: record.6,
                    })
                })
                .collect::<PyResult<_>>()?,
            voltage_sources: voltage_sources
                .into_iter()
                .map(|record| {
                    Ok(transient::VoltageSource {
                        a: term(record.0),
                        b: term(record.1),
                        pi: optional_index(record.2)?,
                        qi: optional_index(record.3)?,
                        branch: record.4,
                        emf: record.5,
                        input_index: optional_index(record.6)?,
                    })
                })
                .collect::<PyResult<_>>()?,
            vcvs: vcvs
                .into_iter()
                .map(|record| {
                    Ok(transient::Vcvs {
                        a: term(record.0),
                        b: term(record.1),
                        cp: term(record.2),
                        cn: term(record.3),
                        pi: optional_index(record.4)?,
                        qi: optional_index(record.5)?,
                        cpi: optional_index(record.6)?,
                        cni: optional_index(record.7)?,
                        branch: record.8,
                        mu: record.9,
                    })
                })
                .collect::<PyResult<_>>()?,
            cccs: cccs
                .into_iter()
                .map(|record| {
                    Ok(transient::Cccs {
                        pi: optional_index(record.0)?,
                        qi: optional_index(record.1)?,
                        control_branch: record.2,
                        beta: record.3,
                    })
                })
                .collect::<PyResult<_>>()?,
            ccvs: ccvs
                .into_iter()
                .map(|record| {
                    Ok(transient::Ccvs {
                        a: term(record.0),
                        b: term(record.1),
                        pi: optional_index(record.2)?,
                        qi: optional_index(record.3)?,
                        branch: record.4,
                        control_branch: record.5,
                        gamma: record.6,
                    })
                })
                .collect::<PyResult<_>>()?,
        };
        problem.try_validate().map_err(core_error)?;
        Ok(Self { problem })
    }
}
