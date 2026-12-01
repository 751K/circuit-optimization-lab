//! Transient bindings: BDF rows and the OTFT / BSIM4 transient problems.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::c_abi::OK;
use crate::convert::CapacitorRecord;
use crate::convert::CccsRecord;
use crate::convert::CcvsRecord;
use crate::convert::CurrentSourceRecord;
use crate::convert::DeviceRecord;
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
use co_core::{bsim_transient, integrator, mna, transient};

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
        bsim_transient::fixed_grid_integration_coefficients(times, gear2)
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

/// Immutable OTFT transient topology. Runtime caches are per solve call.
#[pyclass(frozen)]
pub(crate) struct OtftTransientProblem {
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
        std::mem::size_of::<bsim_transient::Evaluation>()
            == std::mem::size_of::<co_bsim4::EvalBatchResult>()
    );
    assert!(
        std::mem::align_of::<bsim_transient::Evaluation>()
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

impl bsim_transient::Evaluator for RustBsimEvaluator {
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
    ) -> Option<bsim_transient::Evaluation> {
        let handle = self.workspace.handle(index)? as *mut CoBsim4;
        let mut currents = [0.0; 4];
        let mut conductance = [0.0; 16];
        let mut charges = [0.0; 4];
        let mut capacitance = [0.0; 16];
        let status = unsafe {
            co_bsim4::eval_vp_transient(
                handle,
                terminals.as_ptr(),
                currents.as_mut_ptr(),
                conductance.as_mut_ptr(),
                charges.as_mut_ptr(),
                capacitance.as_mut_ptr(),
            )
        };
        (status == OK).then_some(bsim_transient::Evaluation {
            currents,
            conductance,
            charges,
            capacitance,
        })
    }

    fn evaluate_batch(
        &mut self,
        indices: &[usize],
        terminals: &[[f64; 4]],
        evaluations: &mut [bsim_transient::Evaluation],
    ) -> bsim_transient::BatchStatus {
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
            return bsim_transient::BatchStatus::default();
        }
        if count == 0 {
            return bsim_transient::BatchStatus {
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
            return bsim_transient::BatchStatus {
                completed: false,
                attempted: count,
            };
        }
        bsim_transient::BatchStatus {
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
    ) -> Option<bsim_transient::Evaluation> {
        let handle = self.workspace.handle(index)? as *mut CoBsim4;
        let mut currents = [0.0; 4];
        let mut conductance = [0.0; 16];
        let mut charges = [0.0; 4];
        let mut capacitance = [0.0; 16];
        let status = unsafe {
            co_bsim4::eval_vp_dc_transient(
                handle,
                terminals.as_ptr(),
                currents.as_mut_ptr(),
                conductance.as_mut_ptr(),
                charges.as_mut_ptr(),
                capacitance.as_mut_ptr(),
                co_bsim4::full_eval_forced(),
            )
        };
        (status == OK).then_some(bsim_transient::Evaluation {
            currents,
            conductance,
            charges,
            capacitance,
        })
    }
}

/// Non-owning circuit/grid solver for Rust-backed BSIM4 handles.
#[pyclass(frozen)]
pub(crate) struct Bsim4TransientProblem {
    circuit: transient::Problem,
    devices: Vec<bsim_transient::Device>,
    handles: Vec<usize>,
}

/// The fixed-grid BSIM4 solve result handed to Python (see `solve_fixed_grid`):
/// `(completed, states, failures, first_failure, newton_iterations,
/// bsim_evaluations, bsim_batches, gear2_predictor_steps, failed_steps,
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

impl Bsim4TransientProblem {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_fixed_grid<'py>(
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
        let gear2 = match integration_method {
            "be" => false,
            "gear2" | "bdf2" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown BSIM4 integration method {other:?}"
                )));
            }
        };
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
        bsim_transient::validate_fixed_grid_input(
            &self.circuit,
            &self.devices,
            initial,
            times,
            waveforms,
        )
        .map_err(core_error)?;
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
        let circuit = self.circuit.clone();
        let devices = self.devices.clone();
        let handles = self.handles.clone();
        let width = circuit.size;
        let sample_count = times.len();
        let spec = recording::checked_record_spec(record, devices.len(), input_shape.0)?;
        let result = py.detach(move || {
            // Bsim4TransientProblem validates that every handle is non-zero;
            // Python owns them through this solve.
            let mut evaluator = unsafe {
                RustBsimEvaluator::new_with_transient_tolerances(
                    handles,
                    final_load_tolerance,
                    model_bypass_tolerance,
                )
            };
            let options = bsim_transient::Options {
                gear2,
                max_iterations,
                voltage_tolerance,
                step_limit,
                gmin,
                profile,
            };
            bsim_transient::solve_fixed_grid_recording(
                &circuit,
                &devices,
                &mut evaluator,
                initial,
                times,
                waveforms,
                options,
                &spec,
            )
        });
        let (result, recording) = result;
        let states = rows_into_array2(py, result.states, width, "BSIM4 transient states")?;
        Ok((
            result.completed,
            states,
            result.failures,
            result.first_failure.map_or(-1, |value| value as i64),
            result.profile.newton_iterations,
            result.profile.bsim_evaluations,
            result.profile.bsim_batches,
            result.profile.gear2_predictor_steps,
            result.profile.failed_steps,
            recording::recording_dict(py, recording, sample_count)?,
        ))
    }
}

#[pymethods]
impl Bsim4TransientProblem {
    #[new]
    fn new(
        circuit: PyRef<'_, OtftTransientProblem>,
        devices: Vec<(Vec<TermRecord>, Vec<i64>)>,
        handles: Vec<usize>,
    ) -> PyResult<Self> {
        if devices.len() != handles.len() {
            return Err(PyValueError::new_err(
                "BSIM4 devices and handle arrays must have equal length",
            ));
        }
        let devices = devices
            .into_iter()
            .enumerate()
            .map(|(index, (terms, rows))| {
                if terms.len() != 4 || rows.len() != 4 {
                    return Err(PyValueError::new_err(
                        "each BSIM4 transient device needs four terms and rows",
                    ));
                }
                Ok(bsim_transient::Device {
                    terms: [
                        term(terms[0]),
                        term(terms[1]),
                        term(terms[2]),
                        term(terms[3]),
                    ],
                    rows: [
                        optional_index(rows[0])?,
                        optional_index(rows[1])?,
                        optional_index(rows[2])?,
                        optional_index(rows[3])?,
                    ],
                    evaluator_index: index,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut circuit = circuit.problem.clone();
        circuit.devices.clear();
        let valid_devices = devices.iter().all(|device| {
            device
                .terms
                .iter()
                .all(|value| value.is_valid(circuit.node_count, true))
                && device
                    .rows
                    .iter()
                    .flatten()
                    .all(|index| *index < circuit.node_count)
        });
        if !circuit.validate() || !valid_devices || handles.contains(&0) {
            return Err(PyValueError::new_err(
                "invalid BSIM4 transient topology or null handle",
            ));
        }
        Ok(Self {
            circuit,
            devices,
            handles,
        })
    }

    #[pyo3(signature = (
        initial, inputs, max_iterations=80, voltage_tolerance=1e-10,
        step_limit=0.25, gmin=1e-12
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_dc<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray1<'py, f64>,
        max_iterations: usize,
        voltage_tolerance: f64,
        step_limit: f64,
        gmin: f64,
    ) -> PyResult<(bool, Bound<'py, PyArray1<f64>>, usize, f64)> {
        let initial = initial
            .as_slice()
            .map_err(|_| PyValueError::new_err("initial must be a contiguous float64 array"))?;
        let inputs = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
        let circuit = self.circuit.clone();
        let devices = self.devices.clone();
        let handles = self.handles.clone();
        let result = py.detach(move || {
            // Bsim4TransientProblem validates that every handle is non-zero;
            // Python owns them through this solve.
            let mut evaluator = unsafe { RustBsimEvaluator::new(handles) };
            bsim_transient::solve_dc(
                &circuit,
                &devices,
                &mut evaluator,
                initial,
                inputs,
                bsim_transient::DcOptions {
                    max_iterations,
                    voltage_tolerance,
                    step_limit,
                    gmin,
                },
            )
        });
        Ok((
            result.converged,
            result.state.into_pyarray(py),
            result.iterations,
            result.residual_inf,
        ))
    }

    /// Fixed-grid solve; `record=` asks for per-sample recorders (see
    /// `recording.rs`), returned as the last tuple entry.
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
        self.run_fixed_grid(
            py,
            initial,
            times,
            inputs,
            integration_method,
            max_iterations,
            voltage_tolerance,
            step_limit,
            gmin,
            final_load_tolerance,
            model_bypass_tolerance,
            profile,
            record,
        )
    }

    #[pyo3(signature = (times, integration_method="be"))]
    fn fixed_grid_coefficients<'py>(
        &self,
        py: Python<'py>,
        times: PyReadonlyArray1<'py, f64>,
        integration_method: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let gear2 = match integration_method {
            "be" => false,
            "gear2" | "bdf2" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown BSIM4 integration method {other:?}"
                )));
            }
        };
        let times = times
            .as_slice()
            .map_err(|_| PyValueError::new_err("times must be a contiguous float64 array"))?;
        let coefficients = bsim_transient::fixed_grid_integration_coefficients(times, gear2)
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
            "BSIM4 fixed-grid coefficients",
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
        bsim_transient::validate_fixed_grid_input(
            &self.circuit,
            &self.devices,
            initial,
            times,
            waveforms,
        )
        .map_err(core_error)?;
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
        // 1.0 would let Newton stop exactly at the error the step controller
        // is about to measure, leaving no margin between the two.
        if !newton_error_fraction.is_finite() || !(0.0..=1.0).contains(&newton_error_fraction) {
            return Err(PyValueError::new_err(
                "newton_error_fraction must be finite and within [0, 1]",
            ));
        }
        let circuit = self.circuit.clone();
        let devices = self.devices.clone();
        let handles = self.handles.clone();
        let width = circuit.size;
        let input_count = input_shape.0;
        let spec = recording::checked_record_spec(record, devices.len(), input_count)?;
        let (result, recording) = py.detach(move || {
            // Bsim4TransientProblem validates that every handle is non-zero;
            // Python owns them through this solve.
            let mut evaluator = unsafe {
                RustBsimEvaluator::new_with_transient_tolerances(
                    handles,
                    final_load_tolerance,
                    model_bypass_tolerance,
                )
            };
            bsim_transient::solve_adaptive_gear2_recording(
                &circuit,
                &devices,
                &mut evaluator,
                initial,
                times,
                waveforms,
                bsim_transient::AdaptiveOptions {
                    newton: bsim_transient::Options {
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
                },
                &spec,
            )
        });
        let sample_count = result.times.len();
        let states = rows_into_array2(py, result.states, width, "BSIM4 adaptive states")?;
        let accepted_inputs =
            rows_into_array2(py, result.inputs, input_count, "BSIM4 adaptive inputs")?;
        let coefficients = rows_into_array2(
            py,
            result
                .coefficients
                .into_iter()
                .map(|values| values.to_vec())
                .collect(),
            3,
            "BSIM4 adaptive coefficients",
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
                result.profile.bsim_evaluations,
                result.profile.bsim_batches,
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
impl OtftTransientProblem {
    #[new]
    fn new(spec: &Bound<'_, PyDict>) -> PyResult<Self> {
        let devices: Vec<DeviceRecord> = required(spec, "devices")?;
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
            node_count: required(spec, "node_count")?,
            size: required(spec, "size")?,
            devices: devices
                .into_iter()
                .map(|record| {
                    Ok(transient::Device {
                        drain: term(record.0),
                        gate: term(record.1),
                        source: term(record.2),
                        di: optional_index(record.3)?,
                        gi: optional_index(record.4)?,
                        si: optional_index(record.5)?,
                        use_abs: record.6,
                        params: otft_params(record.7)?,
                    })
                })
                .collect::<PyResult<_>>()?,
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

    #[pyo3(signature = (
        state, previous_state, input_now, input_previous, h,
        cap_mode=0, bdf=(1.0, -1.0, 0.0), previous2_state=None,
        input_previous2=None, gmin=1e-12, hh=1e-3
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn stamp(
        &self,
        py: Python<'_>,
        state: Vec<f64>,
        previous_state: Vec<f64>,
        input_now: Vec<f64>,
        input_previous: Vec<f64>,
        h: f64,
        cap_mode: i64,
        bdf: (f64, f64, f64),
        previous2_state: Option<Vec<f64>>,
        input_previous2: Option<Vec<f64>>,
        gmin: f64,
        hh: f64,
    ) -> PyResult<(
        bool,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<(bool, f64, f64)>,
        (usize, usize, usize, usize, usize),
    )> {
        if state.len() != self.problem.size
            || previous_state.len() != self.problem.size
            || previous2_state
                .as_ref()
                .is_some_and(|value| value.len() != self.problem.size)
            || !h.is_finite()
            || h <= 0.0
        {
            return Err(PyValueError::new_err(
                "transient stamp state lengths must match topology and h must be positive",
            ));
        }
        let problem = self.problem.clone();
        Ok(py.detach(move || {
            let mut caches = vec![transient::DeviceCache::default(); problem.devices.len()];
            let mut history = transient::HistoryTerms::new(&problem);
            let history_ok = transient::fill_history_terms(
                &problem,
                &mut caches,
                &previous_state,
                &input_previous,
                cap_mode,
                &mut history,
            );
            let mut history2 = transient::HistoryTerms::new(&problem);
            let history2_ok = match previous2_state {
                Some(previous2) => {
                    let mut cache2 = vec![transient::DeviceCache::default(); problem.devices.len()];
                    transient::fill_history_terms(
                        &problem,
                        &mut cache2,
                        &previous2,
                        input_previous2.as_deref().unwrap_or(&input_previous),
                        cap_mode,
                        &mut history2,
                    )
                }
                None => {
                    history2.clone_from(&history);
                    true
                }
            };
            let mut system = mna::DenseSystem::new(problem.size);
            let mut stats = transient::DeviceSolveStats::default();
            let ok = history_ok
                && history2_ok
                && transient::stamp_system(
                    &problem,
                    &mut caches,
                    &state,
                    &input_now,
                    &history,
                    &history2,
                    transient::StampOptions {
                        h,
                        gmin,
                        hh,
                        cap_mode,
                        derivative_row: [bdf.0, bdf.1, bdf.2],
                    },
                    &mut system,
                    &mut stats,
                );
            let matrix = system
                .jacobian
                .chunks(problem.size)
                .map(<[f64]>::to_vec)
                .collect();
            let caches = caches
                .into_iter()
                .map(|cache| (cache.valid, cache.vs1, cache.vd1))
                .collect();
            (
                ok,
                system.residual,
                matrix,
                caches,
                (
                    stats.solves,
                    stats.attempts,
                    stats.iterations,
                    stats.fd_fallbacks,
                    stats.terminal_fd_fallbacks,
                ),
            )
        }))
    }

    #[pyo3(signature = (
        seed, previous_state, input_now, input_previous, h,
        previous2_state=None, input_previous2=None, h_previous=0.0,
        max_iterations=30, step_limit=5.0, voltage_tolerance=1e-8,
        fallback_accept=false, fallback_tolerance=1e-9,
        clip_lo=f64::INFINITY, clip_hi=f64::NEG_INFINITY,
        gmin=1e-12, hh=1e-3, cap_mode=0
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn newton_step(
        &self,
        py: Python<'_>,
        seed: Vec<f64>,
        previous_state: Vec<f64>,
        input_now: Vec<f64>,
        input_previous: Vec<f64>,
        h: f64,
        previous2_state: Option<Vec<f64>>,
        input_previous2: Option<Vec<f64>>,
        h_previous: f64,
        max_iterations: usize,
        step_limit: f64,
        voltage_tolerance: f64,
        fallback_accept: bool,
        fallback_tolerance: f64,
        clip_lo: f64,
        clip_hi: f64,
        gmin: f64,
        hh: f64,
        cap_mode: i64,
    ) -> PyResult<(
        Vec<f64>,
        usize,
        bool,
        bool,
        f64,
        f64,
        (usize, usize, usize, usize, usize),
    )> {
        if seed.len() != self.problem.size
            || previous_state.len() != self.problem.size
            || previous2_state
                .as_ref()
                .is_some_and(|value| value.len() != self.problem.size)
            || !h.is_finite()
            || h <= 0.0
        {
            return Err(PyValueError::new_err(
                "transient Newton state lengths must match topology and h must be positive",
            ));
        }
        let problem = self.problem.clone();
        Ok(py.detach(move || {
            let previous2 = previous2_state.unwrap_or_else(|| previous_state.clone());
            let input2 = input_previous2.unwrap_or_else(|| input_previous.clone());
            let mut caches = vec![transient::DeviceCache::default(); problem.devices.len()];
            let mut state = vec![0.0; problem.size];
            let mut system = mna::DenseSystem::new(problem.size);
            let mut stats = transient::DeviceSolveStats::default();
            let result = transient::newton_step(
                &problem,
                &mut caches,
                &seed,
                &previous_state,
                &input_now,
                &input_previous,
                h,
                &previous2,
                &input2,
                h_previous,
                transient::NewtonOptions {
                    max_iterations,
                    step_limit,
                    voltage_tolerance,
                    fallback_accept,
                    fallback_tolerance,
                    clip_lo,
                    clip_hi,
                    gmin,
                    hh,
                    cap_mode,
                },
                &mut state,
                &mut system,
                &mut stats,
            );
            (
                state,
                result.iterations,
                result.converged,
                result.usable,
                result.residual_inf,
                result.step_inf,
                (
                    stats.solves,
                    stats.attempts,
                    stats.iterations,
                    stats.fd_fallbacks,
                    stats.terminal_fd_fallbacks,
                ),
            )
        }))
    }

    #[pyo3(signature = (
        initial, times, inputs, edge_mask=Vec::new(), integration_method="be",
        max_step=-1.0, flat_max_step=-1.0, max_retry_subdivisions=0,
        max_iterations=30, step_limit=5.0, voltage_tolerance=1e-8,
        fallback_accept=false, fallback_tolerance=1e-9,
        clip_lo=f64::INFINITY, clip_hi=f64::NEG_INFINITY,
        gmin=1e-12, hh=1e-3, cap_mode=0, profile=false
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_fixed_grid<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        times: PyReadonlyArray1<'py, f64>,
        inputs: PyReadonlyArray2<'py, f64>,
        edge_mask: Vec<bool>,
        integration_method: &str,
        max_step: f64,
        flat_max_step: f64,
        max_retry_subdivisions: usize,
        max_iterations: usize,
        step_limit: f64,
        voltage_tolerance: f64,
        fallback_accept: bool,
        fallback_tolerance: f64,
        clip_lo: f64,
        clip_hi: f64,
        gmin: f64,
        hh: f64,
        cap_mode: i64,
        profile: bool,
    ) -> PyResult<(
        bool,
        Bound<'py, PyArray2<f64>>,
        usize,
        i64,
        Vec<usize>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let gear2 = match integration_method {
            "be" => false,
            "gear2" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown Rust integration method {other:?}"
                )));
            }
        };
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
        transient::validate_fixed_grid_input(&self.problem, initial, times, waveforms, &edge_mask)
            .map_err(core_error)?;
        let problem = self.problem.clone();
        let width = problem.size;
        let result = py.detach(move || {
            transient::solve_fixed_grid(
                &problem,
                initial,
                times,
                waveforms,
                &edge_mask,
                transient::FixedGridOptions {
                    newton: transient::NewtonOptions {
                        max_iterations,
                        step_limit,
                        voltage_tolerance,
                        fallback_accept,
                        fallback_tolerance,
                        clip_lo,
                        clip_hi,
                        gmin,
                        hh,
                        cap_mode,
                    },
                    gear2,
                    max_step,
                    flat_max_step,
                    max_retry_subdivisions,
                    profile,
                },
            )
        });
        let states = rows_into_array2(py, result.states, width, "OTFT transient states")?;
        let profile = result.profile.to_vec().into_pyarray(py);
        Ok((
            result.completed,
            states,
            result.substeps,
            result.failed_index.map_or(-1, |value| value as i64),
            result.failed_intervals,
            profile,
        ))
    }

    #[pyo3(signature = (
        initial, source_times, source_inputs, max_step=-1.0,
        reltol=1e-4, voltage_abstol=1e-6, current_abstol=1e-12,
        max_steps=200000, initial_step=-1.0,
        max_iterations=30, step_limit=5.0, voltage_tolerance=1e-8,
        fallback_accept=false, fallback_tolerance=1e-9,
        clip_lo=f64::INFINITY, clip_hi=f64::NEG_INFINITY,
        gmin=1e-12, hh=1e-3, cap_mode=0, profile=false
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_adaptive_gear2<'py>(
        &self,
        py: Python<'py>,
        initial: PyReadonlyArray1<'py, f64>,
        source_times: PyReadonlyArray1<'py, f64>,
        source_inputs: PyReadonlyArray2<'py, f64>,
        max_step: f64,
        reltol: f64,
        voltage_abstol: f64,
        current_abstol: f64,
        max_steps: usize,
        initial_step: f64,
        max_iterations: usize,
        step_limit: f64,
        voltage_tolerance: f64,
        fallback_accept: bool,
        fallback_tolerance: f64,
        clip_lo: f64,
        clip_hi: f64,
        gmin: f64,
        hh: f64,
        cap_mode: i64,
        profile: bool,
    ) -> PyResult<(
        bool,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        usize,
        usize,
        Bound<'py, PyArray1<f64>>,
    )> {
        let initial = initial
            .as_slice()
            .map_err(|_| PyValueError::new_err("initial must be a contiguous float64 array"))?;
        let source_times = source_times.as_slice().map_err(|_| {
            PyValueError::new_err("source_times must be a contiguous float64 array")
        })?;
        let input_view = source_inputs.as_array();
        let input_shape = input_view.dim();
        if !input_view.is_standard_layout() {
            return Err(PyValueError::new_err(
                "source_inputs must be a C-contiguous float64 array",
            ));
        }
        let source_inputs = source_inputs.as_slice().map_err(|_| {
            PyValueError::new_err("source_inputs must be a C-contiguous float64 array")
        })?;
        let waveforms = transient::Waveforms::new(source_inputs, input_shape.0, input_shape.1)
            .ok_or_else(|| PyValueError::new_err("invalid source_inputs shape"))?;
        transient::validate_adaptive_input(&self.problem, initial, source_times, waveforms)
            .map_err(core_error)?;
        let problem = self.problem.clone();
        let state_width = problem.size;
        let input_width = input_shape.0;
        let result = py.detach(move || {
            transient::solve_adaptive_gear2(
                &problem,
                initial,
                source_times,
                waveforms,
                transient::AdaptiveOptions {
                    newton: transient::NewtonOptions {
                        max_iterations,
                        step_limit,
                        voltage_tolerance,
                        fallback_accept,
                        fallback_tolerance,
                        clip_lo,
                        clip_hi,
                        gmin,
                        hh,
                        cap_mode,
                    },
                    max_step,
                    reltol,
                    voltage_abstol,
                    current_abstol,
                    max_steps,
                    initial_step,
                    profile,
                },
            )
        });
        let times = result.times.into_pyarray(py);
        let states = rows_into_array2(py, result.states, state_width, "adaptive OTFT states")?;
        let inputs = rows_into_array2(py, result.inputs, input_width, "adaptive OTFT inputs")?;
        let profile = result.profile.to_vec().into_pyarray(py);
        Ok((
            result.completed,
            times,
            states,
            inputs,
            result.substeps,
            result.rejected,
            profile,
        ))
    }
}
