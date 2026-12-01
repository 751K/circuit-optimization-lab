//! Python side of `co_core::bsim_recording`: one request format and one result
//! format shared by every BSIM transient driver (fixed grid, adaptive Gear2,
//! SAR continuation).
//!
//! Request (`record=` keyword, a dict, every key optional):
//!
//! * `"device_history": bool` -- per-device terminal currents and charges;
//! * `"terminal_sinks": (columns, [(device, terminal, column, weight), ...])`
//!   -- weighted terminal-current sums;
//! * `"linearize": {"noise_frequency": f | None, "inputs": [input index, ...]}`
//!   -- the small-signal record.
//!
//! Result (a dict with one entry per requested recorder):
//!
//! * `"device_currents"`, `"device_charges"`: `(samples, devices, nodes)`;
//! * `"terminal_sums"`: `(samples, columns)`;
//! * `"linearization"`: `{"G", "C", "Gin", "Cin"}` as packed
//!   `(values (samples, nnz), index (nnz,) flat row-major, rows, cols)` plus,
//!   with a noise frequency, `"noise_white"` / `"noise_flicker"`
//!   `(samples, devices)`.

use numpy::IntoPyArray;
use numpy::ndarray::{Array2, Array3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use co_core::bsim_transient::{LinearizationSpec, PackedStack, RecordSpec, Recording, Tap};

/// Parse a `record=` dict (or `None`) into a [`RecordSpec`].
pub fn parse_record_spec(record: Option<&Bound<'_, PyDict>>) -> PyResult<RecordSpec> {
    let Some(record) = record else {
        return Ok(RecordSpec::default());
    };
    for key in record.keys() {
        let key: String = key.extract()?;
        if !matches!(
            key.as_str(),
            "device_history" | "terminal_sinks" | "linearize"
        ) {
            return Err(PyValueError::new_err(format!(
                "unknown record request {key:?}"
            )));
        }
    }
    let device_history = match record.get_item("device_history")? {
        Some(value) => value.extract::<bool>()?,
        None => false,
    };
    let terminal_sinks = match record.get_item("terminal_sinks")? {
        Some(value) if !value.is_none() => Some(value.extract::<(usize, Vec<Tap>)>()?),
        _ => None,
    };
    let linearization = match record.get_item("linearize")? {
        Some(value) if !value.is_none() => {
            let value = value.cast::<PyDict>()?;
            let noise_frequency = match value.get_item("noise_frequency")? {
                Some(f) if !f.is_none() => Some(f.extract::<f64>()?),
                _ => None,
            };
            let inputs = match value.get_item("inputs")? {
                Some(i) => i.extract::<Vec<usize>>()?,
                None => Vec::new(),
            };
            Some(LinearizationSpec {
                noise_frequency,
                inputs,
            })
        }
        _ => None,
    };
    Ok(RecordSpec {
        device_history,
        terminal_sinks,
        linearization,
    })
}

/// [`parse_record_spec`] checked against the circuit.
pub fn checked_record_spec(
    record: Option<&Bound<'_, PyDict>>,
    devices: usize,
    nodes: usize,
    inputs: usize,
) -> PyResult<RecordSpec> {
    let spec = parse_record_spec(record)?;
    spec.validate(devices, nodes, inputs)
        .map_err(PyValueError::new_err)?;
    Ok(spec)
}

fn packed_stack_tuple<'py>(
    py: Python<'py>,
    stack: PackedStack,
    samples: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let nnz = stack.index.len();
    let values = Array2::from_shape_vec((samples, nnz), stack.values)
        .map_err(|e| PyRuntimeError::new_err(format!("packed linearization: {e}")))?;
    let index: Vec<i64> = stack.index.iter().map(|&i| i as i64).collect();
    (
        values.into_pyarray(py),
        index.into_pyarray(py),
        stack.rows,
        stack.cols,
    )
        .into_pyobject(py)
}

fn rows_array<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    samples: usize,
    width: usize,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(Array2::from_shape_vec((samples, width), values)
        .map_err(|e| PyRuntimeError::new_err(format!("{name}: {e}")))?
        .into_pyarray(py)
        .into_any())
}

fn history_array<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    samples: usize,
    devices: usize,
    nodes: usize,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(Array3::from_shape_vec((samples, devices, nodes), values)
        .map_err(|e| PyRuntimeError::new_err(format!("{name}: {e}")))?
        .into_pyarray(py)
        .into_any())
}

/// A filled [`Recording`] (already `finish`ed to `samples` rows) as a dict.
pub fn recording_dict<'py>(
    py: Python<'py>,
    recording: Recording,
    samples: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if let Some(history) = recording.device_history {
        let (devices, nodes) = (history.devices, history.nodes);
        out.set_item(
            "device_currents",
            history_array(
                py,
                history.currents,
                samples,
                devices,
                nodes,
                "device currents",
            )?,
        )?;
        out.set_item(
            "device_charges",
            history_array(
                py,
                history.charges,
                samples,
                devices,
                nodes,
                "device charges",
            )?,
        )?;
    }
    if let Some(sinks) = recording.terminal_sinks {
        out.set_item(
            "terminal_sums",
            rows_array(py, sinks.values, samples, sinks.columns, "terminal sums")?,
        )?;
    }
    if let Some(lin) = recording.linearization {
        let item = PyDict::new(py);
        if lin.noise_frequency.is_some() {
            if !lin.noise_ok {
                return Err(PyRuntimeError::new_err(
                    "device noise evaluation failed during the transient",
                ));
            }
            item.set_item(
                "noise_white",
                rows_array(py, lin.noise_white, samples, lin.devices, "noise")?,
            )?;
            item.set_item(
                "noise_flicker",
                rows_array(py, lin.noise_flicker, samples, lin.devices, "noise")?,
            )?;
        }
        item.set_item("G", packed_stack_tuple(py, lin.conductance, samples)?)?;
        item.set_item("C", packed_stack_tuple(py, lin.capacitance, samples)?)?;
        item.set_item(
            "Gin",
            packed_stack_tuple(py, lin.input_conductance, samples)?,
        )?;
        item.set_item(
            "Cin",
            packed_stack_tuple(py, lin.input_capacitance, samples)?,
        )?;
        out.set_item("linearization", item)?;
    }
    Ok(out)
}
