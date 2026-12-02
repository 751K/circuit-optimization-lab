//! LTI MNA bindings: term resolution, dense solves, and `LtiProblem`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::LtiBranchRecord;
use crate::convert::LtiCccsRecord;
use crate::convert::LtiCcvsRecord;
use crate::convert::LtiDenseRecord;
use crate::convert::LtiMosRecord;
use crate::convert::LtiVccsRecord;
use crate::convert::LtiVcvsRecord;
use crate::convert::LtiVoltageRecord;
use crate::convert::complex_rows_into_array3;
use crate::convert::core_error;
use crate::convert::flatten_square;
use crate::convert::required;
use crate::convert::term;
use co_core::{lti, mna};

/// Resolve compiled topology terms in one GIL-free batch.
#[pyfunction]
pub(crate) fn mna_term_values<'py>(
    py: Python<'py>,
    kinds: PyReadonlyArray1<'py, i64>,
    references: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    state: PyReadonlyArray1<'py, f64>,
    inputs: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kinds = kinds
        .as_slice()
        .map_err(|_| PyValueError::new_err("kinds must be a contiguous int64 array"))?;
    let references = references
        .as_slice()
        .map_err(|_| PyValueError::new_err("references must be a contiguous int64 array"))?;
    let values = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("values must be a contiguous float64 array"))?;
    let state = state
        .as_slice()
        .map_err(|_| PyValueError::new_err("state must be a contiguous float64 array"))?;
    let inputs = inputs
        .as_slice()
        .map_err(|_| PyValueError::new_err("inputs must be a contiguous float64 array"))?;
    if kinds.len() != references.len() || kinds.len() != values.len() {
        return Err(PyRuntimeError::new_err(
            "MNA term kind/reference/value arrays must have equal lengths",
        ));
    }
    if references.iter().any(|reference| *reference < 0) {
        return Err(PyValueError::new_err(
            "MNA term references must be non-negative",
        ));
    }
    let result: PyResult<Vec<f64>> = py.detach(move || {
        kinds
            .iter()
            .zip(references.iter())
            .zip(values.iter())
            .map(|((kind, reference), value)| {
                mna::Term {
                    kind: *kind,
                    reference: *reference as usize,
                    value: *value,
                }
                .resolve(state, inputs)
                .ok_or_else(|| PyRuntimeError::new_err("MNA term reference is out of bounds"))
            })
            .collect()
    });
    Ok(result?.into_pyarray(py))
}

/// Apply the solver's order-preserving in-place GEPP to `A*x = -b`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn dense_neg_solve<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
    rhs: PyReadonlyArray1<'py, f64>,
) -> PyResult<(bool, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let matrix_view = matrix.as_array();
    let matrix_shape = matrix_view.dim();
    if !matrix_view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "matrix must be a C-contiguous float64 array",
        ));
    }
    let matrix = matrix
        .as_slice()
        .map_err(|_| PyValueError::new_err("matrix must be a C-contiguous float64 array"))?;
    let rhs = rhs
        .as_slice()
        .map_err(|_| PyValueError::new_err("rhs must be a contiguous float64 array"))?;
    let n = rhs.len();
    if matrix_shape != (n, n) {
        return Err(PyRuntimeError::new_err(
            "dense solve matrix must be square and match rhs length",
        ));
    }
    let (solved, matrix, rhs) = py.detach(move || {
        let mut matrix = matrix.to_vec();
        let mut rhs = rhs.to_vec();
        let solved = n == 0 || co_core::linalg::solve_dense_neg_rhs_in_place(&mut matrix, &mut rhs);
        (solved, matrix, rhs)
    });
    let matrix = Array2::from_shape_vec((n, n), matrix)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid dense matrix shape: {error}")))?
        .into_pyarray(py);
    Ok((solved, matrix, rhs.into_pyarray(py)))
}

#[pyclass(frozen)]
pub(crate) struct LtiProblem {
    system: lti::System,
}

#[pymethods]
impl LtiProblem {
    #[new]
    fn new(spec: &Bound<'_, PyDict>) -> PyResult<Self> {
        let size: usize = required(spec, "size")?;
        let dense: Vec<LtiDenseRecord> = required(spec, "dense_devices")?;
        let mos: Vec<LtiMosRecord> = required(spec, "mos_devices")?;
        let capacitors: Vec<LtiBranchRecord> = required(spec, "capacitors")?;
        let resistors: Vec<LtiBranchRecord> = required(spec, "resistors")?;
        let vccs: Vec<LtiVccsRecord> = required(spec, "vccs")?;
        let voltage_sources: Vec<LtiVoltageRecord> = required(spec, "voltage_sources")?;
        let vcvs: Vec<LtiVcvsRecord> = required(spec, "vcvs")?;
        let cccs: Vec<LtiCccsRecord> = required(spec, "cccs")?;
        let ccvs: Vec<LtiCcvsRecord> = required(spec, "ccvs")?;
        let problem = lti::Problem {
            size,
            dense_devices: dense
                .into_iter()
                .map(|(terms, conductance, capacitance)| {
                    let width = terms.len();
                    Ok(lti::DenseDevice {
                        terms: terms.into_iter().map(term).collect(),
                        conductance: flatten_square(conductance, width, "conductance")?,
                        capacitance: flatten_square(capacitance, width, "capacitance")?,
                    })
                })
                .collect::<PyResult<_>>()?,
            mos_devices: mos
                .into_iter()
                .map(|record| lti::MosDevice {
                    drain: term(record.0),
                    gate: term(record.1),
                    source: term(record.2),
                    gm: record.3,
                    gds: record.4,
                    cgs: record.5,
                    cgd: record.6,
                })
                .collect(),
            capacitors: capacitors
                .into_iter()
                .map(|record| lti::Branch {
                    a: term(record.0),
                    b: term(record.1),
                    value: record.2,
                })
                .collect(),
            resistors: resistors
                .into_iter()
                .map(|record| lti::Branch {
                    a: term(record.0),
                    b: term(record.1),
                    value: record.2,
                })
                .collect(),
            vccs: vccs
                .into_iter()
                .map(|record| lti::Vccs {
                    p: term(record.0),
                    q: term(record.1),
                    cp: term(record.2),
                    cn: term(record.3),
                    gm: record.4,
                })
                .collect(),
            voltage_sources: voltage_sources
                .into_iter()
                .map(|record| lti::VoltageSource {
                    p: term(record.0),
                    q: term(record.1),
                    branch: record.2,
                    emf_re: record.3,
                    emf_im: record.4,
                })
                .collect(),
            vcvs: vcvs
                .into_iter()
                .map(|record| lti::Vcvs {
                    p: term(record.0),
                    q: term(record.1),
                    cp: term(record.2),
                    cn: term(record.3),
                    branch: record.4,
                    mu: record.5,
                })
                .collect(),
            cccs: cccs
                .into_iter()
                .map(|record| lti::Cccs {
                    p: term(record.0),
                    q: term(record.1),
                    control_branch: record.2,
                    beta: record.3,
                })
                .collect(),
            ccvs: ccvs
                .into_iter()
                .map(|record| lti::Ccvs {
                    p: term(record.0),
                    q: term(record.1),
                    control_branch: record.2,
                    branch: record.3,
                    gamma: record.4,
                })
                .collect(),
        };
        let system = problem.try_assemble().map_err(core_error)?;
        Ok(Self { system })
    }

    #[allow(clippy::type_complexity)]
    fn matrices(&self) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        let n = self.system.size;
        (
            self.system
                .conductance
                .chunks(n)
                .map(<[f64]>::to_vec)
                .collect(),
            self.system
                .capacitance
                .chunks(n)
                .map(<[f64]>::to_vec)
                .collect(),
            self.system.rhs_g.clone(),
            self.system.rhs_c.clone(),
        )
    }

    /// This problem with a grounded capacitance (farads) added at each
    /// unknown, for parasitic what-if solves.
    fn with_grounded_capacitance(&self, extra: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let extra = extra
            .as_slice()
            .map_err(|_| PyValueError::new_err("extra must be a contiguous float64 array"))?;
        let system = self
            .system
            .with_grounded_capacitance(extra)
            .ok_or_else(|| PyValueError::new_err("extra must be finite, one value per unknown"))?;
        Ok(Self { system })
    }

    fn solve<'py>(
        &self,
        py: Python<'py>,
        frequencies: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let frequencies = frequencies
            .as_slice()
            .map_err(|_| PyValueError::new_err("frequencies must be a contiguous float64 array"))?;
        // Borrowed, not cloned: the system keeps the solve templates (and a
        // sparse system's ordering) it builds on first use.
        let system = &self.system;
        let width = system.size;
        let rows = py.detach(move || {
            system
                .try_solve_frequencies(frequencies)
                .map_err(core_error)
        })?;
        complex_rows_into_array3(py, rows, width, "LTI solve")
    }

    fn solve_transpose<'py>(
        &self,
        py: Python<'py>,
        frequencies: PyReadonlyArray1<'py, f64>,
        sense: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let frequencies = frequencies
            .as_slice()
            .map_err(|_| PyValueError::new_err("frequencies must be a contiguous float64 array"))?;
        let sense = sense
            .as_slice()
            .map_err(|_| PyValueError::new_err("sense must be a contiguous float64 array"))?;
        let system = &self.system;
        let width = system.size;
        let rows = py.detach(move || {
            system
                .try_solve_transpose(frequencies, sense)
                .map_err(core_error)
        })?;
        complex_rows_into_array3(py, rows, width, "transposed LTI solve")
    }
}
