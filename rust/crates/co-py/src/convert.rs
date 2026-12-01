//! Shared Python <-> core conversions: error mapping, the `(kind, ref, value)`
//! term records, and dict/array helpers used by every binding module.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use co_core::{lti, mna};

pub(crate) fn core_error(error: co_core::CoreError) -> PyErr {
    match error {
        co_core::CoreError::Singular { .. } | co_core::CoreError::LtvSingular(_) => {
            PyRuntimeError::new_err(error.to_string())
        }
        co_core::CoreError::InvalidTopology { .. }
        | co_core::CoreError::InvalidInput { .. }
        | co_core::CoreError::LtvInput(_) => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) type TermRecord = (i64, usize, f64);
pub(crate) type ResistorRecord = (TermRecord, TermRecord, i64, i64, f64);
pub(crate) type CapacitorRecord = (TermRecord, TermRecord, i64, i64, f64);
pub(crate) type CurrentSourceRecord = (i64, i64, f64);
pub(crate) type DynamicSourceRecord = (i64, i64, usize);
pub(crate) type VccsRecord = (i64, i64, TermRecord, TermRecord, i64, i64, f64);
pub(crate) type VoltageSourceRecord = (TermRecord, TermRecord, i64, i64, usize, f64, i64);
pub(crate) type VcvsRecord = (
    TermRecord,
    TermRecord,
    TermRecord,
    TermRecord,
    i64,
    i64,
    i64,
    i64,
    usize,
    f64,
);
pub(crate) type CccsRecord = (i64, i64, usize, f64);
pub(crate) type CcvsRecord = (TermRecord, TermRecord, i64, i64, usize, usize, f64);
pub(crate) type LtiDenseRecord = (Vec<TermRecord>, Vec<Vec<f64>>, Vec<Vec<f64>>);
pub(crate) type LtiMosRecord = (TermRecord, TermRecord, TermRecord, f64, f64, f64, f64);
pub(crate) type LtiBranchRecord = (TermRecord, TermRecord, f64);
pub(crate) type LtiVccsRecord = (TermRecord, TermRecord, TermRecord, TermRecord, f64);
pub(crate) type LtiVoltageRecord = (TermRecord, TermRecord, usize, f64, f64);
pub(crate) type LtiVcvsRecord = (TermRecord, TermRecord, TermRecord, TermRecord, usize, f64);
pub(crate) type LtiCccsRecord = (TermRecord, TermRecord, usize, f64);
pub(crate) type LtiCcvsRecord = (TermRecord, TermRecord, usize, usize, f64);

pub(crate) fn optional_index(value: i64) -> PyResult<Option<usize>> {
    if value < 0 {
        Ok(None)
    } else {
        usize::try_from(value)
            .map(Some)
            .map_err(|_| PyValueError::new_err("MNA index does not fit usize"))
    }
}

pub(crate) fn term(record: TermRecord) -> mna::Term {
    mna::Term {
        kind: record.0,
        reference: record.1,
        value: record.2,
    }
}

pub(crate) fn required<'py, T>(spec: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: FromPyObjectOwned<'py>,
{
    let value = spec
        .get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_string()))?
        .extract::<T>()
        .map_err(Into::into)?;
    Ok(value)
}

pub(crate) fn flatten_square(
    matrix: Vec<Vec<f64>>,
    width: usize,
    name: &str,
) -> PyResult<Vec<f64>> {
    if matrix.len() != width || matrix.iter().any(|row| row.len() != width) {
        return Err(PyValueError::new_err(format!(
            "{name} must be a {width}x{width} matrix"
        )));
    }
    Ok(matrix.into_iter().flatten().collect())
}

pub(crate) fn rows_into_array2<'py>(
    py: Python<'py>,
    rows: Vec<Vec<f64>>,
    width: usize,
    name: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let height = rows.len();
    if rows.iter().any(|row| row.len() != width) {
        return Err(PyRuntimeError::new_err(format!(
            "{name} returned inconsistent row widths"
        )));
    }
    let values = rows.into_iter().flatten().collect();
    let array = Array2::from_shape_vec((height, width), values)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid {name} shape: {error}")))?;
    Ok(array.into_pyarray(py))
}

pub(crate) fn complex_rows_into_array3<'py>(
    py: Python<'py>,
    rows: Vec<Vec<lti::Complex>>,
    width: usize,
    name: &str,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let height = rows.len();
    if rows.iter().any(|row| row.len() != width) {
        return Err(PyRuntimeError::new_err(format!(
            "{name} returned inconsistent row widths"
        )));
    }
    let mut values = Vec::with_capacity(height.saturating_mul(width).saturating_mul(2));
    for value in rows.into_iter().flatten() {
        values.push(value.re);
        values.push(value.im);
    }
    let array = Array3::from_shape_vec((height, width, 2), values)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid {name} shape: {error}")))?;
    Ok(array.into_pyarray(py))
}

/// A campaign spec's optional `"dc_tolerances": [reltol, vabstol, iabstol]`,
/// Spectre's defaults when absent (see `co_core::transient_engine::DcOptions`).
pub(crate) fn dc_tolerances(spec: &Bound<'_, PyDict>) -> PyResult<[f64; 3]> {
    use co_core::transient_engine::DcOptions;
    Ok(optional_field(spec, "dc_tolerances")?.unwrap_or([
        DcOptions::SPECTRE_RELTOL,
        DcOptions::SPECTRE_VABSTOL,
        DcOptions::SPECTRE_IABSTOL,
    ]))
}

pub(crate) fn optional_field<'py, T>(spec: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: FromPyObjectOwned<'py>,
{
    match spec.get_item(key)? {
        Some(value) if !value.is_none() => Ok(Some(value.extract::<T>().map_err(Into::into)?)),
        _ => Ok(None),
    }
}
