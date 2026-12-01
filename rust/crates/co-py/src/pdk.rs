//! PDK compilers (co-pdk) — parity surface.
//!
//! A thin PyO3 wrapper over `co_pdk::CompiledPdk`, exposed for differential
//! verification against `circuitopt.pdk.{freepdk45,sky130,tsmc28}`. Not wired
//! into production (the Python PDK adapters stay live). D12: only numeric card
//! values and path/section identifiers cross the boundary — never card text.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::silicon_campaign;
use crate::spice::spice_error_to_py;
use co_pdk::{CompiledPdk as PdkCompiled, NumericCard, PdkError};
use co_spice::SpiceError;

/// Map a `co-pdk` error onto a Python exception. Errors that originated in
/// `co-spice` re-raise the matching class; PDK-specific model errors (the
/// Python `*ModelError`, all `ValueError` subclasses) become `ValueError`.
pub(crate) fn pdk_error_to_py(error: PdkError) -> PyErr {
    match error.kind {
        Some(kind) => spice_error_to_py(SpiceError {
            kind,
            message: error.message,
        }),
        None => PyValueError::new_err(error.message),
    }
}

fn params_to_py<'py>(
    py: Python<'py>,
    params: &HashMap<String, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in params {
        dict.set_item(key, *value)?;
    }
    Ok(dict)
}

fn numeric_card_to_py<'py>(py: Python<'py>, card: &NumericCard) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "model_parameters",
        params_to_py(py, &card.model_parameters)?,
    )?;
    dict.set_item(
        "instance_parameters",
        params_to_py(py, &card.instance_parameters)?,
    )?;
    dict.set_item("model_name", &card.model_name)?;
    dict.set_item("model_type", &card.model_type)?;
    dict.set_item("source_version", card.source_version)?;
    match &card.bin {
        Some(bin) => {
            let bin_dict = PyDict::new(py);
            bin_dict.set_item("name", &bin.name)?;
            bin_dict.set_item("lmin", bin.lmin)?;
            bin_dict.set_item("lmax", bin.lmax)?;
            bin_dict.set_item("wmin", bin.wmin)?;
            bin_dict.set_item("wmax", bin.wmax)?;
            dict.set_item("bin", bin_dict)?;
        }
        None => dict.set_item("bin", py.None())?,
    }
    let source = PyDict::new(py);
    source.set_item("pdk", &card.source.pdk)?;
    source.set_item("polarity", &card.source.polarity)?;
    source.set_item("corner", &card.source.corner)?;
    source.set_item("path", &card.source.path)?;
    source.set_item("temperature_c", card.source.temperature_c)?;
    source.set_item("macro_name", card.source.macro_name.clone())?;
    source.set_item("bin_name", card.source.bin_name.clone())?;
    dict.set_item("source", source)?;
    Ok(dict)
}

/// An immutable PDK compiler with a thread-safe in-memory card/program cache.
#[pyclass(name = "CompiledPdk")]
pub(crate) struct PyCompiledPdk {
    inner: Arc<PdkCompiled>,
}

#[pymethods]
impl PyCompiledPdk {
    #[new]
    #[pyo3(signature = (pdk, root=None))]
    fn new(pdk: &str, root: Option<String>) -> PyResult<Self> {
        let inner = PdkCompiled::new(pdk, root).map_err(pdk_error_to_py)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Compile one numeric BSIM4 card. `reference_width_um` is the SKY130
    /// `extract_w` card-bin width (`None` bins on the actual `w_um`).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (polarity, corner, temp_c, w_um=None, l_um=None, nf=1, mult=1, mismatch=None, reference_width_um=None, layout=None, macro_params=None))]
    fn numeric_card<'py>(
        &self,
        py: Python<'py>,
        polarity: String,
        corner: String,
        temp_c: f64,
        w_um: Option<f64>,
        l_um: Option<f64>,
        nf: i64,
        mult: i64,
        mismatch: Option<f64>,
        reference_width_um: Option<f64>,
        layout: Option<String>,
        macro_params: Option<Vec<silicon_campaign::MacroParamRecord>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let macro_params =
            silicon_campaign::macro_params_from_records(macro_params.unwrap_or_default())?;
        let inner = self.inner.clone();
        let card = py
            .detach(move || {
                inner.numeric_card(
                    &polarity,
                    &corner,
                    temp_c,
                    w_um,
                    l_um,
                    nf,
                    mult,
                    mismatch,
                    reference_width_um,
                    layout.as_deref(),
                    &macro_params,
                )
            })
            .map_err(pdk_error_to_py)?;
        numeric_card_to_py(py, &card)
    }
}
