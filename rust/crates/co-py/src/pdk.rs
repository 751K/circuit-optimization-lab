//! PDK compilers (co-pdk).
//!
//! A thin PyO3 wrapper over `co_pdk::CompiledPdk`: the unified
//! `device_card(...)` entry for all five PDKs (FreePDK45, SKY130, TSMC28,
//! TSMC65, GPDK045), the TSMC28 `macro_parameters(...)`, the GPDK045 passive
//! expansion, the instance-override normalizer, and the stateless helpers the
//! Python `circuitopt.pdk.<pdk>` packages re-export (corner/polarity/model
//! normalization, constants, card paths). The compiled silicon campaign builds
//! its cards through the same `device_card`.
//! D12: only numeric card values and path/section identifiers cross the
//! boundary — never card text.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyMapping, PyString, PyTuple};

use crate::convert::{optional_field, required};
use crate::spice::spice_error_to_py;
use co_pdk::{
    CompiledPdk as PdkCompiled, DeviceCard, DeviceRequest, ExpandedPassive, InstanceValue,
    PassiveRequest, PdkError, PdkPaths,
};
use co_spice::{ParamMap, ParamValue, SpiceError};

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

/// A parameter map as a `dict` in the reference's insertion order.
fn params_to_py<'py>(py: Python<'py>, params: &ParamMap) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in params {
        dict.set_item(key, *value)?;
    }
    Ok(dict)
}

/// An immutable PDK compiler with a thread-safe in-memory card/program cache.
#[pyclass(name = "CompiledPdk")]
pub(crate) struct PyCompiledPdk {
    inner: Arc<PdkCompiled>,
}

#[pymethods]
impl PyCompiledPdk {
    /// `root`: freepdk45 `PDK_ROOT`, a sky130 card dir, the tsmc28 HSPICE dir,
    /// the tsmc65 model dir (any voltage without a `voltage_dirs` entry), or
    /// the gpdk045 Spectre dir. `search_dirs`: sky130 card dirs in lookup
    /// order (`sky130_card_dirs()`). `voltage_dirs`: tsmc65 `{voltage: dir}`.
    #[new]
    #[pyo3(signature = (pdk, root=None, *, search_dirs=None, voltage_dirs=None))]
    fn new(
        pdk: &str,
        root: Option<String>,
        search_dirs: Option<Vec<String>>,
        voltage_dirs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let voltage_dirs = match voltage_dirs {
            Some(dict) => ordered_items::<String>(&dict)?,
            None => Vec::new(),
        };
        let paths = PdkPaths {
            root,
            search_dirs: search_dirs.unwrap_or_default(),
            voltage_dirs,
        };
        let inner = PdkCompiled::with_paths(pdk, paths).map_err(pdk_error_to_py)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// The canonical PDK kind (`freepdk45`, `sky130`, `tsmc28`, `tsmc65`, `gpdk045`).
    #[getter]
    fn pdk(&self) -> &'static str {
        self.inner.pdk_name()
    }

    /// Compile one device card (every PDK). Keyword arguments mirror the
    /// Python adapters' `device_cards(...)`; `mismatch` is the GPDK045
    /// `(misa1, misa2)` pair, `mismatch_v` the `delvto` shift of the others.
    /// Returns the `Bsim4ModelCard`/`Bsim4InstanceCard` inputs plus metadata.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (polarity, *, width_um, length_um, pdk=None, model=None, section=None,
        bin_selector="auto".to_string(), nf=1, mult=1, corner=None, temperature_c=27.0,
        mismatch_v=0.0, mismatch=None, reference_width_um=None, instance_parameters=None,
        instance=None, layout=None, voltage=None, process=None))]
    fn device_card<'py>(
        &self,
        py: Python<'py>,
        polarity: String,
        width_um: f64,
        length_um: f64,
        pdk: Option<String>,
        model: Option<String>,
        section: Option<String>,
        bin_selector: String,
        nf: i64,
        mult: i64,
        corner: Option<String>,
        temperature_c: f64,
        mismatch_v: f64,
        mismatch: Option<(f64, f64)>,
        reference_width_um: Option<f64>,
        instance_parameters: Option<Bound<'py, PyDict>>,
        instance: Option<Bound<'py, PyAny>>,
        layout: Option<String>,
        voltage: Option<String>,
        process: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let request = DeviceRequest {
            polarity,
            pdk,
            model,
            section,
            bin_selector,
            width_um,
            length_um,
            nf,
            mult,
            corner,
            temperature_c,
            mismatch_v,
            misa: mismatch.unwrap_or((0.0, 0.0)),
            reference_width_um,
            instance_parameters: optional_items::<f64>(instance_parameters)?,
            instance: instance_values(instance)?,
            layout,
            voltage,
            process: optional_items::<f64>(process)?,
        };
        let inner = self.inner.clone();
        let card = py
            .detach(move || inner.device_card(&request))
            .map_err(pdk_error_to_py)?;
        device_card_to_py(py, &card)
    }

    /// TSMC28 macro parameters (the ngspice oracle's instance line): `{name: float}` in
    /// application order.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (polarity, *, width_um, length_um, nf=1, corner="tt".to_string(),
        temperature_c=27.0, instance=None, layout="virtuoso".to_string()))]
    fn macro_parameters<'py>(
        &self,
        py: Python<'py>,
        polarity: String,
        width_um: f64,
        length_um: f64,
        nf: i64,
        corner: String,
        temperature_c: f64,
        instance: Option<Bound<'py, PyAny>>,
        layout: String,
    ) -> PyResult<Bound<'py, PyDict>> {
        let instance = instance_values(instance)?;
        let inner = self.inner.clone();
        let values = py
            .detach(move || {
                inner.macro_parameters(
                    &polarity,
                    width_um,
                    length_um,
                    nf,
                    &corner,
                    temperature_c,
                    &instance,
                    &layout,
                )
            })
            .map_err(pdk_error_to_py)?;
        let dict = PyDict::new(py);
        for (name, value) in values {
            dict.set_item(name, value)?;
        }
        Ok(dict)
    }

    /// GPDK045 passive expansion: `{"model", "subckt",
    /// "internal_nodes", "resistors", "capacitors"}` with `(name, a, b, value)`
    /// element tuples.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (model, name, terminals, *, width_um, length_um, mult=1.0,
        corner="tt".to_string(), temperature_c=27.0, process=None, mismatch=None))]
    fn expand_passive<'py>(
        &self,
        py: Python<'py>,
        model: String,
        name: String,
        terminals: Bound<'py, PyDict>,
        width_um: f64,
        length_um: f64,
        mult: f64,
        corner: String,
        temperature_c: f64,
        process: Option<Bound<'py, PyDict>>,
        mismatch: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let terminals: Vec<(String, String)> = terminals
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v.str()?.to_string())))
            .collect::<PyResult<_>>()?;
        let request = PassiveRequest {
            model,
            name,
            terminals,
            width_um,
            length_um,
            mult,
            corner,
            temperature_c,
            process: optional_items::<f64>(process)?,
            mismatch: optional_items::<f64>(mismatch)?,
        };
        let inner = self.inner.clone();
        let expanded = py
            .detach(move || inner.expand_passive(&request))
            .map_err(pdk_error_to_py)?;
        passive_to_py(py, &expanded)
    }

    /// GPDK045: the deck's global process
    /// draws, in declaration order.
    fn process_variables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let inner = self.inner.clone();
        let names = py
            .detach(move || inner.process_variables())
            .map_err(pdk_error_to_py)?;
        PyTuple::new(py, names)
    }

    /// The GPDK045 passive decks' `(process, mismatch)` statistics variables,
    /// each a sorted tuple.
    fn passive_variables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let inner = self.inner.clone();
        let (process, mismatch) = py
            .detach(move || inner.passive_variables())
            .map_err(pdk_error_to_py)?;
        PyTuple::new(
            py,
            [
                PyTuple::new(py, process)?.into_any(),
                PyTuple::new(py, mismatch)?.into_any(),
            ],
        )
    }
}

impl PyCompiledPdk {
    /// The shared compiler (the silicon campaign builds its cards through it).
    pub(crate) fn compiled(&self) -> Arc<PdkCompiled> {
        self.inner.clone()
    }
}

/// `(str(key), value)` pairs of a dict, in mapping order.
fn ordered_items<'py, T: FromPyObjectOwned<'py>>(
    dict: &Bound<'py, PyDict>,
) -> PyResult<Vec<(String, T)>> {
    dict.iter()
        .map(|(k, v)| Ok((k.str()?.to_string(), v.extract::<T>().map_err(Into::into)?)))
        .collect()
}

fn optional_items<'py, T: FromPyObjectOwned<'py>>(
    dict: Option<Bound<'py, PyDict>>,
) -> PyResult<Vec<(String, T)>> {
    match dict {
        Some(dict) => ordered_items(&dict),
        None => Ok(Vec::new()),
    }
}

/// `Mapping[str, float | str]` overrides, in mapping order — taken the way
/// `normalize_instance_overrides` reads them: a falsy argument is "no
/// overrides"; a truthy non-`Mapping` becomes the `NotAMapping` marker; a `str`
/// value is a SPICE expression, anything else goes through `float()` (a value
/// it rejects with `TypeError`/`ValueError` is carried as its `repr`, so the
/// reference's error is raised after the name checks, as there).
fn instance_values(values: Option<Bound<'_, PyAny>>) -> PyResult<Vec<(String, InstanceValue)>> {
    let Some(values) = values else {
        return Ok(Vec::new());
    };
    if !values.is_truthy()? {
        return Ok(Vec::new());
    }
    let items: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)> = if let Ok(dict) = values.cast::<PyDict>()
    {
        dict.iter().collect()
    } else if let Ok(mapping) = values.cast::<PyMapping>() {
        mapping
            .items()?
            .iter()
            .map(|item| item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>())
            .collect::<PyResult<_>>()?
    } else {
        return Ok(vec![(String::new(), InstanceValue::NotAMapping)]);
    };
    let py = values.py();
    items
        .into_iter()
        .map(|(k, v)| {
            let name = k.str()?.to_string();
            let value = if let Ok(text) = v.cast::<PyString>() {
                InstanceValue::Str(text.to_str()?.to_string())
            } else {
                match py.get_type::<PyFloat>().call1((&v,)) {
                    Ok(number) => InstanceValue::Num(number.extract::<f64>()?),
                    Err(err)
                        if err.is_instance_of::<PyTypeError>(py)
                            || err.is_instance_of::<PyValueError>(py) =>
                    {
                        InstanceValue::Invalid(v.repr()?.to_string())
                    }
                    Err(err) => return Err(err),
                }
            };
            Ok((name, value))
        })
        .collect()
}

fn device_card_to_py<'py>(py: Python<'py>, card: &DeviceCard) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("pdk", &card.pdk)?;
    dict.set_item("polarity", &card.polarity)?;
    dict.set_item("polarity_sign", card.polarity_sign)?;
    dict.set_item("corner", &card.corner)?;
    dict.set_item("temperature_c", card.temperature_c)?;
    dict.set_item("model_name", &card.model_name)?;
    dict.set_item("bin_name", &card.bin_name)?;
    dict.set_item("model_type", &card.model_type)?;
    dict.set_item("bsim4_version", card.bsim4_version)?;
    dict.set_item("source_version", card.source_version)?;
    dict.set_item(
        "model_parameters",
        params_to_py(py, &card.model_parameters)?,
    )?;
    dict.set_item(
        "instance_parameters",
        params_to_py(py, &card.instance_parameters)?,
    )?;
    dict.set_item("card_path", &card.card_path)?;
    dict.set_item("macro_name", card.macro_name.clone())?;
    dict.set_item("voltage", card.voltage.clone())?;
    dict.set_item("layout", card.layout.clone())?;
    let overrides = PyList::empty(py);
    for (name, value) in &card.instance_overrides {
        overrides.append(PyTuple::new(
            py,
            [
                name.into_pyobject(py)?.into_any(),
                value.into_pyobject(py)?.into_any(),
            ],
        )?)?;
    }
    dict.set_item("instance_overrides", PyTuple::new(py, overrides.iter())?)?;
    let applied = PyList::empty(py);
    for (name, value) in &card.macro_overrides {
        let value = match value {
            ParamValue::Num(x) => x.into_pyobject(py)?.into_any(),
            ParamValue::Str(text) => text.into_pyobject(py)?.into_any(),
        };
        applied.append(PyTuple::new(
            py,
            [name.into_pyobject(py)?.into_any(), value],
        )?)?;
    }
    dict.set_item("macro_overrides", PyTuple::new(py, applied.iter())?)?;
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
    dict.set_item("mulu0", card.mulu0)?;
    dict.set_item("card_u0", card.card_u0)?;
    Ok(dict)
}

fn passive_to_py<'py>(py: Python<'py>, passive: &ExpandedPassive) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("model", &passive.model)?;
    dict.set_item("subckt", &passive.subckt)?;
    dict.set_item("internal_nodes", passive.internal_nodes.clone())?;
    let elements = |items: &Vec<(String, String, String, f64)>| -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for (name, a, b, value) in items {
            list.append((name.as_str(), a.as_str(), b.as_str(), *value))?;
        }
        Ok(list)
    };
    dict.set_item("resistors", elements(&passive.resistors)?)?;
    dict.set_item("capacitors", elements(&passive.capacitors)?)?;
    Ok(dict)
}

/// `normalize_instance_overrides(values, allowed, where)`: sorted
/// `((lower-case name, float), ...)`; errors are `ValueError` with the
/// reference messages.
#[pyfunction]
#[pyo3(name = "pdk_normalize_instance_overrides", signature = (values, allowed, r#where))]
pub(crate) fn pdk_normalize_instance_overrides<'py>(
    py: Python<'py>,
    values: Option<Bound<'py, PyAny>>,
    allowed: Vec<String>,
    r#where: String,
) -> PyResult<Bound<'py, PyTuple>> {
    let values = instance_values(values)?;
    let items = co_pdk::normalize_instance_overrides(&values, &allowed, &r#where)
        .map_err(pdk_error_to_py)?;
    PyTuple::new(py, items)
}

/// The PDK's constant tables: `{"corners": (...)}` for every PDK, plus
/// `"supported_models"` (TSMC65, GPDK045), `"voltages"` / `"mos_flavours"`
/// (TSMC65) and `"passive_models"` (GPDK045).
#[pyfunction]
#[pyo3(name = "pdk_constants")]
pub(crate) fn pdk_constants<'py>(py: Python<'py>, pdk: &str) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "corners",
        PyTuple::new(py, co_pdk::corners(pdk).map_err(pdk_error_to_py)?)?,
    )?;
    match pdk.to_lowercase().as_str() {
        "tsmc65" | "tsmc65n" => {
            dict.set_item(
                "supported_models",
                PyTuple::new(py, co_pdk::tsmc65_supported_models())?,
            )?;
            dict.set_item("voltages", PyTuple::new(py, co_pdk::tsmc65_voltages())?)?;
            dict.set_item("mos_flavours", PyTuple::new(py, co_pdk::tsmc65_flavours())?)?;
        }
        "gpdk045" => {
            dict.set_item(
                "supported_models",
                PyTuple::new(py, co_pdk::gpdk045_supported_models())?,
            )?;
            dict.set_item(
                "passive_models",
                PyTuple::new(py, co_pdk::passive_models())?,
            )?;
        }
        _ => {}
    }
    Ok(dict)
}

/// `normalize_corner` of a PDK. `None` selects the FreePDK45/SKY130 default.
#[pyfunction]
#[pyo3(name = "pdk_normalize_corner", signature = (pdk, corner=None))]
pub(crate) fn pdk_normalize_corner(pdk: &str, corner: Option<&str>) -> PyResult<String> {
    co_pdk::normalize_corner(pdk, corner).map_err(pdk_error_to_py)
}

/// `normalize_polarity` of FreePDK45 / SKY130 / TSMC28 / TSMC65.
#[pyfunction]
#[pyo3(name = "pdk_normalize_polarity")]
pub(crate) fn pdk_normalize_polarity(pdk: &str, polarity: &str) -> PyResult<String> {
    co_pdk::normalize_polarity(pdk, polarity).map_err(pdk_error_to_py)
}

/// `normalize_model` of TSMC65 (`(macro, polarity, flavour)`) or GPDK045
/// (`(subckt, polarity, suffix)`).
#[pyfunction]
#[pyo3(name = "pdk_normalize_model")]
pub(crate) fn pdk_normalize_model(
    pdk: &str,
    model: &str,
) -> PyResult<(String, &'static str, String)> {
    match pdk.to_lowercase().as_str() {
        "tsmc65" | "tsmc65n" => co_pdk::tsmc65_normalize_model(model).map_err(pdk_error_to_py),
        "gpdk045" => co_pdk::gpdk045_normalize_model(model)
            .map(|d| (d.subckt, d.polarity, d.suffix.to_string()))
            .map_err(pdk_error_to_py),
        other => Err(PyValueError::new_err(format!(
            "normalize_model is defined for tsmc65 and gpdk045, not {other:?}"
        ))),
    }
}

/// TSMC65 `normalize_voltage`.
#[pyfunction]
#[pyo3(name = "pdk_tsmc65_normalize_voltage")]
pub(crate) fn pdk_tsmc65_normalize_voltage(voltage: &str) -> PyResult<&'static str> {
    co_pdk::tsmc65_normalize_voltage(voltage).map_err(pdk_error_to_py)
}

/// GPDK045 `normalize_passive`: `(cell_or_subckt_name, subckt)`.
#[pyfunction]
#[pyo3(name = "pdk_gpdk045_normalize_passive")]
pub(crate) fn pdk_gpdk045_normalize_passive(model: &str) -> PyResult<(String, String)> {
    co_pdk::normalize_passive(model).map_err(pdk_error_to_py)
}

/// FreePDK45 `corner_card_dir(polarity, corner)`.
#[pyfunction]
#[pyo3(name = "pdk_freepdk45_corner_card_dir", signature = (polarity, corner=None))]
pub(crate) fn pdk_freepdk45_corner_card_dir(
    polarity: &str,
    corner: Option<&str>,
) -> PyResult<&'static str> {
    co_pdk::freepdk45_corner_card_dir(polarity, corner).map_err(pdk_error_to_py)
}

/// FreePDK45 `freepdk45_card_path(polarity, corner)` under `root` (`PDK_ROOT`).
#[pyfunction]
#[pyo3(name = "pdk_freepdk45_card_path", signature = (root, polarity, corner=None))]
pub(crate) fn pdk_freepdk45_card_path(
    root: &str,
    polarity: &str,
    corner: Option<&str>,
) -> PyResult<String> {
    co_pdk::freepdk45_card_path(root, polarity, corner).map_err(pdk_error_to_py)
}

/// SKY130 `sky130_card_filename(polarity, width_um, length_um, corner)`.
#[pyfunction]
#[pyo3(name = "pdk_sky130_card_filename", signature = (polarity, width_um, length_um, corner=None))]
pub(crate) fn pdk_sky130_card_filename(
    polarity: &str,
    width_um: f64,
    length_um: f64,
    corner: Option<&str>,
) -> PyResult<String> {
    co_pdk::sky130_card_filename(polarity, width_um, length_um, corner).map_err(pdk_error_to_py)
}

/// A `device_card` request from its keyword arguments as a dict (the device
/// wrappers' `card_request`): the same names, defaults and conversions as
/// [`PyCompiledPdk::device_card`]. Keys left out keep their defaults; the
/// geometry keys may be omitted (the silicon campaign fills them per candidate).
pub(crate) fn device_request_from_kwargs(kwargs: &Bound<'_, PyAny>) -> PyResult<DeviceRequest> {
    let kwargs = kwargs
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("device card request must be a dict"))?;
    const KNOWN: [&str; 19] = [
        "polarity",
        "width_um",
        "length_um",
        "pdk",
        "model",
        "section",
        "bin_selector",
        "nf",
        "mult",
        "corner",
        "temperature_c",
        "mismatch_v",
        "mismatch",
        "reference_width_um",
        "instance_parameters",
        "instance",
        "layout",
        "voltage",
        "process",
    ];
    for key in kwargs.keys() {
        let name = key.str()?.to_string();
        if !KNOWN.contains(&name.as_str()) {
            return Err(PyTypeError::new_err(format!(
                "unknown device card request field {name:?}"
            )));
        }
    }
    let defaults = DeviceRequest::default();
    let dict_field = |key: &str| -> PyResult<Option<Bound<'_, PyDict>>> {
        match kwargs.get_item(key)? {
            Some(value) if !value.is_none() => {
                Ok(Some(value.cast_into::<PyDict>().map_err(|_| {
                    PyTypeError::new_err(format!("{key} must be a dict"))
                })?))
            }
            _ => Ok(None),
        }
    };
    Ok(DeviceRequest {
        polarity: required(kwargs, "polarity")?,
        pdk: optional_field(kwargs, "pdk")?,
        model: optional_field(kwargs, "model")?,
        section: optional_field(kwargs, "section")?,
        bin_selector: optional_field(kwargs, "bin_selector")?.unwrap_or(defaults.bin_selector),
        width_um: optional_field(kwargs, "width_um")?.unwrap_or(defaults.width_um),
        length_um: optional_field(kwargs, "length_um")?.unwrap_or(defaults.length_um),
        nf: optional_field(kwargs, "nf")?.unwrap_or(defaults.nf),
        mult: optional_field(kwargs, "mult")?.unwrap_or(defaults.mult),
        corner: optional_field(kwargs, "corner")?,
        temperature_c: optional_field(kwargs, "temperature_c")?.unwrap_or(defaults.temperature_c),
        mismatch_v: optional_field(kwargs, "mismatch_v")?.unwrap_or(defaults.mismatch_v),
        misa: optional_field(kwargs, "mismatch")?.unwrap_or(defaults.misa),
        reference_width_um: optional_field(kwargs, "reference_width_um")?,
        instance_parameters: optional_items::<f64>(dict_field("instance_parameters")?)?,
        instance: instance_values(kwargs.get_item("instance")?)?,
        layout: optional_field(kwargs, "layout")?,
        voltage: optional_field(kwargs, "voltage")?,
        process: optional_items::<f64>(dict_field("process")?)?,
    })
}
