//! SPICE/Spectre front end (co-spice) — Python surface.
//!
//! Thin PyO3 wrappers over `co_spice`: the HSPICE expression scope
//! (`ScopeInner`), the deck parser and elaborator, and the Spectre model-library
//! and netlist readers. `co-pdk` consumes the same code directly in Rust;
//! `circuitopt.spice.spectre_import` uses the netlist reader, and the rest is
//! the inspection/regression surface (`tools/pdk_card_digests.py`, tests).
//! Canonical trees keep the field names of the former Python dataclasses
//! (kind/location/text/name/arguments/parameters/terminals/statements/
//! subcircuits/sections/top_level/path); `location` is `(path, first, last)`.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyList, PyTuple};

use co_spice::{
    ErrorKind as SpiceErrorKind, EvalCtx, LibrarySection, NumericModel, ParamValue,
    ParameterAssignment, ScopeInner, SpiceError, SpiceModelLibrary, Statement, Subcircuit,
    decode_ascii_ignore, elaborate_library, logical_lines, parse_assignments,
    parse_spice_library_text, parse_spice_number, select_library_sections,
};
use co_spice::{
    OrderedMap, SpectreModel, SpectreModelLibrary, SpectreNetlist, SpectreOrderEntry,
    SpectreSection, SpectreStatement, SpectreSubckt, SpectreSyntaxError as RustSpectreSyntaxError,
};

// SPICE expression engine exceptions. The hierarchy mirrors the Python
// reference exactly (all are `ValueError` subclasses), so the parity harness
// can match on `type(exc).__name__`:
//   SpiceExpressionError < ValueError
//   UnknownSymbolError   < SpiceExpressionError
//   ParameterCycleError  < SpiceExpressionError
create_exception!(circuitopt_core, SpiceExpressionError, PyValueError);
create_exception!(circuitopt_core, UnknownSymbolError, SpiceExpressionError);
create_exception!(circuitopt_core, ParameterCycleError, SpiceExpressionError);
// Deck-parser / elaborator exceptions (direct `ValueError` subclasses):
//   SpiceSyntaxError      < ValueError
//   SpiceElaborationError < ValueError
create_exception!(circuitopt_core, SpiceSyntaxError, PyValueError);
create_exception!(circuitopt_core, SpiceElaborationError, PyValueError);
// Spectre reader exceptions (direct `ValueError` subclasses, as in Python):
//   SpectreModelSyntaxError < ValueError   (model-library reader)
//   SpectreSyntaxError      < ValueError   (netlist reader; carries `.line`)
create_exception!(circuitopt_core, SpectreModelSyntaxError, PyValueError);
create_exception!(circuitopt_core, SpectreSyntaxError, PyValueError);

/// Map a `co-spice` error onto the matching Python exception class by kind.
pub(crate) fn spice_error_to_py(error: SpiceError) -> PyErr {
    match error.kind {
        SpiceErrorKind::Expression | SpiceErrorKind::Arithmetic => {
            SpiceExpressionError::new_err(error.message)
        }
        SpiceErrorKind::UnknownSymbol => UnknownSymbolError::new_err(error.message),
        SpiceErrorKind::ParameterCycle => ParameterCycleError::new_err(error.message),
        SpiceErrorKind::Syntax => SpiceSyntaxError::new_err(error.message),
        SpiceErrorKind::Elaboration => SpiceElaborationError::new_err(error.message),
        SpiceErrorKind::SpectreModelSyntax => SpectreModelSyntaxError::new_err(error.message),
        SpiceErrorKind::Io => PyOSError::new_err(error.message),
    }
}

/// Lower-case the keys of an optional seed map, mirroring the Python
/// `EvaluationScope` constructor (`{str(name).lower(): float(value)}`).
fn lower_keys(values: Option<HashMap<String, f64>>) -> HashMap<String, f64> {
    values
        .map(|map| {
            map.into_iter()
                .map(|(name, value)| (name.to_lowercase(), value))
                .collect()
        })
        .unwrap_or_default()
}

/// Case-insensitive lazy HSPICE parameter scope (the former Python
/// `EvaluationScope` API).
///
/// Every method takes `&self` (interior mutability) and releases the GIL for
/// the core work, so a single scope can be shared and resolved concurrently.
#[pyclass]
pub(crate) struct SpiceScope {
    inner: Arc<ScopeInner>,
}

#[pymethods]
impl SpiceScope {
    #[new]
    #[pyo3(signature = (values=None))]
    fn new(values: Option<Bound<'_, PyDict>>) -> PyResult<Self> {
        // `{str(name).lower(): float(value)}` in mapping order (the order
        // `evaluate_all` reports eager values in).
        let mut seed = co_spice::ParamMap::new();
        if let Some(values) = values {
            for (name, value) in values.iter() {
                seed.insert(
                    name.str()?.to_string().to_lowercase(),
                    value.extract::<f64>()?,
                );
            }
        }
        Ok(Self {
            inner: ScopeInner::new_root(seed),
        })
    }

    /// Bind `name` to a lazily-evaluated expression.
    fn define(&self, name: &str, expression: &str) {
        self.inner.define(name, expression);
    }

    /// Bind `name` to an eager numeric value.
    fn set_value(&self, name: &str, value: f64) {
        self.inner.set_value(name, value);
    }

    /// Register a user-defined parameter function with `formals` -> `expression`.
    #[pyo3(signature = (name, formals, expression))]
    fn define_function(&self, name: &str, formals: Vec<String>, expression: &str) {
        self.inner.define_function(name, &formals, expression);
    }

    /// Resolve a symbol to its numeric value.
    fn resolve_symbol(&self, py: Python<'_>, name: &str) -> PyResult<f64> {
        let inner = self.inner.clone();
        let name = name.to_string();
        py.detach(move || {
            let mut ctx = EvalCtx::new();
            inner.resolve_symbol(&name, &mut ctx)
        })
        .map_err(spice_error_to_py)
    }

    /// Evaluate a free-standing expression in this scope.
    fn evaluate(&self, py: Python<'_>, expression: &str) -> PyResult<f64> {
        let inner = self.inner.clone();
        let expression = expression.to_string();
        py.detach(move || inner.evaluate(&expression))
            .map_err(spice_error_to_py)
    }

    /// Resolve every lazy parameter; return a snapshot of all values.
    fn evaluate_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let inner = self.inner.clone();
        let values = py
            .detach(move || inner.evaluate_all())
            .map_err(spice_error_to_py)?;
        // A `dict` in the reference's insertion order.
        let dict = PyDict::new(py);
        for (key, value) in &values {
            dict.set_item(key, *value)?;
        }
        Ok(dict)
    }
}

/// One-shot evaluation: `SpiceScope(values).evaluate(expression)`.
#[pyfunction]
#[pyo3(signature = (expression, values=None))]
pub(crate) fn spice_eval(
    py: Python<'_>,
    expression: &str,
    values: Option<HashMap<String, f64>>,
) -> PyResult<f64> {
    let values = lower_keys(values);
    let expression = expression.to_string();
    py.detach(move || co_spice::spice_eval(&expression, values))
        .map_err(spice_error_to_py)
}

/// Read a SPICE library file as the reference does (`encoding="ascii"`,
/// `errors="strict"`): reject any non-ASCII byte.
fn read_ascii_file(path: &str) -> PyResult<String> {
    let bytes = std::fs::read(path).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
    if let Some(offset) = bytes.iter().position(|b| *b >= 0x80) {
        return Err(PyValueError::new_err(format!(
            "'ascii' codec can't decode byte in {path} at position {offset}"
        )));
    }
    Ok(String::from_utf8(bytes).expect("ascii bytes are valid utf-8"))
}

fn assignment_to_py<'py>(
    py: Python<'py>,
    assignment: &ParameterAssignment,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &assignment.name)?;
    dict.set_item("expression", &assignment.expression)?;
    dict.set_item("formal_parameters", assignment.formal_parameters.clone())?;
    Ok(dict)
}

fn statement_to_py<'py>(py: Python<'py>, statement: &Statement) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("kind", &statement.kind)?;
    dict.set_item(
        "location",
        (
            statement.location.path.as_str(),
            statement.location.first_line,
            statement.location.last_line,
        ),
    )?;
    dict.set_item("text", &statement.text)?;
    dict.set_item("name", statement.name.clone())?;
    dict.set_item("arguments", statement.arguments.clone())?;
    let parameters = statement
        .parameters
        .iter()
        .map(|a| assignment_to_py(py, a))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("parameters", PyList::new(py, parameters)?)?;
    Ok(dict)
}

fn subcircuit_to_py<'py>(py: Python<'py>, sub: &Subcircuit) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &sub.name)?;
    dict.set_item(
        "location",
        (
            sub.location.path.as_str(),
            sub.location.first_line,
            sub.location.last_line,
        ),
    )?;
    dict.set_item("terminals", sub.terminals.clone())?;
    let parameters = sub
        .parameters
        .iter()
        .map(|a| assignment_to_py(py, a))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("parameters", PyList::new(py, parameters)?)?;
    let statements = sub
        .statements
        .iter()
        .map(|s| statement_to_py(py, s))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("statements", PyList::new(py, statements)?)?;
    Ok(dict)
}

fn section_to_py<'py>(py: Python<'py>, section: &LibrarySection) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &section.name)?;
    dict.set_item(
        "location",
        (
            section.location.path.as_str(),
            section.location.first_line,
            section.location.last_line,
        ),
    )?;
    let statements = section
        .statements
        .iter()
        .map(|s| statement_to_py(py, s))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("statements", PyList::new(py, statements)?)?;
    let subcircuits = PyDict::new(py);
    for (key, sub) in section.subcircuits.iter() {
        subcircuits.set_item(key, subcircuit_to_py(py, sub)?)?;
    }
    dict.set_item("subcircuits", subcircuits)?;
    Ok(dict)
}

fn library_to_py<'py>(
    py: Python<'py>,
    library: &SpiceModelLibrary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", &library.path)?;
    dict.set_item("top_level", section_to_py(py, &library.top_level)?)?;
    let sections = PyDict::new(py);
    for (key, section) in library.sections.iter() {
        sections.set_item(key, section_to_py(py, section)?)?;
    }
    dict.set_item("sections", sections)?;
    Ok(dict)
}

fn numeric_model_to_py<'py>(py: Python<'py>, model: &NumericModel) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &model.name)?;
    dict.set_item("model_type", &model.model_type)?;
    let parameters = PyDict::new(py);
    for (key, value) in &model.parameters {
        parameters.set_item(key, *value)?;
    }
    dict.set_item("parameters", parameters)?;
    Ok(dict)
}

/// `parse_spice_number(text)` — a SPICE numeric literal to `f64`.
#[pyfunction]
pub(crate) fn spice_parse_number(py: Python<'_>, text: String) -> PyResult<f64> {
    py.detach(move || parse_spice_number(&text))
        .map_err(spice_error_to_py)
}

/// One logical line: its joined text plus a `(path, first_line, last_line)` tuple.
type LogicalLine = (String, (String, usize, usize));

/// `logical_lines(text, path)` -> `[(text, (path, first, last)), ...]`.
#[pyfunction]
#[pyo3(signature = (text, path=String::from("<string>")))]
pub(crate) fn spice_logical_lines(
    py: Python<'_>,
    text: String,
    path: String,
) -> PyResult<Vec<LogicalLine>> {
    let lines = py
        .detach(move || logical_lines(&text, &path))
        .map_err(spice_error_to_py)?;
    Ok(lines
        .into_iter()
        .map(|(text, loc)| (text, (loc.path, loc.first_line, loc.last_line)))
        .collect())
}

/// `parse_assignments(text)` -> `[{name, expression, formal_parameters}, ...]`.
#[pyfunction]
pub(crate) fn spice_parse_assignments(py: Python<'_>, text: String) -> PyResult<Bound<'_, PyList>> {
    let parsed = py
        .detach(move || parse_assignments(&text))
        .map_err(spice_error_to_py)?;
    let items = parsed
        .iter()
        .map(|a| assignment_to_py(py, a))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

/// `parse_spice_library(path)` -> canonical library tree.
///
/// `errors="strict"` (default) is the reference's `encoding="ascii"` read;
/// `errors="ignore"` drops every non-ASCII byte first (the TSMC65 deck read).
#[pyfunction]
#[pyo3(signature = (path, errors="strict"))]
pub(crate) fn spice_parse_library<'py>(
    py: Python<'py>,
    path: String,
    errors: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let text = match errors {
        "strict" => read_ascii_file(&path)?,
        "ignore" => {
            let bytes =
                std::fs::read(&path).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
            decode_ascii_ignore(&bytes)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "errors must be 'strict' or 'ignore', not {other:?}"
            )));
        }
    };
    let library = py
        .detach(move || parse_spice_library_text(&text, &path))
        .map_err(spice_error_to_py)?;
    library_to_py(py, &library)
}

/// `parse_spice_library_text(text, path)` -> canonical library tree.
#[pyfunction]
#[pyo3(signature = (text, path=String::from("<string>")))]
pub(crate) fn spice_parse_library_text(
    py: Python<'_>,
    text: String,
    path: String,
) -> PyResult<Bound<'_, PyDict>> {
    let library = py
        .detach(move || parse_spice_library_text(&text, &path))
        .map_err(spice_error_to_py)?;
    library_to_py(py, &library)
}

/// `select_library_sections(path, sections)` -> ordered, de-duplicated names.
#[pyfunction]
pub(crate) fn spice_select_sections(
    py: Python<'_>,
    path: String,
    sections: Vec<String>,
) -> PyResult<Vec<String>> {
    let text = read_ascii_file(&path)?;
    py.detach(move || -> Result<Vec<String>, SpiceError> {
        let library = parse_spice_library_text(&text, &path)?;
        let selection = select_library_sections(&library, &sections, true)?;
        Ok(selection.names)
    })
    .map_err(spice_error_to_py)
}

/// `elaborate(path, sections, overrides)` -> `{model_name: {name, model_type,
/// parameters}}` for the section-level `.model` statements.
#[pyfunction]
#[pyo3(signature = (path, sections, overrides=None))]
pub(crate) fn spice_elaborate(
    py: Python<'_>,
    path: String,
    sections: Vec<String>,
    overrides: Option<HashMap<String, f64>>,
) -> PyResult<Bound<'_, PyDict>> {
    let text = read_ascii_file(&path)?;
    let initial = lower_keys(overrides);
    let models = py
        .detach(move || -> Result<Vec<(String, NumericModel)>, SpiceError> {
            let library = parse_spice_library_text(&text, &path)?;
            let elaborated = elaborate_library(&library, &sections, initial, true)?;
            let mut out = Vec::new();
            for (key, statement) in elaborated.models.iter() {
                out.push((key.clone(), elaborated.numeric_model(statement)?));
            }
            Ok(out)
        })
        .map_err(spice_error_to_py)?;
    let dict = PyDict::new(py);
    for (key, model) in &models {
        dict.set_item(key, numeric_model_to_py(py, model)?)?;
    }
    Ok(dict)
}

/// Extract a `Mapping[str, float | str]` into ordered `(name, ParamValue)` pairs.
fn extract_param_values(params: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, ParamValue)>> {
    let mut out = Vec::new();
    if let Some(dict) = params {
        for (key, value) in dict.iter() {
            let name: String = key.extract()?;
            let value = if let Ok(number) = value.extract::<f64>() {
                ParamValue::Num(number)
            } else {
                ParamValue::Str(value.extract::<String>()?)
            };
            out.push((name, value));
        }
    }
    Ok(out)
}

/// `elaborate_instance(path, sections, subckt, params, overrides)` -> the
/// numericized `.model` statements and elements of one subcircuit instance.
#[pyfunction]
#[pyo3(signature = (path, sections, subckt, params=None, overrides=None))]
pub(crate) fn spice_elaborate_instance<'py>(
    py: Python<'py>,
    path: String,
    sections: Vec<String>,
    subckt: String,
    params: Option<Bound<'_, PyDict>>,
    overrides: Option<HashMap<String, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let text = read_ascii_file(&path)?;
    let initial = lower_keys(overrides);
    let param_values = extract_param_values(params.as_ref())?;
    // (kind, name, numeric parameters) for one numericized element statement.
    type ElementNumeric = (String, String, co_spice::ParamMap);
    let (models, elements): (Vec<NumericModel>, Vec<ElementNumeric>) = py
        .detach(move || -> Result<_, SpiceError> {
            let library = parse_spice_library_text(&text, &path)?;
            let elaborated = elaborate_library(&library, &sections, initial, true)?;
            let instance = elaborated.instantiate(&subckt, &param_values)?;
            let mut model_out = Vec::new();
            for statement in instance.model_statements() {
                model_out.push(instance.numeric_model(statement, None)?);
            }
            let mut element_out = Vec::new();
            for statement in instance.elements() {
                let parameters = instance.numeric_parameters(statement, None)?;
                element_out.push((
                    statement.kind.clone(),
                    statement.name.clone().unwrap_or_default(),
                    parameters,
                ));
            }
            Ok((model_out, element_out))
        })
        .map_err(spice_error_to_py)?;
    let dict = PyDict::new(py);
    let model_items = models
        .iter()
        .map(|m| numeric_model_to_py(py, m))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("models", PyList::new(py, model_items)?)?;
    let mut element_items = Vec::new();
    for (kind, name, parameters) in &elements {
        let element = PyDict::new(py);
        element.set_item("kind", kind)?;
        element.set_item("name", name)?;
        let params = PyDict::new(py);
        for (key, value) in parameters {
            params.set_item(key, *value)?;
        }
        element.set_item("parameters", params)?;
        element_items.push(element);
    }
    dict.set_item("elements", PyList::new(py, element_items)?)?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// Expression dependency walk.
// ---------------------------------------------------------------------------

/// `expression_symbols(expression)` -> `frozenset[str] | None`.
#[pyfunction]
pub(crate) fn spice_expression_symbols(
    py: Python<'_>,
    expression: String,
) -> PyResult<Option<Bound<'_, PyFrozenSet>>> {
    let symbols = py
        .detach(move || co_spice::expression_symbols(&expression))
        .map_err(spice_error_to_py)?;
    symbols
        .map(|set| PyFrozenSet::new(py, set.iter()))
        .transpose()
}

// ---------------------------------------------------------------------------
// Spectre model-library parser (`co_spice::spectre_models`).
//
// Shapes mirror the Python dataclasses 1:1 (tuples where Python has tuples,
// insertion-ordered dicts where Python has dicts):
//   library  = {"path", "sections": {name: section}}
//   section  = {"name", "parameters": {..}, "includes": [(file, sec|None)],
//               "subckts": {key: subckt}, "models": {key: model},
//               "statistics": [{"process": {..}, "mismatch": {..}}],
//               "other": [str], "order": [("parameters", {..}) |
//               ("include", (file, sec|None))]}
//   subckt   = {"name", "ports": tuple, "inline", "parameters": {..},
//               "instances": [{"name", "nodes": tuple, "master", "parameters"}],
//               "models": [model], "includes": [(file, sec|None)]}
//   model    = {"name", "kind", "bins": [{"index", "parameters": {..}}]}
// ---------------------------------------------------------------------------

fn str_map_to_py<'py>(py: Python<'py>, map: &OrderedMap<String>) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in map.iter() {
        dict.set_item(key, value)?;
    }
    Ok(dict)
}

fn includes_to_py<'py>(
    py: Python<'py>,
    includes: &[(String, Option<String>)],
) -> PyResult<Bound<'py, PyList>> {
    let items = includes
        .iter()
        .map(|(file, section)| {
            PyTuple::new(
                py,
                [
                    file.into_pyobject(py)?.into_any(),
                    section.into_pyobject(py)?,
                ],
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

fn spectre_model_to_py<'py>(py: Python<'py>, model: &SpectreModel) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &model.name)?;
    dict.set_item("kind", &model.kind)?;
    let bins = model
        .bins
        .iter()
        .map(|bin| {
            let item = PyDict::new(py);
            item.set_item("index", bin.index)?;
            item.set_item("parameters", str_map_to_py(py, &bin.parameters)?)?;
            Ok(item)
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("bins", PyList::new(py, bins)?)?;
    Ok(dict)
}

fn spectre_subckt_to_py<'py>(py: Python<'py>, sub: &SpectreSubckt) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &sub.name)?;
    dict.set_item("ports", PyTuple::new(py, &sub.ports)?)?;
    dict.set_item("inline", sub.inline)?;
    dict.set_item("parameters", str_map_to_py(py, &sub.parameters)?)?;
    let instances = sub
        .instances
        .iter()
        .map(|inst| {
            let item = PyDict::new(py);
            item.set_item("name", &inst.name)?;
            item.set_item("nodes", PyTuple::new(py, &inst.nodes)?)?;
            item.set_item("master", &inst.master)?;
            item.set_item("parameters", str_map_to_py(py, &inst.parameters)?)?;
            Ok(item)
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("instances", PyList::new(py, instances)?)?;
    let models = sub
        .models
        .iter()
        .map(|m| spectre_model_to_py(py, m))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("models", PyList::new(py, models)?)?;
    dict.set_item("includes", includes_to_py(py, &sub.includes)?)?;
    Ok(dict)
}

fn spectre_section_to_py<'py>(
    py: Python<'py>,
    section: &SpectreSection,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &section.name)?;
    dict.set_item("parameters", str_map_to_py(py, &section.parameters)?)?;
    dict.set_item("includes", includes_to_py(py, &section.includes)?)?;
    let subckts = PyDict::new(py);
    for (key, sub) in section.subckts.iter() {
        subckts.set_item(key, spectre_subckt_to_py(py, sub)?)?;
    }
    dict.set_item("subckts", subckts)?;
    let models = PyDict::new(py);
    for (key, model) in section.models.iter() {
        models.set_item(key, spectre_model_to_py(py, model)?)?;
    }
    dict.set_item("models", models)?;
    let statistics = section
        .statistics
        .iter()
        .map(|stats| {
            let item = PyDict::new(py);
            item.set_item("process", str_map_to_py(py, &stats.process)?)?;
            item.set_item("mismatch", str_map_to_py(py, &stats.mismatch)?)?;
            Ok(item)
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("statistics", PyList::new(py, statistics)?)?;
    dict.set_item("other", section.other.clone())?;
    let order = section
        .order
        .iter()
        .map(|entry| -> PyResult<Bound<'py, PyTuple>> {
            match entry {
                SpectreOrderEntry::Parameters(map) => PyTuple::new(
                    py,
                    [
                        "parameters".into_pyobject(py)?.into_any(),
                        str_map_to_py(py, map)?.into_any(),
                    ],
                ),
                SpectreOrderEntry::Include(file, sec) => {
                    let payload = PyTuple::new(
                        py,
                        [file.into_pyobject(py)?.into_any(), sec.into_pyobject(py)?],
                    )?;
                    PyTuple::new(
                        py,
                        ["include".into_pyobject(py)?.into_any(), payload.into_any()],
                    )
                }
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("order", PyList::new(py, order)?)?;
    Ok(dict)
}

fn spectre_library_to_py<'py>(
    py: Python<'py>,
    library: &SpectreModelLibrary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", &library.path)?;
    let sections = PyDict::new(py);
    for (key, section) in library.sections.iter() {
        sections.set_item(key, spectre_section_to_py(py, section)?)?;
    }
    dict.set_item("sections", sections)?;
    Ok(dict)
}

/// `split_assignments(text)` -> ordered `{name: expression}`.
#[pyfunction]
pub(crate) fn spectre_split_assignments(
    py: Python<'_>,
    text: String,
) -> PyResult<Bound<'_, PyDict>> {
    let parsed = py
        .detach(move || co_spice::split_spectre_assignments(&text))
        .map_err(spice_error_to_py)?;
    str_map_to_py(py, &parsed)
}

/// `parse_spectre_model_library_text(text, path)` -> library tree.
#[pyfunction]
#[pyo3(signature = (text, path=String::from("<text>")))]
pub(crate) fn spectre_parse_model_library_text(
    py: Python<'_>,
    text: String,
    path: String,
) -> PyResult<Bound<'_, PyDict>> {
    let library = py
        .detach(move || co_spice::parse_spectre_model_library_text(&text, &path))
        .map_err(spice_error_to_py)?;
    spectre_library_to_py(py, &library)
}

/// `parse_spectre_model_library(path)` -> library tree (UTF-8, errors ignored).
#[pyfunction]
pub(crate) fn spectre_parse_model_library(
    py: Python<'_>,
    path: String,
) -> PyResult<Bound<'_, PyDict>> {
    let library = py
        .detach(move || co_spice::parse_spectre_model_library(&path))
        .map_err(spice_error_to_py)?;
    spectre_library_to_py(py, &library)
}

// ---------------------------------------------------------------------------
// Spectre netlist reader (`co_spice::spectre_netlist`).
//
//   netlist   = {"path": str | None, "statements": [statement]}
//   statement = {"type": "Instance", "name", "terminals": tuple, "master",
//                "params": {..}, "line"}
//             | {"type": "Directive", "name", "keyword", "params", "line"}
//             | {"type": "Include", "path", "section", "ahdl", "line"}
//             | {"type": "Global", "nodes": tuple, "line"}
//             | {"type": "Language", "lang", "line"}
//             | {"type": "Unknown", "text", "line"}
// ---------------------------------------------------------------------------

fn netlist_error_to_py(py: Python<'_>, error: RustSpectreSyntaxError) -> PyErr {
    let err = SpectreSyntaxError::new_err(error.to_string());
    if let Err(attr) = err.value(py).setattr("line", error.line) {
        return attr;
    }
    err
}

fn spectre_statement_to_py<'py>(
    py: Python<'py>,
    statement: &SpectreStatement,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match statement {
        SpectreStatement::Instance {
            name,
            terminals,
            master,
            params,
            line,
        } => {
            dict.set_item("type", "Instance")?;
            dict.set_item("name", name)?;
            dict.set_item("terminals", PyTuple::new(py, terminals)?)?;
            dict.set_item("master", master)?;
            dict.set_item("params", str_map_to_py(py, params)?)?;
            dict.set_item("line", line)?;
        }
        SpectreStatement::Directive {
            name,
            keyword,
            params,
            line,
        } => {
            dict.set_item("type", "Directive")?;
            dict.set_item("name", name)?;
            dict.set_item("keyword", keyword)?;
            dict.set_item("params", str_map_to_py(py, params)?)?;
            dict.set_item("line", line)?;
        }
        SpectreStatement::Include {
            path,
            section,
            ahdl,
            line,
        } => {
            dict.set_item("type", "Include")?;
            dict.set_item("path", path)?;
            dict.set_item("section", section)?;
            dict.set_item("ahdl", ahdl)?;
            dict.set_item("line", line)?;
        }
        SpectreStatement::Global { nodes, line } => {
            dict.set_item("type", "Global")?;
            dict.set_item("nodes", PyTuple::new(py, nodes)?)?;
            dict.set_item("line", line)?;
        }
        SpectreStatement::Language { lang, line } => {
            dict.set_item("type", "Language")?;
            dict.set_item("lang", lang)?;
            dict.set_item("line", line)?;
        }
        SpectreStatement::Unknown { text, line } => {
            dict.set_item("type", "Unknown")?;
            dict.set_item("text", text)?;
            dict.set_item("line", line)?;
        }
    }
    Ok(dict)
}

fn spectre_netlist_to_py<'py>(
    py: Python<'py>,
    netlist: &SpectreNetlist,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", netlist.path.clone())?;
    let statements = netlist
        .statements
        .iter()
        .map(|s| spectre_statement_to_py(py, s))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("statements", PyList::new(py, statements)?)?;
    Ok(dict)
}

/// `parse_spectre_netlist(text, path=None)` -> `{"path", "statements"}`.
#[pyfunction]
#[pyo3(signature = (text, path=None))]
pub(crate) fn spectre_parse_netlist(
    py: Python<'_>,
    text: String,
    path: Option<String>,
) -> PyResult<Bound<'_, PyDict>> {
    let netlist = py
        .detach(move || co_spice::parse_spectre_netlist(&text, path.as_deref()))
        .map_err(|e| netlist_error_to_py(py, e))?;
    spectre_netlist_to_py(py, &netlist)
}

/// `parse_statement(text, line=...)` -> one statement dict.
#[pyfunction]
pub(crate) fn spectre_parse_statement(
    py: Python<'_>,
    text: String,
    line: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let statement =
        co_spice::parse_spectre_statement(&text, line).map_err(|e| netlist_error_to_py(py, e))?;
    spectre_statement_to_py(py, &statement)
}

/// `logical_lines(text)` -> `[(line_number, statement), ...]`.
#[pyfunction]
pub(crate) fn spectre_logical_lines(py: Python<'_>, text: String) -> Vec<(usize, String)> {
    py.detach(move || co_spice::spectre_logical_lines(&text))
}

/// `tokenize(line)` -> tokens, still escaped.
#[pyfunction]
pub(crate) fn spectre_tokenize(line: &str) -> Vec<String> {
    co_spice::spectre_tokenize(line)
}

/// `unescape(token)`.
#[pyfunction]
pub(crate) fn spectre_unescape(token: &str) -> String {
    co_spice::spectre_unescape(token)
}
