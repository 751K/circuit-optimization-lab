//! co-py - the `circuitopt_core` PyO3 extension module.
//!
//! Two surfaces live here:
//!
//! * A **C ABI** (`co_bsim4_*`, `#[unsafe(no_mangle)] extern "C"`) that is
//!   signature- and semantics-identical to the historical `host.c` entry points.
//!   `circuitopt/compact_models/bsim4/native.py` loads this compiled module with
//!   `ctypes.CDLL(circuitopt_core.__file__)` and binds these symbols exactly as
//!   it binds the runtime-`cc` library, so the Numba transient bridge picks up
//!   `co_bsim4_eval_vp` as a plain machine-word function pointer.
//! * A **PyO3** surface: build metadata, BSIM4 and OTFT device access, and
//!   GIL-free whole-analysis MNA/LTI/transient entry points. Large inputs are
//!   borrowed from read-only C-contiguous NumPy arrays; waveform and matrix
//!   outputs are returned as NumPy arrays without Python-list materialization.
//!
//! The BSIM4 logic itself lives in `co-bsim4`; this crate is a thin boundary
//! that catches panics so nothing unwinds across the FFI edge.
//!
//! Layout: this file only registers the module. Bindings live by domain --
//! `c_abi` (the C ABI), `devices` (OTFT / BSIM4 device access), `transient`,
//! `lti`, `periodic`, `ltv_noise`, `recording` (shared recorder request/result),
//! `spice`, `pdk`, `campaign` / `silicon_campaign` / `sar_campaign`, and
//! `convert` (error mapping and record/array helpers shared by all of them).

// The C ABI shims below are `unsafe extern "C"` and forward raw pointers; an
// inner `unsafe {}` per dereference would only add noise. Their contract is the
// documented host.c ABI (valid handle, correctly sized output buffers), so the
// per-function `# Safety` sections would be pure boilerplate.
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

mod c_abi;
mod campaign;
mod convert;
mod devices;
mod lti;
mod ltv_noise;
mod pdk;
mod periodic;
mod recording;
mod sar_campaign;
mod silicon_campaign;
mod spice;
mod transient;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use campaign::{PyCompiledCampaign, PyPreparedCampaign};
use devices::{
    Bsim4Device, OtftModel, SerialDeviceEval, bsim4_eval_vp_address, otft_device_batch,
    otft_newton_batch, otft_terminal_derivatives_batch,
};
use lti::{LtiProblem, dense_neg_solve, mna_term_values};
use pdk::PyCompiledPdk;
use periodic::{PyDiscreteOrbitOperator, periodic_fold_psd, periodic_shooting_monodromy};
use spice::{
    ParameterCycleError, SpectreModelSyntaxError, SpectreSyntaxError, SpiceElaborationError,
    SpiceExpressionError, SpiceScope, SpiceSyntaxError, UnknownSymbolError, spectre_logical_lines,
    spectre_parse_model_library, spectre_parse_model_library_text, spectre_parse_netlist,
    spectre_parse_statement, spectre_split_assignments, spectre_tokenize, spectre_unescape,
    spice_elaborate, spice_elaborate_instance, spice_eval, spice_expression_symbols,
    spice_logical_lines, spice_parse_assignments, spice_parse_library, spice_parse_library_text,
    spice_parse_number, spice_select_sections,
};
use transient::{CircuitProblem, DeviceTransientProblem, integration_rows};

/// Touch both path-dependency crates so the workspace link is real, not
/// nominal. Returns a deterministic scalar the Python tests can pin.
fn workspace_probe() -> f64 {
    co_core::core_probe(co_bsim4::model_probe(1.0))
}

/// Build/runtime metadata for the compiled core.
#[pyfunction]
fn engine_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item(
        "profile",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    )?;
    info.set_item("rustc", env!("CO_RUSTC_VERSION"))?;
    info.set_item("core", co_core::version())?;
    info.set_item("bsim4", co_bsim4::version())?;
    // R2: the BSIM4 core is live — surface its four-terminal ABI version so the
    // Python side can gate on it exactly as it gates the runtime-cc library.
    info.set_item("bsim4_abi", co_bsim4::abi_version())?;
    info.set_item("bsim4_backend", "berkeley-bsim4v5-native")?;
    info.set_item("probe", workspace_probe())?;
    Ok(info)
}

#[pymodule]
fn circuitopt_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    m.add_function(wrap_pyfunction!(ltv_noise::ltv_functional_cov, m)?)?;
    m.add_function(wrap_pyfunction!(ltv_noise::ltv_probe_variance, m)?)?;
    m.add_function(wrap_pyfunction!(ltv_noise::ltv_monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(ltv_noise::ltv_linear_response, m)?)?;
    m.add_function(wrap_pyfunction!(integration_rows, m)?)?;
    m.add_function(wrap_pyfunction!(bsim4_eval_vp_address, m)?)?;
    m.add_class::<SerialDeviceEval>()?;
    m.add_function(wrap_pyfunction!(otft_device_batch, m)?)?;
    m.add_function(wrap_pyfunction!(otft_terminal_derivatives_batch, m)?)?;
    m.add_function(wrap_pyfunction!(otft_newton_batch, m)?)?;
    m.add_function(wrap_pyfunction!(mna_term_values, m)?)?;
    m.add_function(wrap_pyfunction!(dense_neg_solve, m)?)?;
    m.add_function(wrap_pyfunction!(periodic_fold_psd, m)?)?;
    m.add_function(wrap_pyfunction!(periodic_shooting_monodromy, m)?)?;
    m.add_class::<PyDiscreteOrbitOperator>()?;
    m.add_class::<OtftModel>()?;
    m.add_class::<Bsim4Device>()?;
    m.add_class::<CircuitProblem>()?;
    m.add_class::<DeviceTransientProblem>()?;
    m.add_class::<LtiProblem>()?;
    // SPICE expression engine parity surface.
    m.add(
        "SpiceExpressionError",
        m.py().get_type::<SpiceExpressionError>(),
    )?;
    m.add(
        "UnknownSymbolError",
        m.py().get_type::<UnknownSymbolError>(),
    )?;
    m.add(
        "ParameterCycleError",
        m.py().get_type::<ParameterCycleError>(),
    )?;
    m.add("SpiceSyntaxError", m.py().get_type::<SpiceSyntaxError>())?;
    m.add(
        "SpiceElaborationError",
        m.py().get_type::<SpiceElaborationError>(),
    )?;
    m.add_class::<SpiceScope>()?;
    m.add_function(wrap_pyfunction!(spice_eval, m)?)?;
    // SPICE deck parser + elaborator parity surface.
    m.add_function(wrap_pyfunction!(spice_parse_number, m)?)?;
    m.add_function(wrap_pyfunction!(spice_logical_lines, m)?)?;
    m.add_function(wrap_pyfunction!(spice_parse_assignments, m)?)?;
    m.add_function(wrap_pyfunction!(spice_parse_library, m)?)?;
    m.add_function(wrap_pyfunction!(spice_parse_library_text, m)?)?;
    m.add_function(wrap_pyfunction!(spice_select_sections, m)?)?;
    m.add_function(wrap_pyfunction!(spice_elaborate, m)?)?;
    m.add_function(wrap_pyfunction!(spice_elaborate_instance, m)?)?;
    m.add_function(wrap_pyfunction!(spice_expression_symbols, m)?)?;
    // Spectre model-library parser + flat netlist reader parity surface.
    m.add(
        "SpectreModelSyntaxError",
        m.py().get_type::<SpectreModelSyntaxError>(),
    )?;
    m.add(
        "SpectreSyntaxError",
        m.py().get_type::<SpectreSyntaxError>(),
    )?;
    m.add_function(wrap_pyfunction!(spectre_split_assignments, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_parse_model_library_text, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_parse_model_library, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_parse_netlist, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_parse_statement, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_logical_lines, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(spectre_unescape, m)?)?;
    // PDK compilers parity surface.
    m.add_class::<PyCompiledPdk>()?;
    m.add_function(wrap_pyfunction!(pdk::pdk_normalize_instance_overrides, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_constants, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_normalize_corner, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_normalize_polarity, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_normalize_model, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_tsmc65_normalize_voltage, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_gpdk045_normalize_passive, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_freepdk45_corner_card_dir, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_freepdk45_card_path, m)?)?;
    m.add_function(wrap_pyfunction!(pdk::pdk_sky130_card_filename, m)?)?;
    m.add_class::<PyCompiledCampaign>()?;
    m.add_class::<PyPreparedCampaign>()?;
    // SAR conversion batch (R8).
    m.add_class::<sar_campaign::PyCompiledSarConversion>()?;
    Ok(())
}
