//! co-pdk — FreePDK45 / SKY130 / TSMC28 / TSMC65 / GPDK045 PDK compilers.
//!
//! Each adapter normalizes corner/temperature/polarity/model, resolves a local
//! card or model delivery, applies the geometry-bin and `nf`/`mult`/`mismatch`
//! instance rules, and returns a numeric BSIM4 card. All deck parsing,
//! elaboration and expression evaluation reuse `co-spice`; no second parser or
//! evaluator is introduced. This crate is the PDK card implementation; Python
//! (`circuitopt.pdk`) only resolves paths and wraps the result.
//!
//! The compilers were ported from the former Python PDK adapters and keep their
//! behaviour: validation order, error-message text, CPython arithmetic and
//! parameter order. Comments that say "the reference" mean that behaviour; it
//! is guarded by the frozen digest baseline (`tools/pdk_card_digests.py`, see
//! `PARITY.md`).
//!
//! One entry point serves every PDK: [`CompiledPdk::device_card`] takes a
//! [`DeviceRequest`] (every argument the device wrappers pass) and returns a
//! [`DeviceCard`] whose model and instance parameters are exactly the dicts
//! `circuitopt.pdk.native_device` hands to `Bsim4ModelCard`/`Bsim4InstanceCard`.
//! TSMC28 also has
//! [`CompiledPdk::macro_parameters`] (the ngspice oracle's instance line), and
//! GPDK045 [`CompiledPdk::expand_passive`] (resistors / MIM capacitor). The
//! compiled silicon campaign builds its cards through the same `device_card`.
//!
//! A [`CompiledPdk`] is immutable configuration (PDK kind + local paths) with
//! an interior, thread-safe in-memory cache. Cache keys follow D12: a path plus
//! its mtime/size, and — for elaborated decks — the section set and
//! temperature. No card content is ever persisted; the cache is process-local.

mod device;
mod freepdk45;
mod gformat;
mod gpdk045;
mod json;
mod passives;
mod pyfmt;
mod sky130;
mod tsmc28;
mod tsmc65;

use std::collections::HashMap;

use co_spice::ParamMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use co_spice::ErrorKind as SpiceErrorKind;

pub use device::{DeviceCard, DeviceRequest, InstanceValue, normalize_instance_overrides};
pub use gpdk045::{
    normalize_model as gpdk045_normalize_model, supported_models as gpdk045_supported_models,
    virtuoso_diffusion as gpdk045_virtuoso_diffusion,
};
pub use passives::{ExpandedPassive, PassiveRequest, normalize_passive, passive_models};
pub use tsmc28::virtuoso_lde as tsmc28_virtuoso_lde;
pub use tsmc65::{
    normalize_model as tsmc65_normalize_model, normalize_voltage as tsmc65_normalize_voltage,
    supported_models as tsmc65_supported_models,
};

/// A PDK compilation failure. `kind` is `Some` when it originated in `co-spice`
/// (so the boundary can re-raise the matching Python class); `None` marks a
/// PDK-specific model error (a plain `ValueError` in the reference adapters).
#[derive(Debug, Clone)]
pub struct PdkError {
    pub kind: Option<SpiceErrorKind>,
    pub message: String,
}

impl PdkError {
    /// A PDK-specific model error (`Freepdk45ModelError` / `Sky130ModelError` /
    /// `Tsmc28ModelError` / `Tsmc65ModelError` / `Gpdk045ModelError` /
    /// `Gpdk045PassiveError` in the reference — all `ValueError` subclasses).
    pub fn model(message: impl Into<String>) -> Self {
        Self {
            kind: None,
            message: message.into(),
        }
    }
}

impl fmt::Display for PdkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PdkError {}

impl From<co_spice::SpiceError> for PdkError {
    fn from(error: co_spice::SpiceError) -> Self {
        Self {
            kind: Some(error.kind),
            message: error.message,
        }
    }
}

pub type PdkResult<T> = Result<T, PdkError>;

/// Optional geometry-bin descriptor (TSMC28/TSMC65).
#[derive(Debug, Clone)]
pub struct Bin {
    pub name: String,
    pub lmin: f64,
    pub lmax: f64,
    pub wmin: f64,
    pub wmax: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PdkKind {
    Freepdk45,
    Sky130,
    Tsmc28,
    Tsmc65,
    Gpdk045,
}

/// `(canonical path, mtime_ns, size)` — the D12 file identity.
pub(crate) type FileKey = (String, u128, u64);

#[derive(Default)]
pub(crate) struct Cache {
    pub(crate) fp45: Mutex<HashMap<FileKey, Arc<freepdk45::Card>>>,
    pub(crate) sky: Mutex<HashMap<FileKey, Arc<ParamMap>>>,
    pub(crate) tsmc: Mutex<tsmc28::TsmcState>,
    pub(crate) tsmc65: Mutex<HashMap<String, tsmc65::VoltageState>>,
    pub(crate) gpdk: Mutex<gpdk045::LibrarySlot>,
    pub(crate) passives: Mutex<passives::PassiveSlot>,
}

/// Local delivery locations for a [`CompiledPdk`] (resolved by the caller, e.g.
/// `circuitopt.toolchain`; the Rust side reads no environment).
#[derive(Debug, Clone, Default)]
pub struct PdkPaths {
    /// freepdk45: `PDK_ROOT`; sky130: one card directory (when `search_dirs`
    /// is empty); tsmc28: HSPICE model dir; tsmc65: model dir for every
    /// voltage without a `voltage_dirs` entry; gpdk045: Spectre model dir.
    pub root: Option<String>,
    /// sky130 card directories in lookup order (`sky130_card_dirs()`).
    pub search_dirs: Vec<String>,
    /// tsmc65 per-voltage model dirs (`("2.5V", tsmc65_model_dir("2.5V"))`).
    pub voltage_dirs: Vec<(String, String)>,
}

/// Immutable PDK configuration with a thread-safe in-memory card/program cache.
pub struct CompiledPdk {
    kind: PdkKind,
    paths: PdkPaths,
    cache: Cache,
}

impl CompiledPdk {
    /// Build a compiler for `pdk` with a single `root` (see [`PdkPaths::root`]).
    pub fn new(pdk: &str, root: Option<String>) -> PdkResult<Self> {
        Self::with_paths(
            pdk,
            PdkPaths {
                root,
                ..PdkPaths::default()
            },
        )
    }

    /// Build a compiler for `pdk` (`freepdk45`, `sky130`, `tsmc28`/`tsmc28hpcp`,
    /// `tsmc65`/`tsmc65n`, `gpdk045`) over explicit local paths.
    pub fn with_paths(pdk: &str, paths: PdkPaths) -> PdkResult<Self> {
        let kind = PdkKind::parse(pdk)?;
        Ok(Self {
            kind,
            paths,
            cache: Cache::default(),
        })
    }

    /// The canonical PDK kind name.
    pub fn pdk_name(&self) -> &'static str {
        match self.kind {
            PdkKind::Freepdk45 => "freepdk45",
            PdkKind::Sky130 => "sky130",
            PdkKind::Tsmc28 => "tsmc28",
            PdkKind::Tsmc65 => "tsmc65",
            PdkKind::Gpdk045 => "gpdk045",
        }
    }

    pub(crate) fn root(&self) -> Option<&str> {
        self.paths.root.as_deref()
    }

    /// SKY130 card directories in lookup order (`search_dirs`, else `[root]`).
    pub(crate) fn search_dirs(&self) -> Vec<String> {
        if !self.paths.search_dirs.is_empty() {
            return self.paths.search_dirs.clone();
        }
        self.paths.root.iter().cloned().collect()
    }

    /// TSMC65 model directory for a normalized voltage family.
    pub(crate) fn voltage_dir(&self, voltage: &str) -> Option<String> {
        self.paths
            .voltage_dirs
            .iter()
            .find(|(v, _)| tsmc65::normalize_voltage(v).ok() == Some(voltage))
            .map(|(_, dir)| dir.clone())
            .or_else(|| self.paths.root.clone())
    }

    pub(crate) fn cache(&self) -> &Cache {
        &self.cache
    }

    /// Compile one device card — the single entry point for every PDK. Fields of
    /// `request` a PDK does not accept must be left at their defaults.
    pub fn device_card(&self, request: &DeviceRequest) -> PdkResult<DeviceCard> {
        self.check_request_fields(request)?;
        match self.kind {
            PdkKind::Freepdk45 => freepdk45::device_card(self, request),
            PdkKind::Sky130 => sky130::device_card(self, request),
            PdkKind::Tsmc28 => tsmc28::device_card(self, request),
            PdkKind::Tsmc65 => tsmc65::device_card(self, request),
            PdkKind::Gpdk045 => gpdk045::device_card(self, request),
        }
    }

    /// Reject request fields the selected PDK's Python signature does not have
    /// (a `TypeError` there).
    fn check_request_fields(&self, r: &DeviceRequest) -> PdkResult<()> {
        let kind = self.kind;
        let mut unsupported: Vec<&str> = Vec::new();
        if r.mismatch_v != 0.0 && kind == PdkKind::Gpdk045 {
            unsupported.push("mismatch_v");
        }
        if r.misa != (0.0, 0.0) && kind != PdkKind::Gpdk045 {
            unsupported.push("mismatch pair");
        }
        if r.reference_width_um.is_some() && kind != PdkKind::Sky130 {
            unsupported.push("reference_width_um");
        }
        if !r.instance_parameters.is_empty()
            && !matches!(kind, PdkKind::Freepdk45 | PdkKind::Sky130)
        {
            unsupported.push("instance_parameters");
        }
        if !r.instance.is_empty() && !matches!(kind, PdkKind::Tsmc28 | PdkKind::Gpdk045) {
            unsupported.push("instance");
        }
        if r.layout.is_some() && !matches!(kind, PdkKind::Tsmc28 | PdkKind::Gpdk045) {
            unsupported.push("layout");
        }
        if r.voltage.is_some() && kind != PdkKind::Tsmc65 {
            unsupported.push("voltage");
        }
        if !r.process.is_empty() && kind != PdkKind::Gpdk045 {
            unsupported.push("process");
        }
        if unsupported.is_empty() {
            Ok(())
        } else {
            Err(PdkError::model(format!(
                "{} device cards do not accept: {}",
                self.pdk_name(),
                unsupported.join(", ")
            )))
        }
    }

    /// TSMC28 only: the numeric
    /// layout/override macro parameters, in application order.
    #[allow(clippy::too_many_arguments)]
    pub fn macro_parameters(
        &self,
        polarity: &str,
        width_um: f64,
        length_um: f64,
        nf: i64,
        corner: &str,
        temperature_c: f64,
        instance: &[(String, InstanceValue)],
        layout: &str,
    ) -> PdkResult<Vec<(String, f64)>> {
        if self.kind != PdkKind::Tsmc28 {
            return Err(PdkError::model(
                "macro_parameters is only supported for TSMC28",
            ));
        }
        tsmc28::macro_parameters(
            self,
            polarity,
            width_um,
            length_um,
            nf,
            corner,
            temperature_c,
            instance,
            layout,
        )
    }

    /// GPDK045 passive expansion (resistors / MIM capacitor); `root` is the
    /// Spectre model directory holding `gpdk045.scs` and the passive decks.
    pub fn expand_passive(&self, request: &PassiveRequest) -> PdkResult<ExpandedPassive> {
        if self.kind != PdkKind::Gpdk045 {
            return Err(PdkError::model(
                "passive expansion is only supported for GPDK045",
            ));
        }
        passives::expand_passive(self, request)
    }

    /// The GPDK045 deck's global process variables (`random1` ...) in the
    /// `stat` section's declaration order (GPDK045).
    pub fn process_variables(&self) -> PdkResult<Vec<String>> {
        if self.kind != PdkKind::Gpdk045 {
            return Err(PdkError::model(
                "process variables are only defined for GPDK045",
            ));
        }
        gpdk045::process_variables(self)
    }

    /// The GPDK045 passive decks' `(process, mismatch)` statistics variables,
    /// each sorted (Python exposes them as `frozenset`s).
    pub fn passive_variables(&self) -> PdkResult<(Vec<String>, Vec<String>)> {
        if self.kind != PdkKind::Gpdk045 {
            return Err(PdkError::model(
                "passive variables are only defined for GPDK045",
            ));
        }
        passives::variables(self)
    }
}

impl PdkKind {
    fn parse(pdk: &str) -> PdkResult<Self> {
        match pdk.to_lowercase().as_str() {
            "freepdk45" => Ok(Self::Freepdk45),
            "sky130" => Ok(Self::Sky130),
            "tsmc28" | "tsmc28hpcp" => Ok(Self::Tsmc28),
            "tsmc65" | "tsmc65n" => Ok(Self::Tsmc65),
            "gpdk045" => Ok(Self::Gpdk045),
            other => Err(PdkError::model(format!(
                "unknown PDK {other:?}; expected freepdk45, sky130, tsmc28, tsmc65, \
                 or gpdk045"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Stateless helpers re-exported by the Python `circuitopt.pdk.<pdk>` packages.
// ---------------------------------------------------------------------------

/// The process corners a PDK accepts (`FREEPDK45_CORNERS`, `SKY130_CORNERS`,
/// `TSMC28_CORE_CORNERS`, `TSMC65_CORNERS`, `GPDK045_CORNERS`), in the
/// reference's tuple order.
pub fn corners(pdk: &str) -> PdkResult<Vec<&'static str>> {
    Ok(match PdkKind::parse(pdk)? {
        PdkKind::Freepdk45 => vec!["nom", "tt", "ss", "ff", "sf", "fs"],
        PdkKind::Sky130 | PdkKind::Tsmc28 | PdkKind::Tsmc65 => {
            vec!["tt", "ss", "ff", "sf", "fs"]
        }
        PdkKind::Gpdk045 => gpdk045::CORNERS.to_vec(),
    })
}

/// `normalize_corner` of a PDK (`None` is only meaningful for FreePDK45 and
/// SKY130, whose reference maps it to the default corner; the others receive
/// `str(corner)` from the caller).
pub fn normalize_corner(pdk: &str, corner: Option<&str>) -> PdkResult<String> {
    match PdkKind::parse(pdk)? {
        PdkKind::Freepdk45 => freepdk45::normalize_corner(corner),
        PdkKind::Sky130 => sky130::normalize_corner(corner),
        PdkKind::Tsmc28 => tsmc28::normalize_corner(corner.unwrap_or("None")),
        PdkKind::Tsmc65 => tsmc65::normalize_corner(corner.unwrap_or("None")),
        PdkKind::Gpdk045 => gpdk045::normalize_corner(corner.unwrap_or("None")),
    }
}

/// `normalize_polarity` of a PDK (GPDK045 resolves polarity through
/// [`gpdk045_normalize_model`]).
pub fn normalize_polarity(pdk: &str, polarity: &str) -> PdkResult<String> {
    Ok(match PdkKind::parse(pdk)? {
        PdkKind::Freepdk45 => freepdk45::normalize_polarity(polarity)?,
        PdkKind::Sky130 => sky130::normalize_polarity(polarity)?,
        PdkKind::Tsmc28 => tsmc28::normalize_polarity(polarity)?,
        PdkKind::Tsmc65 => tsmc65::normalize_polarity(polarity)?,
        PdkKind::Gpdk045 => {
            return Err(PdkError::model(
                "GPDK045 resolves polarity through normalize_model",
            ));
        }
    }
    .to_string())
}

/// `TSMC65_VOLTAGES`.
pub fn tsmc65_voltages() -> Vec<&'static str> {
    tsmc65::VOLTAGES.to_vec()
}

/// `TSMC65_MOS_FLAVOURS`.
pub fn tsmc65_flavours() -> Vec<&'static str> {
    tsmc65::FLAVOURS.to_vec()
}

/// FreePDK45 `corner_card_dir(polarity, corner)`: the per-polarity `models_*`
/// suffix of a process corner.
pub fn freepdk45_corner_card_dir(polarity: &str, corner: Option<&str>) -> PdkResult<&'static str> {
    let polarity = freepdk45::normalize_polarity(polarity)?;
    let (nmos_dir, pmos_dir) = freepdk45::corner_dirs(&freepdk45::normalize_corner(corner)?);
    Ok(if polarity.starts_with("nmos") {
        nmos_dir
    } else {
        pmos_dir
    })
}

/// FreePDK45 `freepdk45_card_path(polarity, corner)` under `root` (`PDK_ROOT`).
pub fn freepdk45_card_path(root: &str, polarity: &str, corner: Option<&str>) -> PdkResult<String> {
    let polarity = freepdk45::normalize_polarity(polarity)?;
    let corner = freepdk45::normalize_corner(corner)?;
    Ok(freepdk45::card_path(root, polarity, &corner))
}

/// SKY130 `sky130_card_filename(polarity, width_um, length_um, corner)`.
pub fn sky130_card_filename(
    polarity: &str,
    width_um: f64,
    length_um: f64,
    corner: Option<&str>,
) -> PdkResult<String> {
    let polarity = sky130::normalize_polarity(polarity)?;
    let corner = sky130::normalize_corner(corner)?;
    Ok(sky130::card_filename(
        polarity, &corner, width_um, length_um,
    ))
}

/// The D12 file identity: `(path, mtime_ns, size)`. Errors if the file is
/// missing, with the caller-supplied "not found" message.
pub(crate) fn file_key(path: &str, missing: impl FnOnce() -> String) -> PdkResult<FileKey> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => meta,
        _ => return Err(PdkError::model(missing())),
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok((path.to_string(), mtime, meta.len()))
}

/// Read a SPICE deck as the reference does (`encoding="ascii"`): reject any
/// non-ASCII byte.
pub(crate) fn read_ascii_file(path: &str, missing: impl FnOnce() -> String) -> PdkResult<String> {
    let bytes = std::fs::read(path).map_err(|_| PdkError::model(missing()))?;
    if bytes.iter().any(|b| *b >= 0x80) {
        return Err(PdkError::model(format!(
            "{path}: non-ASCII byte in model card"
        )));
    }
    Ok(String::from_utf8(bytes).expect("ascii bytes are valid utf-8"))
}

/// `os.path.abspath(os.path.expanduser(path))`: expand a leading `~`, anchor a
/// relative path at the working directory, and `normpath` it.
pub(crate) fn abspath(path: &str) -> String {
    let expanded = expanduser(path);
    let anchored = if expanded.starts_with('/') {
        expanded
    } else {
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        format!("{cwd}/{expanded}")
    };
    // posixpath.normpath (abspath output never has a leading `//` from cwd).
    let initial_double = anchored.starts_with("//") && !anchored.starts_with("///");
    let mut parts: Vec<&str> = Vec::new();
    for part in anchored.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    let prefix = if initial_double { "//" } else { "/" };
    format!("{prefix}{}", parts.join("/"))
}

/// `os.path.expanduser` for a leading `~` / `~/`.
pub(crate) fn expanduser(path: &str) -> String {
    if path == "~"
        && let Ok(home) = std::env::var("HOME")
    {
        return home;
    }
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return format!("{home}/{rest}");
    }
    path.to_string()
}

/// The TSMC28 `to_bsim4_cards()` `mulu0 -> u0` mobility fold
/// (the TSMC adapters' rule): HSPICE's instance-only `mulu0`
/// extension is always removed from the instance parameters; when it is
/// non-unity the selected model's `u0` is multiplied by it (an error when the
/// card carries no `u0`). Exposed for the compiled-campaign device build.
pub fn apply_mulu0_fold(
    model_parameters: &mut ParamMap,
    instance_parameters: &mut ParamMap,
) -> PdkResult<()> {
    let mobility_multiplier = instance_parameters.remove("mulu0").unwrap_or(1.0);
    if mobility_multiplier != 1.0 {
        match model_parameters.get_mut("u0") {
            Some(u0) => *u0 *= mobility_multiplier,
            None => {
                return Err(PdkError::model(
                    "mulu0 is non-unity but the selected BSIM4 card has no u0",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod mulu0_tests {
    use super::*;

    #[test]
    fn non_unity_mulu0_multiplies_u0_exactly() {
        let mut model = ParamMap::from_iter([("u0".to_string(), 0.018202628)]);
        let mut instance =
            ParamMap::from_iter([("mulu0".to_string(), 1.07), ("w".to_string(), 3e-6)]);
        apply_mulu0_fold(&mut model, &mut instance).unwrap();
        assert_eq!(model["u0"], 0.018202628 * 1.07); // exact IEEE product
        assert!(!instance.contains_key("mulu0"));
        assert_eq!(instance["w"], 3e-6);
    }

    #[test]
    fn unity_mulu0_is_popped_but_u0_untouched() {
        let mut model = ParamMap::from_iter([("u0".to_string(), 0.03)]);
        let mut instance = ParamMap::from_iter([("mulu0".to_string(), 1.0)]);
        apply_mulu0_fold(&mut model, &mut instance).unwrap();
        assert_eq!(model["u0"], 0.03);
        assert!(!instance.contains_key("mulu0"));
    }

    #[test]
    fn absent_mulu0_is_a_no_op() {
        let mut model = ParamMap::from_iter([("u0".to_string(), 0.03)]);
        let mut instance = ParamMap::from_iter([("w".to_string(), 1e-6)]);
        apply_mulu0_fold(&mut model, &mut instance).unwrap();
        assert_eq!(model["u0"], 0.03);
    }

    #[test]
    fn non_unity_mulu0_without_u0_errors() {
        let mut model = ParamMap::new();
        let mut instance = ParamMap::from_iter([("mulu0".to_string(), 1.2)]);
        let error = apply_mulu0_fold(&mut model, &mut instance).unwrap_err();
        assert!(error.message.contains("mulu0"));
    }
}
