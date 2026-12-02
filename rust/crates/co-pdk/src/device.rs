//! The unified device-card request/response and the validation shared by every
//! PDK adapter.
//!
//! [`DeviceRequest`] carries every argument a device wrapper may pass; fields a
//! PDK does not take must stay at their defaults (rejected with
//! `<pdk> device cards do not accept: ...`). [`DeviceCard`] carries what the
//! Python device wrapper (`circuitopt.pdk.native_device`) reads to build its
//! `Bsim4ModelCard` / `Bsim4InstanceCard`.
//!
//! Also here: `normalize_instance_overrides` and the card-key validation
//! (finite geometry/temperature/mismatch, binding fields, extra parameters),
//! whose errors the adapters raise in a fixed order. Both were ported from the
//! former Python adapter helpers and keep their messages.

use std::collections::HashMap;

use co_spice::ParamMap;

use co_spice::{ParamValue, ScopeInner};

use crate::pyfmt::{py_float, py_repr};
use crate::{Bin, PdkError, PdkResult};

/// An explicit instance override value: a number or a SPICE number/expression
/// string (`Mapping[str, float | str]`).
#[derive(Debug, Clone, PartialEq)]
pub enum InstanceValue {
    Num(f64),
    Str(String),
    /// A value `float()` rejects (`None`, a list ...), carried as its Python
    /// `repr` so the normalizer raises the reference's "is not a number"
    /// error at the reference's point (after the name checks).
    Invalid(String),
    /// The whole `instance` argument was truthy but not a `Mapping`: the
    /// normalizer raises "instance overrides must be a mapping". The boundary
    /// passes it as the single entry `("", NotAMapping)`.
    NotAMapping,
}

/// One device-card request. Mirrors the keyword arguments of the Python
/// adapters; `None` selects the adapter's own default.
#[derive(Debug, Clone)]
pub struct DeviceRequest {
    /// The device polarity (`"nmos"`/`"pmos"`, aliases; FreePDK45 also
    /// `"nmos_vtl"`/`"pmos_vtl"` — the loaded library's flavour).
    pub polarity: String,
    /// Binding PDK name (`None` = the adapter default: `freepdk45`, `sky130`,
    /// `tsmc28hpcp`, `tsmc65n`, `gpdk045`).
    pub pdk: Option<String>,
    /// Binding model (`None`/empty = the polarity).
    pub model: Option<String>,
    /// Binding section (`None` = `"inherit"` for FreePDK45/SKY130, the corner
    /// for TSMC28/TSMC65/GPDK045).
    pub section: Option<String>,
    pub bin_selector: String,
    pub width_um: f64,
    pub length_um: f64,
    pub nf: i64,
    pub mult: i64,
    /// Process corner (`None` = the adapter default: `nom` for FreePDK45, `tt`
    /// otherwise).
    pub corner: Option<String>,
    pub temperature_c: f64,
    /// `mismatch_v` (a `delvto`/`_delvto` threshold shift) — all but GPDK045.
    pub mismatch_v: f64,
    /// GPDK045 `mismatch=(misa1, misa2)`.
    pub misa: (f64, f64),
    /// SKY130 `reference_width_um` (`extract_w`).
    pub reference_width_um: Option<f64>,
    /// FreePDK45/SKY130 `instance_parameters` passthrough, in mapping order.
    pub instance_parameters: Vec<(String, f64)>,
    /// TSMC28/GPDK045 explicit `instance` overrides, in mapping order.
    pub instance: Vec<(String, InstanceValue)>,
    /// TSMC28 (`virtuoso`/`macro`) / GPDK045 (`virtuoso`/`wrapper`) layout;
    /// `None` = `virtuoso`.
    pub layout: Option<String>,
    /// TSMC65 voltage family (`None` = `2.5V`).
    pub voltage: Option<String>,
    /// GPDK045 process variables (`random1` ...), in mapping order.
    pub process: Vec<(String, f64)>,
}

impl Default for DeviceRequest {
    fn default() -> Self {
        Self {
            polarity: String::new(),
            pdk: None,
            model: None,
            section: None,
            bin_selector: "auto".into(),
            width_um: 0.0,
            length_um: 0.0,
            nf: 1,
            mult: 1,
            corner: None,
            temperature_c: 27.0,
            mismatch_v: 0.0,
            misa: (0.0, 0.0),
            reference_width_um: None,
            instance_parameters: Vec::new(),
            instance: Vec::new(),
            layout: None,
            voltage: None,
            process: Vec::new(),
        }
    }
}

/// One compiled device card: the `Bsim4ModelCard`/`Bsim4InstanceCard` inputs
/// plus the card metadata the Python device wrappers read.
#[derive(Debug, Clone)]
pub struct DeviceCard {
    /// Canonical PDK kind (`freepdk45`, `sky130`, `tsmc28`, `tsmc65`, `gpdk045`).
    pub pdk: String,
    /// Normalized polarity (FreePDK45 keeps its `_vtl` flavour).
    pub polarity: String,
    /// `Bsim4ModelCard.polarity`: +1 NMOS, -1 PMOS.
    pub polarity_sign: i32,
    pub corner: String,
    pub temperature_c: f64,
    /// FreePDK45: `NMOS_VTG`...; SKY130: card stem; TSMC/GPDK045: bin name.
    pub model_name: String,
    /// The resolved bin (`bin_name` of the wrappers; FreePDK45/SKY130 = model name).
    pub bin_name: String,
    /// `nmos`/`pmos`.
    pub model_type: String,
    /// `Bsim4ModelCard.version` (4.0 FreePDK45, 4.5 otherwise).
    pub bsim4_version: f64,
    /// The card's own `version` parameter (FreePDK45 4.0, SKY130/TSMC 4.5;
    /// GPDK045 cards declare 4.3 but are evaluated as 4.5 — this is 4.5).
    pub source_version: f64,
    /// The dict passed to `Bsim4ModelCard(parameters=...)` (after the TSMC
    /// `mulu0 -> u0` fold; still holding `level`/`version`, which the card drops).
    pub model_parameters: ParamMap,
    /// The dict passed to `Bsim4InstanceCard(...)` (TSMC: `mulu0` removed).
    pub instance_parameters: ParamMap,
    /// FreePDK45/SKY130 card file; TSMC `.l` / GPDK045 `.scs` delivery file.
    pub card_path: String,
    /// TSMC macro (`nch_mac` ...) / GPDK045 wrapper subckt.
    pub macro_name: Option<String>,
    /// TSMC65 voltage family.
    pub voltage: Option<String>,
    /// TSMC28/GPDK045 layout.
    pub layout: Option<String>,
    /// TSMC28/GPDK045 normalized explicit overrides (sorted `(name, value)`).
    pub instance_overrides: Vec<(String, f64)>,
    /// TSMC28 `macro_overrides`: layout values then overrides, application order.
    pub macro_overrides: Vec<(String, ParamValue)>,
    /// TSMC28/TSMC65 selected-bin bounds.
    pub bin: Option<Bin>,
    /// The folded HSPICE `mulu0` (TSMC), when the instance carried one.
    pub mulu0: Option<f64>,
    /// The pre-fold model `u0` (TSMC), when `mulu0` was non-unity.
    pub card_u0: Option<f64>,
}

/// `RESERVED_INSTANCE_KEYS`: geometry the binding sets through W/L/NF/mult.
const RESERVED_INSTANCE_KEYS: [&str; 6] = ["w", "l", "nf", "m", "multi", "mult"];

/// `normalize_instance_overrides`: validate and freeze overrides as sorted
/// `(lower-case name, float)`. Strings are evaluated as SPICE expressions in an
/// empty scope (`"75.0n"`); names must be in `allowed` (case-insensitive).
pub fn normalize_instance_overrides(
    values: &[(String, InstanceValue)],
    allowed: &[String],
    where_: &str,
) -> PdkResult<Vec<(String, f64)>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    if values
        .iter()
        .any(|(_, value)| *value == InstanceValue::NotAMapping)
    {
        return Err(PdkError::model(format!(
            "{where_}: instance overrides must be a mapping of name -> value"
        )));
    }
    let allowed: Vec<String> = allowed.iter().map(|s| s.to_lowercase()).collect();
    let mut items: Vec<(String, f64)> = Vec::new();
    for (raw_name, raw_value) in values {
        let name = raw_name.trim().to_lowercase();
        if RESERVED_INSTANCE_KEYS.contains(&name.as_str()) {
            return Err(PdkError::model(format!(
                "{where_}: instance parameter {} is set through the binding's \
                 W/L/NF/mult, not overrides",
                py_repr(&name)
            )));
        }
        if !allowed.contains(&name) {
            return Err(PdkError::model(format!(
                "{where_}: {} is not a parameter of this device",
                py_repr(&name)
            )));
        }
        if items.iter().any(|(n, _)| *n == name) {
            return Err(PdkError::model(format!(
                "{where_}: instance parameter {} given twice",
                py_repr(&name)
            )));
        }
        let number = match raw_value {
            InstanceValue::Num(x) => *x,
            InstanceValue::Str(text) => ScopeInner::new_root(HashMap::new())
                .evaluate(text)
                .map_err(|_| {
                    PdkError::model(format!(
                        "{where_}: instance parameter {}={} is not a number",
                        py_repr(&name),
                        py_repr(text)
                    ))
                })?,
            InstanceValue::Invalid(repr) => {
                return Err(PdkError::model(format!(
                    "{where_}: instance parameter {}={repr} is not a number",
                    py_repr(&name)
                )));
            }
            InstanceValue::NotAMapping => unreachable!("rejected above"),
        };
        if !number.is_finite() {
            return Err(PdkError::model(format!(
                "{where_}: instance parameter {} must be finite",
                py_repr(&name)
            )));
        }
        items.push((name, number));
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(items)
}

/// One `extra` entry of the card-cache key: a float (finiteness-checked) or a
/// value the key keeps verbatim (string / int).
pub(crate) enum Extra {
    Float(f64),
    Other,
}

/// Card-key validation (formerly the Python card cache's key builder),
/// in the reference's check order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_cache_key(
    pdk: &str,
    model: &str,
    section: &str,
    bin: &str,
    corner: &str,
    width_um: f64,
    length_um: f64,
    nf: i64,
    mult: i64,
    temperature_c: f64,
    mismatch_v: f64,
    extra: &[(String, Extra)],
) -> PdkResult<()> {
    let strings = [
        ("pdk", pdk),
        ("model", model),
        ("section", section),
        ("bin", bin),
        ("corner", corner),
    ];
    let empty: Vec<&str> = strings
        .iter()
        .filter(|(_, v)| v.trim().is_empty())
        .map(|(n, _)| *n)
        .collect();
    if !empty.is_empty() {
        return Err(PdkError::model(format!(
            "BSIM4 card-cache binding fields must be non-empty: {}",
            empty.join(", ")
        )));
    }
    for (label, value) in [
        ("width_um", width_um),
        ("length_um", length_um),
        ("temperature_c", temperature_c),
        ("mismatch_v", mismatch_v),
    ] {
        if !value.is_finite() {
            return Err(PdkError::model(format!("{label} must be finite")));
        }
    }
    if width_um <= 0.0 || length_um <= 0.0 {
        return Err(PdkError::model(
            "BSIM4 card-cache width and length must be positive",
        ));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "BSIM4 card-cache nf and mult must be positive integers",
        ));
    }
    if temperature_c <= -273.15 {
        return Err(PdkError::model(
            "BSIM4 card-cache temperature must exceed absolute zero",
        ));
    }
    let mut names: Vec<String> = Vec::with_capacity(extra.len());
    for (raw_name, value) in extra {
        let name = raw_name.trim().to_lowercase();
        if name.is_empty() {
            return Err(PdkError::model(
                "BSIM4 card-cache extra parameter name is empty",
            ));
        }
        if let Extra::Float(x) = value
            && !x.is_finite()
        {
            return Err(PdkError::model(format!(
                "card-cache parameter {} must be finite",
                py_repr(&name)
            )));
        }
        names.push(name);
    }
    names.sort();
    if names.windows(2).any(|w| w[0] == w[1]) {
        return Err(PdkError::model(
            "duplicate normalized BSIM4 card-cache parameter",
        ));
    }
    Ok(())
}

/// The requested-bin check the TSMC/GPDK045 adapters run after the build:
/// `key.bin != "auto" and card.bin_name.lower() != key.bin`.
pub(crate) fn check_requested_bin(bin_selector: &str, bin_name: &str) -> PdkResult<()> {
    let key_bin = bin_selector.trim().to_lowercase();
    if key_bin != "auto" && bin_name.to_lowercase() != key_bin {
        return Err(PdkError::model(format!(
            "requested bin {}, resolved {}",
            py_repr(bin_selector),
            py_repr(bin_name)
        )));
    }
    Ok(())
}

/// `str(section if section is not None else default).strip().lower()`.
pub(crate) fn section_or(section: Option<&str>, default: &str) -> String {
    section.unwrap_or(default).trim().to_lowercase()
}

/// `model or polarity`: `None` and the empty string fall back.
pub(crate) fn model_or<'a>(model: Option<&'a str>, polarity: &'a str) -> &'a str {
    match model {
        Some(m) if !m.is_empty() => m,
        _ => polarity,
    }
}

/// Insert into an insertion-ordered `(name, value)` list (dict assignment:
/// replace in place, else append).
pub(crate) fn ordered_set(items: &mut Vec<(String, f64)>, name: String, value: f64) {
    if let Some(slot) = items.iter_mut().find(|(n, _)| *n == name) {
        slot.1 = value;
    } else {
        items.push((name, value));
    }
}

/// The TSMC `to_bsim4_cards()` `mulu0 -> u0` fold, recording the multiplier
/// and the pre-fold `u0` on the card.
pub(crate) fn fold_mulu0(card: &mut DeviceCard) -> PdkResult<()> {
    card.mulu0 = card.instance_parameters.get("mulu0").copied();
    let multiplier = card.mulu0.unwrap_or(1.0);
    if multiplier != 1.0 {
        card.card_u0 = card.model_parameters.get("u0").copied();
    }
    crate::apply_mulu0_fold(&mut card.model_parameters, &mut card.instance_parameters)
}

/// `float` repr helper re-exported for adapters' version messages.
pub(crate) fn version_repr(version: Option<f64>) -> String {
    version.map_or_else(|| "None".to_string(), py_float)
}
