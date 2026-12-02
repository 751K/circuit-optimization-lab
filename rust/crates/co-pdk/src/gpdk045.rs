//! Cadence GPDK045 Spectre MOS cards (ported from the former Python adapter;
//! behaviour guarded by the digest baseline).
//!
//! The Spectre deck (`gpdk045_mos.scs`) is parsed once with
//! `co_spice::parse_spectre_model_library`. A global scope is built per
//! (corner, flavour suffix, temperature, process draws) from the `stat`
//! section and the corner section (following same-file includes); each device
//! is a child scope holding the wrapper subckt's parameters plus the instance
//! geometry, `m`/`multi`, `misa1`/`misa2` mismatch and explicit overrides.
//!
//! The former Python adapter cached geometry-invariant bin values; a reused
//! value is by construction the value `scope.evaluate` returns, so this code
//! evaluates every bin expression instead (identical results, simpler cache).

use std::collections::HashMap;

use co_spice::ParamMap;
use std::sync::{Arc, Mutex};

use co_spice::{
    ScopeInner, SpectreModelLibrary, SpectreOrderEntry, SpectreSubckt, parse_spectre_model_library,
};

use crate::device::{
    DeviceCard, DeviceRequest, Extra, check_cache_key, check_requested_bin, model_or,
    normalize_instance_overrides, section_or,
};
use crate::gformat::format_g;
use crate::pyfmt::{py_opt_str, py_repr, py_str_list, py_str_tuple};
use crate::{CompiledPdk, FileKey, PdkError, PdkResult, abspath, file_key};

/// `_MODEL_FILE`.
pub(crate) const MODEL_FILE: &str = "gpdk045_mos.scs";
/// `GPDK045_CORNERS`.
pub(crate) const CORNERS: [&str; 6] = ["tt", "ff", "ss", "fs", "sf", "mc"];
/// `GPDK045_LAYOUTS`.
const LAYOUTS: [&str; 2] = ["virtuoso", "wrapper"];
/// `_BIN_PARAMETERS`.
const BIN_PARAMETERS: [&str; 4] = ["lmin", "lmax", "wmin", "wmax"];
/// `_SPECTRE_ONLY`.
const SPECTRE_ONLY: [&str; 5] = ["type", "minr", "mbewl", "mvtwl", "mismatchmod"];

/// `_FLAVOURS`: flavour -> (section suffix, nmos wrapper, pmos wrapper).
const FLAVOURS: [(&str, &str, &str, Option<&str>); 6] = [
    ("svt", "", "g45n1svt", Some("g45p1svt")),
    ("hvt", "_hvt", "g45n1hvt", Some("g45p1hvt")),
    ("lvt", "_lvt", "g45n1lvt", Some("g45p1lvt")),
    ("na", "_na", "g45n1nvt", None),
    ("18", "_18", "g45n2svt", Some("g45p2svt")),
    ("na18", "_na18", "g45n2nvt", None),
];
/// `_CELL_FLAVOUR`: Virtuoso cell names -> flavour.
const CELL_FLAVOUR: [(&str, &str); 6] = [
    ("1v", "svt"),
    ("1v_hvt", "hvt"),
    ("1v_lvt", "lvt"),
    ("1v_nat", "na"),
    ("2v", "18"),
    ("2v_nat", "na18"),
];
/// `_SHORT_FLAVOUR`: short polarity-style names -> flavour.
const SHORT_FLAVOUR: [(&str, &str); 9] = [
    ("", "svt"),
    ("_svt", "svt"),
    ("_hvt", "hvt"),
    ("_lvt", "lvt"),
    ("_na", "na"),
    ("_nat", "na"),
    ("_18", "18"),
    ("18", "18"),
    ("_na18", "na18"),
];

/// `Gpdk045Device(subckt, polarity, suffix)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gpdk045Device {
    pub subckt: String,
    pub polarity: &'static str,
    pub suffix: &'static str,
}

/// `_device_table()`.
fn device_table() -> Vec<(String, Gpdk045Device)> {
    let mut table: Vec<(String, Gpdk045Device)> = Vec::new();
    let mut put = |name: String, device: &Gpdk045Device| {
        if let Some(slot) = table.iter_mut().find(|(n, _)| *n == name) {
            slot.1 = device.clone();
        } else {
            table.push((name, device.clone()));
        }
    };
    for (flavour, suffix, nsub, psub) in FLAVOURS {
        for (polarity, subckt) in [("nmos", Some(nsub)), ("pmos", psub)] {
            let Some(subckt) = subckt else { continue };
            let device = Gpdk045Device {
                subckt: subckt.to_string(),
                polarity,
                suffix,
            };
            put(subckt.to_string(), &device);
            for (short, short_flavour) in SHORT_FLAVOUR {
                if short_flavour == flavour {
                    put(format!("{polarity}{short}"), &device);
                }
            }
            for (cell, cell_flavour) in CELL_FLAVOUR {
                if cell_flavour == flavour {
                    put(format!("{polarity}{cell}"), &device);
                }
            }
        }
    }
    table
}

/// `supported_models()`.
pub fn supported_models() -> Vec<String> {
    let mut names: Vec<String> = device_table().into_iter().map(|(n, _)| n).collect();
    names.sort();
    names
}

/// `normalize_model`.
pub fn normalize_model(model: &str) -> PdkResult<Gpdk045Device> {
    let key = model.trim().to_lowercase();
    let key = match key.as_str() {
        "n" | "nfet" => "nmos".to_string(),
        "p" | "pfet" => "pmos".to_string(),
        _ => key,
    };
    device_table()
        .into_iter()
        .find(|(name, _)| *name == key)
        .map(|(_, device)| device)
        .ok_or_else(|| {
            PdkError::model(format!(
                "unknown GPDK045 model {}; expected one of {}",
                py_repr(model),
                py_str_tuple(&supported_models())
            ))
        })
}

/// `normalize_corner` (shared with the passives).
pub(crate) fn normalize_corner(corner: &str) -> PdkResult<String> {
    let mut key = corner.trim().to_lowercase();
    if key == "nom" {
        key = "tt".to_string();
    }
    if CORNERS.contains(&key.as_str()) {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown GPDK045 corner {}; expected one of {}",
            py_repr(corner),
            py_str_tuple(&CORNERS)
        )))
    }
}

/// `normalize_layout`.
fn normalize_layout(layout: &str) -> PdkResult<String> {
    let key = layout.trim().to_lowercase();
    if LAYOUTS.contains(&key.as_str()) {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown GPDK045 layout {}; expected one of {}",
            py_repr(layout),
            py_str_tuple(&LAYOUTS)
        )))
    }
}

/// `virtuoso_diffusion`: the instance parameters the Virtuoso MOS CDF netlists,
/// in the reference's key order (same float operation order).
pub fn virtuoso_diffusion(subckt: &str, width_m: f64, nf: i64) -> Vec<(String, f64)> {
    let (sa, sd) = match subckt.chars().nth(4) {
        Some('2') => (150e-9, 180e-9),
        _ => (140e-9, 160e-9),
    };
    let fw = width_m / (nf as f64);
    let (src, drn): ((i64, i64), (i64, i64)) = if nf % 2 != 0 {
        let inner = (nf - 1).div_euclid(2);
        ((1, inner), (1, inner))
    } else {
        ((2, nf.div_euclid(2) - 1), (0, nf.div_euclid(2)))
    };
    let area = |(outer, inner): (i64, i64)| fw * ((outer as f64) * sa + (inner as f64) * sd);
    let perim = |(outer, inner): (i64, i64)| {
        ((2 * outer) as f64) * (fw + sa) + ((2 * inner) as f64) * (fw + sd)
    };
    vec![
        ("sa".into(), sa),
        ("sb".into(), sa),
        ("sd".into(), sd),
        ("as".into(), area(src)),
        ("ad".into(), area(drn)),
        ("ps".into(), perim(src)),
        ("pd".into(), perim(drn)),
        ("nrs".into(), sa / fw),
        ("nrd".into(), sa / fw),
    ]
}

/// `(corner, suffix, temperature bits, process items)`.
type ScopeKey = (String, String, u64, Vec<(String, u64)>);

/// The parsed deck with its global-scope cache.
pub struct Library {
    path: String,
    library: SpectreModelLibrary,
    process_variables: Vec<String>,
    scopes: Mutex<HashMap<ScopeKey, Arc<ScopeInner>>>,
}

/// Cached library slot keyed on the deck's file identity.
pub type LibrarySlot = Option<(FileKey, Arc<Library>)>;

fn missing_message(path: &str) -> String {
    format!(
        "GPDK045 Spectre model not found: {path}; set \
         GPDK045_MODEL_DIR/GPDK045_PDK_ROOT or link the delivery under PDK/gpdk045"
    )
}

/// Load (or reuse) the parsed deck for the current file identity.
fn load(pdk: &CompiledPdk) -> PdkResult<Arc<Library>> {
    let root = pdk
        .root()
        .ok_or_else(|| PdkError::model("GPDK045 requires a model directory root"))?;
    let path = abspath(&format!("{root}/{MODEL_FILE}"));
    let key = file_key(&path, || missing_message(&path))?;
    let mut slot = pdk.cache().gpdk.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((existing, library)) = slot.as_ref()
        && *existing == key
    {
        return Ok(library.clone());
    }
    let library = parse_spectre_model_library(&path)?;
    let process_variables = library
        .sections
        .get("stat")
        .map(|stat| {
            stat.statistics
                .iter()
                .flat_map(|block| block.process.keys().map(|n| n.to_lowercase()))
                .collect()
        })
        .unwrap_or_default();
    let loaded = Arc::new(Library {
        path,
        library,
        process_variables,
        scopes: Mutex::new(HashMap::new()),
    });
    *slot = Some((key, loaded.clone()));
    Ok(loaded)
}

/// The deck's global process draws.
pub(crate) fn process_variables(pdk: &CompiledPdk) -> PdkResult<Vec<String>> {
    Ok(load(pdk)?.process_variables.clone())
}

/// `os.path.basename`.
pub(crate) fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// `Python str(KeyError(message))`: the quoted message.
pub(crate) fn key_error(message: String) -> PdkError {
    PdkError::model(py_repr(&message))
}

impl Library {
    /// `_load_section`: `parameters` define into the scope, same-file
    /// includes recurse; each section once.
    fn load_section(
        &self,
        scope: &Arc<ScopeInner>,
        name: &str,
        seen: &mut Vec<String>,
    ) -> PdkResult<()> {
        let name = name.to_lowercase();
        if seen.contains(&name) {
            return Ok(());
        }
        seen.push(name.clone());
        let section = self.library.section(&name).map_err(key_error)?;
        for entry in &section.order {
            match entry {
                SpectreOrderEntry::Parameters(assignments) => {
                    for (key, expression) in assignments.iter() {
                        scope.define(key, expression);
                    }
                }
                SpectreOrderEntry::Include(filename, included) => {
                    let Some(included) = included else { continue };
                    if basename(filename) != MODEL_FILE {
                        continue;
                    }
                    self.load_section(scope, included, seen)?;
                }
            }
        }
        Ok(())
    }

    /// `_global_scope`.
    fn global_scope(
        &self,
        corner: &str,
        suffix: &str,
        temperature_c: f64,
        process: &[(String, f64)],
    ) -> PdkResult<Arc<ScopeInner>> {
        let key: ScopeKey = (
            corner.to_string(),
            suffix.to_string(),
            temperature_c.to_bits(),
            process
                .iter()
                .map(|(n, v)| (n.clone(), v.to_bits()))
                .collect(),
        );
        let mut scopes = self.scopes.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(scope) = scopes.get(&key) {
            return Ok(scope.clone());
        }
        let scope = ScopeInner::new_root(HashMap::from([("temp".to_string(), temperature_c)]));
        let mut seen: Vec<String> = Vec::new();
        if self.library.sections.contains("stat") {
            self.load_section(&scope, "stat", &mut seen)?;
        }
        self.load_section(&scope, &format!("{corner}{suffix}"), &mut seen)?;
        let unknown: Vec<&String> = process
            .iter()
            .map(|(n, _)| n)
            .filter(|n| !self.process_variables.contains(n))
            .collect();
        if !unknown.is_empty() {
            return Err(PdkError::model(format!(
                "unknown GPDK045 process variables {}; expected names from {}",
                py_str_list(&unknown),
                py_str_tuple(&self.process_variables)
            )));
        }
        for (name, value) in process {
            scope.set_value(name, *value);
        }
        if scopes.len() > 256 {
            scopes.clear();
        }
        scopes.insert(key, scope.clone());
        Ok(scope)
    }

    /// `_subckt`: the first section declaring the wrapper.
    fn subckt(&self, device: &Gpdk045Device) -> PdkResult<&SpectreSubckt> {
        self.library
            .sections
            .values()
            .find_map(|section| section.subckts.get(&device.subckt))
            .ok_or_else(|| {
                PdkError::model(format!(
                    "GPDK045 deck has no subckt {}",
                    py_repr(&device.subckt)
                ))
            })
    }
}

/// Evaluate an expression; a co-spice failure becomes `"{subckt}: {exc}"`.
fn eval(scope: &Arc<ScopeInner>, expression: &str, subckt: &str) -> PdkResult<f64> {
    scope
        .evaluate(expression)
        .map_err(|e| PdkError::model(format!("{subckt}: {}", e.message)))
}

/// GPDK045 `device_card`: the unified request path.
pub fn device_card(pdk: &CompiledPdk, req: &DeviceRequest) -> PdkResult<DeviceCard> {
    let lib = load(pdk)?;
    let binding_pdk = req
        .pdk
        .as_deref()
        .unwrap_or("gpdk045")
        .trim()
        .to_lowercase();
    if binding_pdk != "gpdk045" {
        return Err(PdkError::model(format!(
            "GPDK045 card cannot serve PDK {}",
            py_repr(&binding_pdk)
        )));
    }
    let device = normalize_model(model_or(req.model.as_deref(), &req.polarity))?;
    if device.polarity != req.polarity.to_lowercase() {
        return Err(PdkError::model(format!(
            "binding model {} is {}, which conflicts with polarity {}",
            py_opt_str(req.model.as_deref()),
            device.polarity,
            py_repr(&req.polarity)
        )));
    }
    let corner = normalize_corner(req.corner.as_deref().unwrap_or("tt"))?;
    let layout = normalize_layout(req.layout.as_deref().unwrap_or("virtuoso"))?;
    let subckt = lib.subckt(&device)?;
    let allowed: Vec<String> = subckt.parameters.keys().cloned().collect();
    let overrides = normalize_instance_overrides(&req.instance, &allowed, &device.subckt)?;
    let section = section_or(req.section.as_deref(), &corner);
    if section != "inherit" && normalize_corner(&section)? != corner {
        return Err(PdkError::model(format!(
            "binding section {} conflicts with corner {}",
            py_repr(&section),
            py_repr(&corner)
        )));
    }
    let bin_selector = match req.bin_selector.trim() {
        "" => "auto",
        other => other,
    };
    let (width_um, length_um, nf, mult) = (req.width_um, req.length_um, req.nf, req.mult);
    if !(width_um.is_finite() && length_um.is_finite()) || width_um <= 0.0 || length_um <= 0.0 {
        return Err(PdkError::model("GPDK045 width and length must be positive"));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "GPDK045 nf and mult must be positive integers",
        ));
    }
    let misa = req.misa;
    if !(misa.0.is_finite() && misa.1.is_finite()) {
        return Err(PdkError::model("GPDK045 mismatch values must be finite"));
    }
    // `_frozen_items(process)`.
    let mut process: Vec<(String, f64)> = Vec::new();
    for (name, value) in &req.process {
        if !value.is_finite() {
            return Err(PdkError::model(format!(
                "statistical value {} must be finite",
                py_repr(name)
            )));
        }
        process.push((name.to_lowercase(), *value));
    }
    process.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    if !process.is_empty() && corner != "mc" {
        return Err(PdkError::model(
            "GPDK045 process variables only apply to the 'mc' corner",
        ));
    }
    let mut extra: Vec<(String, Extra)> = vec![
        ("misa1".into(), Extra::Float(misa.0)),
        ("misa2".into(), Extra::Float(misa.1)),
        ("layout".into(), Extra::Other),
    ];
    // `**dict(process_items)`: later duplicates replace earlier ones.
    let mut process_dict: Vec<(String, f64)> = Vec::new();
    for (name, value) in &process {
        crate::device::ordered_set(&mut process_dict, name.clone(), *value);
    }
    for (name, value) in &process_dict {
        if let Some(slot) = extra.iter_mut().find(|(n, _)| n == name) {
            slot.1 = Extra::Float(*value);
        } else {
            extra.push((name.clone(), Extra::Float(*value)));
        }
    }
    for (name, value) in &overrides {
        extra.push((format!("inst.{name}"), Extra::Float(*value)));
    }
    check_cache_key(
        &binding_pdk,
        &device.subckt,
        &section,
        bin_selector,
        &corner,
        width_um,
        length_um,
        nf,
        mult,
        req.temperature_c,
        0.0,
        &extra,
    )?;

    let card = build(
        &lib,
        &device,
        subckt,
        width_um,
        length_um,
        nf,
        mult,
        &corner,
        req.temperature_c,
        misa,
        &process,
        &layout,
        &overrides,
    )?;
    check_requested_bin(bin_selector, &card.bin_name)?;
    Ok(card)
}

/// Bin selection: lazy bounds (`lmin`, `lmax`, `wmin`, `wmax`),
/// half-open matches preferred over inclusive ones.
fn select_bin<'a>(
    subckt: &'a SpectreSubckt,
    scope: &Arc<ScopeInner>,
    width_m: f64,
    length_m: f64,
) -> PdkResult<(&'a co_spice::SpectreModel, &'a co_spice::ModelBin)> {
    if subckt.models.len() != 1 {
        return Err(PdkError::model(format!(
            "{} must define exactly one binned model",
            subckt.name
        )));
    }
    let model = &subckt.models[0];
    let mut half_open = Vec::new();
    let mut inclusive = Vec::new();
    for model_bin in &model.bins {
        let params = &model_bin.parameters;
        if BIN_PARAMETERS.iter().any(|name| !params.contains(name)) {
            continue;
        }
        let bound = |name: &str| {
            eval(
                scope,
                params.get(name).expect("bound present"),
                &subckt.name,
            )
        };
        let lmin = bound("lmin")?;
        if length_m < lmin {
            continue;
        }
        let lmax = bound("lmax")?;
        if length_m > lmax {
            continue;
        }
        let wmin = bound("wmin")?;
        if width_m < wmin {
            continue;
        }
        let wmax = bound("wmax")?;
        if width_m > wmax {
            continue;
        }
        inclusive.push(model_bin);
        if length_m < lmax && width_m < wmax {
            half_open.push(model_bin);
        }
    }
    let chosen = if half_open.is_empty() {
        inclusive
    } else {
        half_open
    };
    if chosen.len() != 1 {
        return Err(PdkError::model(format!(
            "{}: W={} m L={} m selects {} bins; expected exactly one (outside the \
             model's geometry range?)",
            subckt.name,
            format_g(width_m),
            format_g(length_m),
            chosen.len()
        )));
    }
    Ok((model, chosen[0]))
}

/// Build the device card from the selected bin.
#[allow(clippy::too_many_arguments)]
fn build(
    lib: &Library,
    device: &Gpdk045Device,
    subckt: &SpectreSubckt,
    width_um: f64,
    length_um: f64,
    nf: i64,
    mult: i64,
    corner: &str,
    temperature_c: f64,
    misa: (f64, f64),
    process: &[(String, f64)],
    layout: &str,
    overrides: &[(String, f64)],
) -> PdkResult<DeviceCard> {
    let parent = lib.global_scope(corner, device.suffix, temperature_c, process)?;
    let scope = ScopeInner::new_child(parent, HashMap::new());
    for (name, expression) in subckt.parameters.iter() {
        scope.define(name, expression);
    }
    scope.set_value("w", width_um * 1e-6);
    scope.set_value("l", length_um * 1e-6);
    scope.set_value("nf", nf as f64);
    // Spectre's subckt multiplicity: replicates the device and enters the
    // Pelgrom area factor `geo_fac = 1/sqrt(m*nf*L*W)`.
    scope.set_value("m", mult as f64);
    scope.set_value("multi", mult as f64);
    scope.set_value("misa1", misa.0);
    scope.set_value("misa2", misa.1);
    for (name, value) in overrides {
        scope.set_value(name, *value);
    }

    let mos: Vec<&co_spice::SpectreInstance> = subckt
        .instances
        .iter()
        .filter(|inst| {
            subckt
                .models
                .iter()
                .any(|model| inst.master.to_lowercase() == model.name.to_lowercase())
        })
        .collect();
    if mos.len() != 1 {
        return Err(PdkError::model(format!(
            "{} must instantiate exactly one MOS model",
            subckt.name
        )));
    }
    let mut instance: Vec<(String, f64)> = Vec::new();
    for (name, expression) in mos[0].parameters.iter() {
        let value = eval(&scope, expression, &subckt.name)?;
        crate::device::ordered_set(&mut instance, name.to_lowercase(), value);
    }
    let lookup = |items: &[(String, f64)], name: &str| {
        items
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
            .ok_or_else(|| key_error(name.to_string()))
    };
    if layout == "virtuoso" {
        let width = lookup(&instance, "w")?;
        let fingers = lookup(&instance, "nf")?.trunc() as i64;
        for (key, value) in virtuoso_diffusion(&subckt.name, width, fingers) {
            if !overrides.iter().any(|(n, _)| *n == key) {
                crate::device::ordered_set(&mut instance, key, value);
            }
        }
    }
    let width_per_finger = lookup(&instance, "w")? / lookup(&instance, "nf")?;
    let (model, chosen) = select_bin(subckt, &scope, width_per_finger, lookup(&instance, "l")?)?;

    // `_bin_parameters`.
    let mut parameters = ParamMap::new();
    for (name, expression) in chosen.parameters.iter() {
        let key = name.to_lowercase();
        if SPECTRE_ONLY.contains(&key.as_str()) && key != "mismatchmod" {
            continue;
        }
        let value = eval(&scope, expression, &subckt.name)?;
        if key == "mismatchmod" {
            if value != 0.0 {
                return Err(PdkError::model(format!(
                    "{} enables Spectre's built-in mismatchmod, which the Berkeley \
                     BSIM4 backend does not implement",
                    subckt.name
                )));
            }
            continue;
        }
        parameters.insert(key, value);
    }
    // WPE is a BSIM4.5 feature; Spectre does not apply it to these version-4.3
    // cards, while the 4.5 backend would.
    if let Some(wpemod) = parameters.get_mut("wpemod") {
        *wpemod = 0.0;
    }
    let model_type = chosen
        .parameters
        .get("type")
        .map(|t| t.trim().to_lowercase())
        .unwrap_or_default();
    let expected = if device.polarity == "nmos" { "n" } else { "p" };
    if model_type != expected {
        return Err(PdkError::model(format!(
            "{} bin {} is type {}, expected {}",
            subckt.name,
            chosen.index,
            py_repr(&model_type),
            py_repr(expected)
        )));
    }
    let bin_name = format!("{}.{}", model.name, chosen.index);
    Ok(DeviceCard {
        pdk: "gpdk045".into(),
        polarity: device.polarity.into(),
        polarity_sign: if device.polarity == "nmos" { 1 } else { -1 },
        corner: corner.into(),
        temperature_c,
        model_name: bin_name.clone(),
        bin_name,
        model_type: device.polarity.into(),
        bsim4_version: 4.5,
        source_version: 4.5,
        model_parameters: parameters,
        instance_parameters: instance.into_iter().collect(),
        card_path: lib.path.clone(),
        macro_name: Some(subckt.name.clone()),
        voltage: None,
        layout: Some(layout.into()),
        instance_overrides: overrides.to_vec(),
        macro_overrides: Vec::new(),
        bin: None,
        mulu0: None,
        card_u0: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_table_aliases() {
        assert_eq!(normalize_model("nmos").unwrap().subckt, "g45n1svt");
        assert_eq!(normalize_model("pmos1v_hvt").unwrap().subckt, "g45p1hvt");
        assert_eq!(normalize_model("nmos2v_nat").unwrap().subckt, "g45n2nvt");
        assert_eq!(normalize_model("nmos18").unwrap().suffix, "_18");
        assert!(normalize_model("pmos_na").is_err());
    }

    #[test]
    fn diffusion_even_fingers_put_source_outside() {
        let d = virtuoso_diffusion("g45n1svt", 2e-6, 2);
        let get = |k: &str| d.iter().find(|(n, _)| n == k).unwrap().1;
        assert_eq!(get("as"), 1e-6 * (2.0 * 140e-9));
        assert_eq!(get("ad"), 1e-6 * (160e-9));
    }
}
