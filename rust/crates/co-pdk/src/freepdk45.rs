//! FreePDK45 flat BSIM4 card loading (ported from the former Python adapter;
//! behaviour guarded by the digest baseline).
//!
//! Each corner/polarity resolves one flat `.inc` card containing exactly one
//! `.model`. Its parameters are read with `parse_spice_number` (no expression
//! evaluation), and the instance parameters follow the same arithmetic and
//! `delvto` mismatch rule as the SKY130 adapter.

use std::collections::HashMap;

use co_spice::ParamMap;
use std::sync::Arc;

use co_spice::{parse_spice_library_text, parse_spice_number};

use crate::device::{
    DeviceCard, DeviceRequest, Extra, check_cache_key, model_or, ordered_set, section_or,
};
use crate::pyfmt::{py_float, py_opt_str, py_repr};
use crate::{CompiledPdk, PdkError, PdkResult, abspath, file_key, read_ascii_file};

/// A parsed, validated flat card (the cached per-file payload).
#[derive(Debug, Clone)]
pub struct Card {
    pub model_name: String,
    pub model_parameters: ParamMap,
    pub source_version: f64,
}

/// `_MODEL_NAME`: the card model per (flavoured) polarity.
fn model_name(polarity: &str) -> &'static str {
    match polarity {
        "nmos" => "NMOS_VTG",
        "pmos" => "PMOS_VTG",
        "nmos_vtl" => "NMOS_VTL",
        "pmos_vtl" => "PMOS_VTL",
        _ => unreachable!("polarity is normalized"),
    }
}

/// The SPICE device-type keyword (`nmos`/`pmos`), also for flavoured cards.
fn base_type(polarity: &str) -> &'static str {
    if polarity.starts_with("nmos") {
        "nmos"
    } else {
        "pmos"
    }
}

/// `_CORNER_DIRS`: `(nmos_dir, pmos_dir)` per corner.
pub(crate) fn corner_dirs(corner: &str) -> (&'static str, &'static str) {
    match corner {
        "nom" | "tt" => ("nom", "nom"),
        "ss" => ("ss", "ss"),
        "ff" => ("ff", "ff"),
        "sf" => ("ss", "ff"),
        "fs" => ("ff", "ss"),
        _ => unreachable!("corner is normalized"),
    }
}

/// `normalize_corner`: `None`/empty -> `nom`; validated against `_CORNER_DIRS`.
pub(crate) fn normalize_corner(corner: Option<&str>) -> PdkResult<String> {
    let corner = match corner {
        None | Some("") => return Ok("nom".to_string()),
        Some(c) => c,
    };
    let key = corner.to_lowercase();
    if matches!(key.as_str(), "nom" | "tt" | "ss" | "ff" | "sf" | "fs") {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown FreePDK45 corner {}; expected one of \
             ['ff', 'fs', 'nom', 'sf', 'ss', 'tt']",
            py_repr(corner)
        )))
    }
}

/// `normalize_polarity`: aliases n/nfet/p/pfet; the VTL flavours are kept.
pub(crate) fn normalize_polarity(polarity: &str) -> PdkResult<&'static str> {
    match polarity.to_lowercase().as_str() {
        "nmos" | "n" | "nfet" => Ok("nmos"),
        "pmos" | "p" | "pfet" => Ok("pmos"),
        "nmos_vtl" => Ok("nmos_vtl"),
        "pmos_vtl" => Ok("pmos_vtl"),
        _ => Err(PdkError::model(format!(
            "unknown FreePDK45 polarity {}; expected one of \
             ['nmos', 'nmos_vtl', 'pmos', 'pmos_vtl']",
            py_repr(polarity)
        ))),
    }
}

/// `freepdk45_card_path`: `{root}/freepdk45/models_{dir}/{MODEL}.inc`.
pub(crate) fn card_path(root: &str, polarity: &str, corner: &str) -> String {
    let (nmos_dir, pmos_dir) = corner_dirs(corner);
    let dir = if polarity.starts_with("nmos") {
        nmos_dir
    } else {
        pmos_dir
    };
    format!("{root}/freepdk45/models_{dir}/{}.inc", model_name(polarity))
}

fn parse_and_validate(path: &str, polarity: &str) -> PdkResult<Card> {
    let missing = || format!("FreePDK45 model card not found: {path}; set PDK_ROOT");
    let text = read_ascii_file(path, missing)?;
    let library = parse_spice_library_text(&text, path)?;
    let models = library.top_level.models();
    if models.len() != 1 {
        return Err(PdkError::model(format!(
            "{path} must contain exactly one .model statement"
        )));
    }
    let statement = models.values().next().expect("one model");
    let expected = model_name(polarity);
    let expected_type = base_type(polarity);
    let model_type = statement
        .arguments
        .first()
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if statement.name.as_deref() != Some(expected) || model_type != expected_type {
        return Err(PdkError::model(format!(
            "{path} defines {}/{}, expected {}/{}",
            py_opt_str(statement.name.as_deref()),
            py_repr(&model_type),
            py_repr(expected),
            py_repr(expected_type)
        )));
    }
    let mut parameters = ParamMap::new();
    for assignment in &statement.parameters {
        let value = parse_spice_number(&assignment.expression).map_err(|_| {
            // D12: name only, never the parameter value/expression text.
            PdkError::model(format!(
                "{path} has non-numeric model parameter {}",
                py_repr(&assignment.name)
            ))
        })?;
        parameters.insert(assignment.name.to_lowercase(), value);
    }
    // int(parameters.get("level", -1)) != 54  (int() truncates toward zero).
    let level = parameters.get("level").copied().unwrap_or(-1.0) as i64;
    if level != 54 {
        return Err(PdkError::model(format!(
            "{path} is not a BSIM4 level-54 card"
        )));
    }
    let version = parameters.get("version").copied().unwrap_or(-1.0);
    if version != 4.0 {
        return Err(PdkError::model(format!(
            "{path} uses unsupported BSIM4 version {}",
            py_float(version)
        )));
    }
    Ok(Card {
        model_name: expected.to_string(),
        model_parameters: parameters,
        source_version: version,
    })
}

/// Normalize polarity/corner, resolve the card path,
/// and parse/validate it once per file identity.
fn load_library(
    pdk: &CompiledPdk,
    polarity: &str,
    corner: Option<&str>,
) -> PdkResult<(&'static str, String, String, Arc<Card>)> {
    let polarity = normalize_polarity(polarity)?;
    let corner = normalize_corner(corner)?;
    let root = pdk
        .root()
        .ok_or_else(|| PdkError::model("FreePDK45 requires a PDK root (set PDK_ROOT)"))?;
    let path = abspath(&card_path(root, polarity, &corner));
    let key = file_key(&path, || {
        format!("FreePDK45 model card not found: {path}; set PDK_ROOT")
    })?;
    let card = {
        let mut cache = pdk.cache().fp45.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = cache.get(&key) {
            existing.clone()
        } else {
            let parsed = Arc::new(parse_and_validate(&path, polarity)?);
            cache.insert(key, parsed.clone());
            parsed
        }
    };
    Ok((polarity, corner, path, card))
}

/// FreePDK45 `device_card`: the unified
/// request path (`corner` is both the loaded and the binding corner).
pub fn device_card(pdk: &CompiledPdk, req: &DeviceRequest) -> PdkResult<DeviceCard> {
    let (polarity, corner, path, card) = load_library(pdk, &req.polarity, req.corner.as_deref())?;

    let binding_pdk = req
        .pdk
        .as_deref()
        .unwrap_or("freepdk45")
        .trim()
        .to_lowercase();
    if binding_pdk != "freepdk45" {
        return Err(PdkError::model(format!(
            "FreePDK45 card cannot serve PDK {}",
            py_repr(&binding_pdk)
        )));
    }
    let model = normalize_polarity(model_or(req.model.as_deref(), polarity))?;
    if model != polarity {
        return Err(PdkError::model(format!(
            "binding model {} conflicts with polarity {}",
            py_repr(model),
            py_repr(polarity)
        )));
    }
    let section = section_or(req.section.as_deref(), "inherit");
    if section.is_empty() {
        return Err(PdkError::model(
            "FreePDK45 section binding must be non-empty",
        ));
    }
    if section != "inherit" && normalize_corner(Some(&section))? != corner {
        return Err(PdkError::model(format!(
            "binding section {} conflicts with corner {}",
            py_repr(&section),
            py_repr(&corner)
        )));
    }
    let bin_selector = req.bin_selector.trim();
    if bin_selector.is_empty() {
        return Err(PdkError::model("FreePDK45 bin binding must be non-empty"));
    }
    if bin_selector.to_lowercase() != "auto"
        && bin_selector.to_lowercase() != card.model_name.to_lowercase()
    {
        return Err(PdkError::model(format!(
            "requested bin {}, resolved {}",
            py_repr(bin_selector),
            py_repr(&card.model_name)
        )));
    }

    let (width_um, length_um, nf, mult) = (req.width_um, req.length_um, req.nf, req.mult);
    if width_um <= 0.0 || length_um <= 0.0 {
        return Err(PdkError::model(
            "FreePDK45 width and length must be positive",
        ));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "FreePDK45 nf and mult must be positive integers",
        ));
    }
    let mut parameters: Vec<(String, f64)> = vec![
        ("w".into(), width_um * 1e-6),
        ("l".into(), length_um * 1e-6),
        ("nf".into(), nf as f64),
        ("m".into(), mult as f64),
    ];
    let mut extra_kinds: HashMap<String, bool> = HashMap::new(); // name -> is int
    extra_kinds.insert("nf".into(), true);
    extra_kinds.insert("m".into(), true);
    for (name, value) in &req.instance_parameters {
        let key = name.to_lowercase();
        extra_kinds.insert(key.clone(), false);
        ordered_set(&mut parameters, key, *value);
    }
    if req.mismatch_v != 0.0 {
        extra_kinds.insert("delvto".into(), false);
        ordered_set(&mut parameters, "delvto".into(), req.mismatch_v);
    }
    let extra: Vec<(String, Extra)> = parameters
        .iter()
        .map(|(n, v)| {
            let kind = if extra_kinds.get(n).copied().unwrap_or(false) {
                Extra::Other
            } else {
                Extra::Float(*v)
            };
            (n.clone(), kind)
        })
        .collect();
    check_cache_key(
        &binding_pdk,
        model,
        &section,
        bin_selector,
        &corner,
        width_um,
        length_um,
        nf,
        mult,
        req.temperature_c,
        req.mismatch_v,
        &extra,
    )?;

    Ok(DeviceCard {
        pdk: "freepdk45".into(),
        polarity: polarity.into(),
        polarity_sign: if polarity.starts_with("nmos") { 1 } else { -1 },
        corner,
        temperature_c: req.temperature_c,
        model_name: card.model_name.clone(),
        bin_name: card.model_name.clone(),
        model_type: base_type(polarity).into(),
        bsim4_version: card.source_version,
        source_version: card.source_version,
        model_parameters: card.model_parameters.clone(),
        instance_parameters: parameters.into_iter().collect(),
        card_path: path,
        macro_name: None,
        voltage: None,
        layout: None,
        instance_overrides: Vec::new(),
        macro_overrides: Vec::new(),
        bin: None,
        mulu0: None,
        card_u0: None,
    })
}
