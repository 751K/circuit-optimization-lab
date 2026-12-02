//! SKY130 resolved-card loading (ported from the former Python adapter;
//! behaviour guarded by the digest baseline).
//!
//! The model parameters are read from a bundled flat JSON card whose filename
//! encodes polarity/corner/geometry (`W{width:g}_L{length:g}`). Instance
//! parameters follow the FreePDK45 arithmetic and `delvto` mismatch rule.

use std::collections::HashMap;

use co_spice::ParamMap;
use std::sync::Arc;

use crate::device::{
    DeviceCard, DeviceRequest, Extra, check_cache_key, model_or, ordered_set, section_or,
};
use crate::gformat::format_g;
use crate::json::parse_flat_object;
use crate::pyfmt::{py_float, py_opt_str, py_repr};
use crate::{CompiledPdk, PdkError, PdkResult, file_key};

fn subckt(polarity: &str) -> &'static str {
    match polarity {
        "nmos" => "sky130_fd_pr__nfet_01v8",
        "pmos" => "sky130_fd_pr__pfet_01v8",
        _ => unreachable!("polarity is normalized"),
    }
}

/// `normalize_corner`: `None`/`""`/`nom` -> `tt`; validated against the five
/// SKY130 corners.
pub(crate) fn normalize_corner(corner: Option<&str>) -> PdkResult<String> {
    let key = match corner {
        None | Some("") | Some("nom") => "tt".to_string(),
        Some(c) => c.to_lowercase(),
    };
    if matches!(key.as_str(), "tt" | "ss" | "ff" | "sf" | "fs") {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown SKY130 corner {}; expected one of \
             ('tt', 'ss', 'ff', 'sf', 'fs')",
            py_opt_str(corner)
        )))
    }
}

pub(crate) fn normalize_polarity(polarity: &str) -> PdkResult<&'static str> {
    match polarity.to_lowercase().as_str() {
        "nmos" | "n" | "nfet" => Ok("nmos"),
        "pmos" | "p" | "pfet" => Ok("pmos"),
        _ => Err(PdkError::model(format!(
            "unknown SKY130 polarity {}; expected nmos or pmos",
            py_repr(polarity)
        ))),
    }
}

/// `sky130_card_filename`.
pub(crate) fn card_filename(polarity: &str, corner: &str, width_um: f64, length_um: f64) -> String {
    format!(
        "{}_{corner}_W{}_L{}.json",
        subckt(polarity),
        format_g(width_um),
        format_g(length_um)
    )
}

/// `str(Path(directory) / filename)`.
fn join(directory: &str, filename: &str) -> String {
    if directory.ends_with('/') {
        format!("{directory}{filename}")
    } else {
        format!("{directory}/{filename}")
    }
}

fn read_model_parameters(path: &str) -> PdkResult<ParamMap> {
    let text = std::fs::read_to_string(path)
        .map_err(|_| PdkError::model(format!("invalid resolved SKY130 card: {path}")))?;
    let pairs = parse_flat_object(&text)
        .map_err(|_| PdkError::model(format!("invalid resolved SKY130 card: {path}")))?;
    let mut parameters = ParamMap::new();
    for (name, value) in pairs {
        parameters.insert(name.to_lowercase(), value);
    }
    if !parameters.contains_key("vth0") {
        return Err(PdkError::model(format!(
            "resolved SKY130 card has no vth0 parameter: {path}"
        )));
    }
    let version = parameters.get("version").copied().unwrap_or(-1.0);
    if version != 4.5 {
        return Err(PdkError::model(format!(
            "{path} uses unsupported BSIM4 version {}",
            py_float(version)
        )));
    }
    Ok(parameters)
}

/// SKY130 `device_card`: the unified request path. The card directories
/// (`sky130_card_dirs()`: `SKY130_CARD_DIR` override, then the bundled cards)
/// come from the [`CompiledPdk`] configuration, in lookup order.
pub fn device_card(pdk: &CompiledPdk, req: &DeviceRequest) -> PdkResult<DeviceCard> {
    let polarity = normalize_polarity(&req.polarity)?;
    let binding_pdk = req.pdk.as_deref().unwrap_or("sky130").trim().to_lowercase();
    if binding_pdk != "sky130" {
        return Err(PdkError::model(format!(
            "SKY130 card cannot serve PDK {}",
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
    let corner = normalize_corner(Some(req.corner.as_deref().unwrap_or("tt")))?;
    let section = section_or(req.section.as_deref(), "inherit");
    if section.is_empty() {
        return Err(PdkError::model("SKY130 section binding must be non-empty"));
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
        return Err(PdkError::model("SKY130 bin binding must be non-empty"));
    }
    let (width_um, length_um, nf, mult) = (req.width_um, req.length_um, req.nf, req.mult);
    let reference_width_um = req.reference_width_um.unwrap_or(width_um);
    if width_um <= 0.0 || length_um <= 0.0 || reference_width_um <= 0.0 {
        return Err(PdkError::model(
            "SKY130 widths and lengths must be positive",
        ));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "SKY130 nf and mult must be positive integers",
        ));
    }

    // `sky130_card_path`: first directory holding the file.
    let filename = card_filename(polarity, &corner, reference_width_um, length_um);
    let dirs = pdk.search_dirs();
    let path = dirs
        .iter()
        .map(|dir| join(dir, &filename))
        .find(|candidate| std::path::Path::new(candidate).is_file())
        .ok_or_else(|| {
            PdkError::model(format!(
                "resolved SKY130 BSIM4 card {} was not found in {}. Use a bundled \
                 geometry, set SKY130_CARD_DIR, or explicitly generate an oracle card \
                 with circuitopt.oracle.sky130_model.extract_sky130_card().",
                py_repr(&filename),
                dirs.join(", ")
            ))
        })?;
    let resolved_bin = filename
        .strip_suffix(".json")
        .unwrap_or(&filename)
        .to_string();
    if bin_selector.to_lowercase() != "auto"
        && bin_selector.to_lowercase() != resolved_bin.to_lowercase()
    {
        return Err(PdkError::model(format!(
            "requested bin {}, resolved {}",
            py_repr(bin_selector),
            py_repr(&resolved_bin)
        )));
    }
    let key = file_key(&path, || {
        format!("resolved SKY130 BSIM4 card {filename:?} disappeared: {path}")
    })?;
    let model_parameters = {
        let mut cache = pdk.cache().sky.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = cache.get(&key) {
            existing.clone()
        } else {
            let parsed = Arc::new(read_model_parameters(&path)?);
            cache.insert(key, parsed.clone());
            parsed
        }
    };

    let mut parameters: Vec<(String, f64)> = vec![
        ("w".into(), width_um * 1e-6),
        ("l".into(), length_um * 1e-6),
        ("nf".into(), nf as f64),
        ("m".into(), mult as f64),
    ];
    let mut is_int: HashMap<String, bool> = HashMap::new();
    is_int.insert("nf".into(), true);
    is_int.insert("m".into(), true);
    for (name, value) in &req.instance_parameters {
        let key = name.to_lowercase();
        is_int.insert(key.clone(), false);
        ordered_set(&mut parameters, key, *value);
    }
    if req.mismatch_v != 0.0 {
        is_int.insert("delvto".into(), false);
        ordered_set(&mut parameters, "delvto".into(), req.mismatch_v);
    }
    let mut extra: Vec<(String, Extra)> = vec![(
        "reference_width_um".into(),
        Extra::Float(reference_width_um),
    )];
    for (name, value) in &parameters {
        let kind = if is_int.get(name).copied().unwrap_or(false) {
            Extra::Other
        } else {
            Extra::Float(*value)
        };
        extra.push((name.clone(), kind));
    }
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
        pdk: "sky130".into(),
        polarity: polarity.into(),
        polarity_sign: if polarity == "nmos" { 1 } else { -1 },
        corner,
        temperature_c: req.temperature_c,
        model_name: resolved_bin.clone(),
        bin_name: resolved_bin,
        model_type: polarity.into(),
        bsim4_version: 4.5,
        source_version: 4.5,
        model_parameters: (*model_parameters).clone(),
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
