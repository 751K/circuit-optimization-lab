//! TSMC65N MOS elaboration (ported from the former Python adapter; behaviour
//! guarded by the digest baseline).
//!
//! The licensed HSPICE delivery (one deck per voltage family) is parsed once
//! with the non-ASCII bytes dropped (`errors="ignore"`), and elaborated per
//! (corner, temperature, flavour) over the flavour's `setup`/corner/`mos`
//! section triple. A flavour macro (`nch_hvt_mac` ...) is instantiated at the
//! requested geometry; the bin is selected by the shared TSMC rule
//! ([`crate::tsmc28::select_bin`]) and numericized with the nominal
//! Monte-Carlo symbol injection of `_numeric_model_nominal_mc`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use co_spice::{
    ElaboratedLibrary, ErrorKind as SpiceErrorKind, NumericModel, ParamValue, SpiceModelLibrary,
    Statement, SubcircuitInstance, decode_ascii_ignore, elaborate_library,
    parse_spice_library_text,
};

use crate::device::{
    DeviceCard, DeviceRequest, check_cache_key, check_requested_bin, fold_mulu0, model_or,
    section_or,
};
use crate::pyfmt::{py_opt_str, py_repr, py_str_list, py_str_tuple};
use crate::tsmc28::{bin_from_bounds, check_numeric, resolved, select_bin};
use crate::{CompiledPdk, FileKey, PdkError, PdkResult, abspath, file_key};

/// `TSMC65_VOLTAGES`.
pub(crate) const VOLTAGES: [&str; 2] = ["2.5V", "3.3V"];
/// `TSMC65_MOS_FLAVOURS`.
pub const FLAVOURS: [&str; 9] = [
    "", "_hvt", "_lvt", "_mlvt", "_18", "_25", "_33", "_25od33", "_25ud18",
];
const MACRO_SUFFIX: &str = "_mac";

/// `_MODEL_FILE`.
fn model_file(voltage: &str) -> &'static str {
    match voltage {
        "2.5V" => "crn65lp_2d5_lk_v1d7.l",
        "3.3V" => "crn65lp_3d3_lk_v1d5.l",
        _ => unreachable!("voltage is normalized"),
    }
}

/// One parsed voltage-family deck with its per-(corner, temperature, flavour)
/// programs.
#[derive(Default)]
pub struct VoltageState {
    lib_key: Option<FileKey>,
    library: Option<Arc<SpiceModelLibrary>>,
    programs: HashMap<(String, u64, String), Arc<ElaboratedLibrary>>,
}

/// `normalize_voltage`.
pub fn normalize_voltage(voltage: &str) -> PdkResult<&'static str> {
    let key = voltage.trim().to_lowercase().replace(' ', "");
    match key.as_str() {
        "2.5" | "2.5v" | "2d5" => Ok("2.5V"),
        "3.3" | "3.3v" | "3d3" => Ok("3.3V"),
        _ => Err(PdkError::model(format!(
            "unknown TSMC65 voltage {}; expected one of {}",
            py_repr(voltage),
            py_str_tuple(&VOLTAGES)
        ))),
    }
}

/// `normalize_corner`: `nom` -> `tt`.
pub(crate) fn normalize_corner(corner: &str) -> PdkResult<String> {
    let mut key = corner.to_lowercase();
    if key == "nom" {
        key = "tt".to_string();
    }
    if matches!(key.as_str(), "tt" | "ss" | "ff" | "sf" | "fs") {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown TSMC65 corner {}; expected one of ('tt', 'ss', 'ff', 'sf', 'fs')",
            py_repr(corner)
        )))
    }
}

/// `normalize_polarity`.
pub(crate) fn normalize_polarity(polarity: &str) -> PdkResult<&'static str> {
    match polarity.to_lowercase().as_str() {
        "nmos" | "n" | "nfet" => Ok("nmos"),
        "pmos" | "p" | "pfet" => Ok("pmos"),
        _ => Err(PdkError::model(format!(
            "unknown TSMC65 polarity {}; expected nmos or pmos",
            py_repr(polarity)
        ))),
    }
}

/// `supported_models()`: every bare and `_mac` spelling, sorted.
pub fn supported_models() -> Vec<String> {
    let mut names: Vec<String> = vec!["nmos".into(), "pmos".into()];
    for prefix in ["nch", "pch"] {
        for flavour in FLAVOURS {
            names.push(format!("{prefix}{flavour}"));
            names.push(format!("{prefix}{flavour}{MACRO_SUFFIX}"));
        }
    }
    names.sort();
    names.dedup();
    names
}

/// `normalize_model`: `(macro, polarity, flavour)` for a binding model.
pub fn normalize_model(model: &str) -> PdkResult<(String, &'static str, String)> {
    let key = model.trim().to_lowercase();
    if key.is_empty() {
        return Err(PdkError::model("TSMC65 model binding must be non-empty"));
    }
    let key = match key.as_str() {
        "n" | "nfet" => "nmos".to_string(),
        "p" | "pfet" => "pmos".to_string(),
        _ => key,
    };
    match key.as_str() {
        "nmos" => return Ok((format!("nch{MACRO_SUFFIX}"), "nmos", String::new())),
        "pmos" => return Ok((format!("pch{MACRO_SUFFIX}"), "pmos", String::new())),
        _ => {}
    }
    let base: String = key.strip_suffix(MACRO_SUFFIX).unwrap_or(&key).to_string();
    let chars: Vec<char> = base.chars().collect();
    let prefix: String = chars.iter().take(3).collect();
    let flavour: String = chars.iter().skip(3).collect();
    let polarity = match prefix.as_str() {
        "nch" => Some("nmos"),
        "pch" => Some("pmos"),
        _ => None,
    };
    match polarity {
        Some(polarity) if FLAVOURS.contains(&flavour.as_str()) => {
            Ok((format!("{base}{MACRO_SUFFIX}"), polarity, flavour))
        }
        _ => Err(PdkError::model(format!(
            "unknown TSMC65 model {}; expected a polarity or one of {}",
            py_repr(model),
            py_str_tuple(&supported_models())
        ))),
    }
}

fn missing_message(path: &str) -> String {
    format!(
        "TSMC65N HSPICE model not found: {path}; set \
         TSMC65_MODEL_DIR/TSMC65_PDK_ROOT or install the local model"
    )
}

/// `_program`: parse once per file identity (non-ASCII bytes dropped),
/// elaborate the flavour's section triple once per (corner, temperature).
fn program(
    pdk: &CompiledPdk,
    voltage: &str,
    path: &str,
    key: FileKey,
    corner: &str,
    temp_c: f64,
    flavour: &str,
) -> PdkResult<Arc<ElaboratedLibrary>> {
    let mut states = pdk.cache().tsmc65.lock().unwrap_or_else(|p| p.into_inner());
    let state = states.entry(voltage.to_string()).or_default();
    if state.lib_key.as_ref() != Some(&key) {
        let bytes = std::fs::read(path).map_err(|_| PdkError::model(missing_message(path)))?;
        let text = decode_ascii_ignore(&bytes);
        let library = Arc::new(parse_spice_library_text(&text, &resolved(path))?);
        state.lib_key = Some(key);
        state.library = Some(library);
        state.programs.clear();
    }
    let library = state.library.clone().expect("library set");
    let program_key = (corner.to_string(), temp_c.to_bits(), flavour.to_string());
    if let Some(existing) = state.programs.get(&program_key) {
        return Ok(existing.clone());
    }
    let sections: Vec<String> = vec![
        format!("setup{flavour}"),
        format!("{corner}{flavour}"),
        format!("mos{flavour}"),
    ];
    let mut initial = HashMap::new();
    initial.insert("temper".to_string(), temp_c);
    let elaborated = elaborate_library(&library, &sections, initial, true).map_err(|e| {
        if e.kind == SpiceErrorKind::Elaboration {
            PdkError::model(format!(
                "TSMC65 {voltage} deck has no {} flavour sections {}: {}",
                if flavour.is_empty() { "core" } else { flavour },
                py_str_tuple(&sections),
                e.message
            ))
        } else {
            PdkError::from(e)
        }
    })?;
    let elaborated = Arc::new(elaborated);
    state.programs.insert(program_key, elaborated.clone());
    Ok(elaborated)
}

/// `_numeric_model_nominal_mc`: evaluate a model card, injecting a nominal
/// zero for each unknown Monte-Carlo perturbation symbol (names ending in
/// `_mc`, containing `mc`, starting with `par`/`a1`/`a2`/`b1`/`b2`) into the
/// instance scope, once per symbol.
fn numeric_model_nominal_mc(
    instance: &SubcircuitInstance,
    statement: &Statement,
) -> PdkResult<NumericModel> {
    let mut injected: HashSet<String> = HashSet::new();
    loop {
        match instance.numeric_model(statement, None) {
            Ok(numeric) => return Ok(numeric),
            Err(error) => {
                let Some(name) = error.unknown_symbol_name().map(str::to_string) else {
                    return Err(error.into());
                };
                let key = name.to_lowercase();
                let nominal = key.ends_with("_mc")
                    || key.starts_with("par")
                    || key.contains("mc")
                    || ["a1", "a2", "b1", "b2"].iter().any(|p| key.starts_with(p));
                if !nominal || injected.contains(&key) {
                    return Err(error.into());
                }
                instance.scope.set_value(&name, 0.0);
                injected.insert(key);
            }
        }
    }
}

/// TSMC65 `device_card`: the unified request path, including
/// the `to_bsim4_cards()` `mulu0 -> u0` fold.
pub fn device_card(pdk: &CompiledPdk, req: &DeviceRequest) -> PdkResult<DeviceCard> {
    // Voltage family, deck path, file identity.
    let voltage = normalize_voltage(req.voltage.as_deref().unwrap_or("2.5V"))?;
    let dir = pdk
        .voltage_dir(voltage)
        .ok_or_else(|| PdkError::model("TSMC65 requires a model directory root"))?;
    let path = abspath(&format!("{dir}/{}", model_file(voltage)));
    let file = file_key(&path, || missing_message(&path))?;

    let polarity = normalize_polarity(&req.polarity)?;
    let binding_pdk = req
        .pdk
        .as_deref()
        .unwrap_or("tsmc65n")
        .trim()
        .to_lowercase();
    if binding_pdk != "tsmc65n" {
        return Err(PdkError::model(format!(
            "TSMC65 card cannot serve PDK {}",
            py_repr(&binding_pdk)
        )));
    }
    let (macro_id, model_polarity, flavour) =
        normalize_model(model_or(req.model.as_deref(), polarity))?;
    if model_polarity != polarity {
        return Err(PdkError::model(format!(
            "binding model {} is {model_polarity}, which conflicts with polarity {}",
            py_opt_str(req.model.as_deref()),
            py_repr(polarity)
        )));
    }
    let corner = normalize_corner(req.corner.as_deref().unwrap_or("tt"))?;
    let section = section_or(req.section.as_deref(), &corner);
    if section.is_empty() {
        return Err(PdkError::model("TSMC65 section binding must be non-empty"));
    }
    if section != "inherit" && normalize_corner(&section)? != corner {
        return Err(PdkError::model(format!(
            "binding section {} conflicts with corner {}",
            py_repr(&section),
            py_repr(&corner)
        )));
    }
    let bin_selector = req.bin_selector.trim();
    if bin_selector.is_empty() {
        return Err(PdkError::model("TSMC65 bin binding must be non-empty"));
    }
    let (width_um, length_um, nf, mult) = (req.width_um, req.length_um, req.nf, req.mult);
    let (temp_c, mismatch_v) = (req.temperature_c, req.mismatch_v);
    if ![width_um, length_um, temp_c, mismatch_v]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(PdkError::model(
            "TSMC65 geometry, temperature, and mismatch must be finite",
        ));
    }
    if width_um <= 0.0 || length_um <= 0.0 {
        return Err(PdkError::model(
            "TSMC65 MOS width and length must be positive",
        ));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "TSMC65 nf and mult must be positive integers",
        ));
    }
    if temp_c <= -273.15 {
        return Err(PdkError::model(
            "TSMC65 temperature must be above absolute zero",
        ));
    }
    check_cache_key(
        &binding_pdk,
        &macro_id,
        &format!("{voltage}:{section}"),
        bin_selector,
        &corner,
        width_um,
        length_um,
        nf,
        mult,
        temp_c,
        mismatch_v,
        &[],
    )?;

    // `_build_core_card`.
    let program = program(pdk, voltage, &path, file, &corner, temp_c, &flavour)?;
    let geometry = vec![
        ("w".to_string(), ParamValue::Num(width_um * 1e-6)),
        ("l".to_string(), ParamValue::Num(length_um * 1e-6)),
        ("nf".to_string(), ParamValue::Num(nf as f64)),
        ("multi".to_string(), ParamValue::Num(mult as f64)),
        ("_delvto".to_string(), ParamValue::Num(mismatch_v)),
    ];
    let instance = program.instantiate(&macro_id, &geometry).map_err(|e| {
        if e.kind == SpiceErrorKind::Elaboration {
            PdkError::model(e.message)
        } else {
            PdkError::from(e)
        }
    })?;
    let elements = instance.elements();
    let mos_elements: Vec<&Statement> =
        elements.iter().copied().filter(|s| s.kind == "m").collect();
    let unsupported: Vec<String> = elements
        .iter()
        .filter(|s| s.kind != "m")
        .map(|s| s.kind.clone())
        .collect();
    if mos_elements.len() != 1 || !unsupported.is_empty() {
        return Err(PdkError::model(format!(
            "{macro_id} must expand to exactly one MOS and no other active \
             elements; mos={}, unsupported={}",
            mos_elements.len(),
            py_str_list(&unsupported)
        )));
    }
    let instance_parameters = instance.numeric_parameters(mos_elements[0], None)?;
    let get = |name: &str| {
        instance_parameters
            .get(name)
            .copied()
            .ok_or_else(|| PdkError::model(format!("instance has no {name}")))
    };
    let (selected, bounds) = select_bin(&instance, get("w")? / get("nf")?, get("l")?)?;
    let numeric = numeric_model_nominal_mc(&instance, selected)?;
    let bin_name = selected.name.clone().unwrap_or_default();
    check_numeric(&numeric, &macro_id, polarity, &bin_name)?;
    check_requested_bin(bin_selector, &bin_name)?;

    let mut card = DeviceCard {
        pdk: "tsmc65".into(),
        polarity: polarity.into(),
        polarity_sign: if polarity == "nmos" { 1 } else { -1 },
        corner,
        temperature_c: temp_c,
        model_name: bin_name.clone(),
        bin: Some(bin_from_bounds(&bin_name, &bounds)),
        bin_name,
        model_type: numeric.model_type.to_lowercase(),
        bsim4_version: 4.5,
        source_version: 4.5,
        model_parameters: numeric.parameters,
        instance_parameters,
        card_path: path,
        macro_name: Some(macro_id),
        voltage: Some(voltage.to_string()),
        layout: None,
        instance_overrides: Vec::new(),
        macro_overrides: Vec::new(),
        mulu0: None,
        card_u0: None,
    };
    fold_mulu0(&mut card)?;
    Ok(card)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spellings_resolve_to_one_macro() {
        assert_eq!(normalize_model("nmos").unwrap().0, "nch_mac");
        assert_eq!(normalize_model("P").unwrap().0, "pch_mac");
        let (m, p, f) = normalize_model("nch_hvt").unwrap();
        assert_eq!((m.as_str(), p, f.as_str()), ("nch_hvt_mac", "nmos", "_hvt"));
        assert_eq!(
            normalize_model("PCH_25OD33_MAC").unwrap().0,
            "pch_25od33_mac"
        );
        assert!(normalize_model("nch_xyz").is_err());
        assert!(normalize_model(" ").is_err());
        assert_eq!(supported_models().len(), 38);
    }

    #[test]
    fn voltage_aliases() {
        assert_eq!(normalize_voltage(" 3 D3 ").unwrap(), "3.3V");
        assert_eq!(normalize_voltage("2.5").unwrap(), "2.5V");
        let error = normalize_voltage("1.8V").unwrap_err();
        assert_eq!(
            error.message,
            "unknown TSMC65 voltage '1.8V'; expected one of ('2.5V', '3.3V')"
        );
    }
}
