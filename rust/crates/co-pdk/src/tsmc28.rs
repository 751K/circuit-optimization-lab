//! TSMC28HPC+ core-MOS elaboration (ported from the former Python adapter;
//! behaviour guarded by the digest baseline).
//!
//! The licensed HSPICE `.l` delivery is parsed once and elaborated per
//! (corner, temperature). A macro (`nch_mac`/`pch_mac`) is instantiated at the
//! requested geometry, its single MOS element supplies the instance parameters,
//! and its `.model` bins are selected by the same half-open (then inclusive)
//! width/length rule as [`select_bin`].

use std::collections::HashMap;

use co_spice::ParamMap;
use std::sync::Arc;

use co_spice::{
    ElaboratedLibrary, ErrorKind as SpiceErrorKind, ParamValue, SpiceModelLibrary, Statement,
    SubcircuitInstance, elaborate_library, parse_spice_library_text,
};

use crate::device::{
    DeviceCard, DeviceRequest, Extra, InstanceValue, check_cache_key, check_requested_bin,
    fold_mulu0, model_or, normalize_instance_overrides, section_or, version_repr,
};
use crate::gformat::format_g;
use crate::pyfmt::{py_opt_str, py_repr, py_str_list, py_str_tuple};
use crate::{Bin, CompiledPdk, FileKey, PdkError, PdkResult, abspath, file_key, read_ascii_file};

const MODEL_FILE: &str = "cln28hpcp_1d8_elk_v1d0_2p2.l";
const BIN_PARAMETERS: [&str; 4] = ["lmin", "lmax", "wmin", "wmax"];

/// Cached parsed library plus per-(corner, temperature) elaborated programs.
#[derive(Default)]
pub struct TsmcState {
    lib_key: Option<FileKey>,
    library: Option<Arc<SpiceModelLibrary>>,
    programs: HashMap<(String, u64), Arc<ElaboratedLibrary>>,
}

/// Instance-geometry modes, mirroring `TSMC28_LAYOUTS`.
pub const LAYOUTS: [&str; 2] = ["macro", "virtuoso"];
/// Default layout, mirroring the Python `layout="virtuoso"` default.
pub const DEFAULT_LAYOUT: &str = "virtuoso";

const VIRTUOSO_SA0_M: f64 = 75e-9;
const VIRTUOSO_SD_M: f64 = 100e-9;
const VIRTUOSO_SAPB: &str = "pwr((sa4*scale+1e-9)*pwr(spbvar-spavar+1e-9,3),0.25)/scale";

/// One macro stress kernel (`_lod_kernels` in the reference), evaluated with
/// the same floating-point operation order.
fn lod_kernel(name: &str, x: f64, scale: f64, lef: f64) -> f64 {
    match name {
        "sa" => 1.0 / (x * scale + 0.5 * lef),
        "sa1" => (x * scale + 0.1 * lef).powf(-3.0),
        "sa2" => ((5e-7 / (x * scale + 0.5 * lef)).powf(2.0) + 1.0).sqrt(),
        "sa3" => 1.0 / (1.0 + (5e-7 / (x * scale + 0.1 * lef)).powf(3.0)),
        "sa4" => 1.0 / (x * scale + 1e-9),
        _ => unreachable!("known kernel"),
    }
}

/// `_invert_monotonic`: bisection with the reference's exact update order.
fn invert_monotonic(
    f: &dyn Fn(f64) -> f64,
    target: f64,
    mut lo: f64,
    mut hi: f64,
) -> PdkResult<f64> {
    let mut flo = f(lo) - target;
    let fhi = f(hi) - target;
    if flo == 0.0 {
        return Ok(lo);
    }
    if flo * fhi > 0.0 {
        return Err(PdkError::model(
            "LOD kernel inversion did not bracket a root",
        ));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid) - target;
        if (fm > 0.0) == (flo > 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-15 * hi {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// CPython 3.12+ `sum()` over floats: Neumaier-compensated accumulation from
/// `0.0`, the compensation added only when non-zero and finite.
fn python_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0_f64;
    let mut compensation = 0.0_f64;
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            compensation += (total - t) + x;
        } else {
            compensation += (x - t) + total;
        }
        total = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// `virtuoso_lde`: the layout-dependent macro parameters the Virtuoso CDF
/// netlists, in the reference's insertion order. The kernel mean reproduces the
/// reference's builtin `sum()` (compensated since CPython 3.12).
pub fn virtuoso_lde(
    width_m: f64,
    length_m: f64,
    nf: i64,
    scale: f64,
) -> PdkResult<Vec<(String, ParamValue)>> {
    let (sa0, sd) = (VIRTUOSO_SA0_M, VIRTUOSO_SD_M);
    let positions: Vec<f64> = (0..nf)
        .map(|i| sa0 + (i as f64) * (sd + length_m))
        .collect();
    let lef = length_m * scale;
    let mut out = vec![("sd".to_string(), ParamValue::Num(sd))];
    for name in ["sa", "sa1", "sa2", "sa3", "sa4"] {
        let value = if nf == 1 {
            sa0
        } else {
            let kernel = |x: f64| lod_kernel(name, x, scale, lef);
            let total = python_sum(positions.iter().map(|&x| kernel(x)));
            let target = total / (nf as f64);
            invert_monotonic(
                &kernel,
                target,
                positions[0],
                positions[positions.len() - 1],
            )?
        };
        out.push((name.to_string(), ParamValue::Num(value)));
        if name != "sa4" {
            out.push((format!("sb{}", &name[2..]), ParamValue::Num(value)));
        }
    }
    let fw = width_m / (nf as f64);
    let (src, drn): ((i64, i64), (i64, i64)) = if nf % 2 != 0 {
        ((1, (nf - 1) / 2), (1, (nf - 1) / 2))
    } else {
        ((2, nf / 2 - 1), (0, nf / 2))
    };
    let area = |(o, i): (i64, i64)| fw * ((o as f64) * sa0 + (i as f64) * sd);
    let perim = |(o, i): (i64, i64)| ((2 * o) as f64) * (fw + sa0) + ((2 * i) as f64) * (fw + sd);
    out.push(("as".to_string(), ParamValue::Num(area(src))));
    out.push(("ad".to_string(), ParamValue::Num(area(drn))));
    out.push(("ps".to_string(), ParamValue::Num(perim(src))));
    out.push(("pd".to_string(), ParamValue::Num(perim(drn))));
    for (name, value) in [
        ("spmt", 1e15 / 0.9),
        ("spmb", 1e15 / 0.9),
        ("spomt", 0.0),
        ("spomb", 0.0),
        ("spomt1", 1e60 / 0.9),
        ("spomb1", 1e60 / 0.9),
        ("dfm_flag", 0.0),
    ] {
        out.push((name.to_string(), ParamValue::Num(value)));
    }
    out.push((
        "sapb".to_string(),
        ParamValue::Str(VIRTUOSO_SAPB.to_string()),
    ));
    Ok(out)
}

fn macro_name(polarity: &str) -> &'static str {
    match polarity {
        "nmos" => "nch_mac",
        "pmos" => "pch_mac",
        _ => unreachable!("polarity is normalized"),
    }
}

/// `normalize_layout`.
fn normalize_layout(layout: &str) -> PdkResult<String> {
    let key = layout.trim().to_lowercase();
    if !LAYOUTS.contains(&key.as_str()) {
        return Err(PdkError::model(format!(
            "unknown TSMC28 layout {}; expected one of {}",
            py_repr(layout),
            py_str_tuple(&LAYOUTS)
        )));
    }
    Ok(key)
}

/// `_normalize_corner`: `nom` -> `tt`; validated against the five core corners.
pub(crate) fn normalize_corner(corner: &str) -> PdkResult<String> {
    let mut key = corner.to_lowercase();
    if key == "nom" {
        key = "tt".to_string();
    }
    if matches!(key.as_str(), "tt" | "ss" | "ff" | "sf" | "fs") {
        Ok(key)
    } else {
        Err(PdkError::model(format!(
            "unknown TSMC28 core corner {}; expected one of \
             ('tt', 'ss', 'ff', 'sf', 'fs')",
            py_repr(corner)
        )))
    }
}

pub(crate) fn normalize_polarity(polarity: &str) -> PdkResult<&'static str> {
    match polarity.to_lowercase().as_str() {
        "nmos" | "n" | "nfet" => Ok("nmos"),
        "pmos" | "p" | "pfet" => Ok("pmos"),
        _ => Err(PdkError::model(format!(
            "unknown TSMC28 core polarity {}; expected nmos or pmos",
            py_repr(polarity)
        ))),
    }
}

/// `_select_bin` (shared by TSMC28 and TSMC65): half-open `lmin<=l<lmax`,
/// `wmin<=w<wmax`; if none match and exactly one bin is inclusive-closed, use
/// it. Exactly one bin must remain.
pub(crate) fn select_bin(
    instance: &SubcircuitInstance,
    width_m: f64,
    length_m: f64,
) -> PdkResult<(&Statement, ParamMap)> {
    let names: Vec<String> = BIN_PARAMETERS.iter().map(|s| s.to_string()).collect();
    let mut candidates: Vec<(&Statement, ParamMap)> = Vec::new();
    let mut inclusive: Vec<(&Statement, ParamMap)> = Vec::new();
    for statement in instance.model_statements() {
        let bounds = instance.numeric_model(statement, Some(&names))?.parameters;
        let bound = |name: &str| {
            bounds
                .get(name)
                .copied()
                .ok_or_else(|| PdkError::model(format!("bin lacks {name}")))
        };
        let (lmin, lmax, wmin, wmax) = (
            bound("lmin")?,
            bound("lmax")?,
            bound("wmin")?,
            bound("wmax")?,
        );
        let half_open = lmin <= length_m && length_m < lmax && wmin <= width_m && width_m < wmax;
        let closed = lmin <= length_m && length_m <= lmax && wmin <= width_m && width_m <= wmax;
        if half_open {
            candidates.push((statement, bounds.clone()));
        }
        if closed {
            inclusive.push((statement, bounds));
        }
    }
    if candidates.is_empty() && inclusive.len() == 1 {
        candidates = inclusive;
    }
    if candidates.len() != 1 {
        let names: Vec<String> = candidates
            .iter()
            .map(|(s, _)| py_opt_str(s.name.as_deref()))
            .collect();
        return Err(PdkError::model(format!(
            "geometry W={} m L={} m selects {} bins ([{}]); expected exactly one",
            format_g(width_m),
            format_g(length_m),
            candidates.len(),
            names.join(", ")
        )));
    }
    Ok(candidates.into_iter().next().expect("one bin"))
}

fn missing_message(path: &str) -> String {
    format!(
        "TSMC28HPC+ HSPICE model not found: {path}; set \
         TSMC28_MODEL_DIR/TSMC28_PDK_ROOT or install the local model"
    )
}

/// The delivery path (`_model_path`) and its file identity.
fn model_path(pdk: &CompiledPdk) -> PdkResult<(String, FileKey)> {
    let root = pdk
        .root()
        .ok_or_else(|| PdkError::model("TSMC28 requires a model directory root"))?;
    let path = abspath(&format!("{root}/{MODEL_FILE}"));
    let key = file_key(&path, || missing_message(&path))?;
    Ok((path, key))
}

/// Parse once per file identity, elaborate once
/// per (corner, temperature).
fn program(
    pdk: &CompiledPdk,
    path: &str,
    key: FileKey,
    corner: &str,
    temp_c: f64,
) -> PdkResult<Arc<ElaboratedLibrary>> {
    let mut state = pdk.cache().tsmc.lock().unwrap_or_else(|p| p.into_inner());
    if state.lib_key.as_ref() != Some(&key) {
        let text = read_ascii_file(path, || missing_message(path))?;
        let library = Arc::new(parse_spice_library_text(&text, &resolved(path))?);
        state.lib_key = Some(key);
        state.library = Some(library);
        state.programs.clear();
    }
    let library = state.library.clone().expect("library set");
    let program_key = (corner.to_string(), temp_c.to_bits());
    if let Some(existing) = state.programs.get(&program_key) {
        return Ok(existing.clone());
    }
    let sections: Vec<String> = vec![
        "setup".into(),
        corner.to_string(),
        "global".into(),
        "total".into(),
        "stat".into(),
    ];
    let mut initial = HashMap::new();
    initial.insert("temper".to_string(), temp_c);
    let elaborated = Arc::new(elaborate_library(&library, &sections, initial, true)?);
    state.programs.insert(program_key, elaborated.clone());
    Ok(elaborated)
}

/// `Path(path).resolve()` — the path the reference hands its deck parser.
pub(crate) fn resolved(path: &str) -> String {
    std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string())
}

/// `_macro_parameter_names`: the macro template's parameter names.
fn macro_parameter_names(program: &ElaboratedLibrary, polarity: &str) -> PdkResult<Vec<String>> {
    let template = program
        .subcircuits
        .get(macro_name(polarity))
        .ok_or_else(|| PdkError::model(format!("TSMC28 deck has no {}", macro_name(polarity))))?;
    Ok(template
        .parameters
        .iter()
        .map(|assignment| assignment.name.clone())
        .collect())
}

/// The reference wraps only a `SpiceElaborationError` into its model error.
fn wrap_elaboration(e: co_spice::SpiceError) -> PdkError {
    if e.kind == SpiceErrorKind::Elaboration {
        PdkError::model(e.message)
    } else {
        PdkError::from(e)
    }
}

/// `{**lde, **overrides}`: generated layout values, then explicit overrides
/// replacing in place (dict-merge order).
fn merge_applied(
    lde: Vec<(String, ParamValue)>,
    overrides: &[(String, ParamValue)],
) -> Vec<(String, ParamValue)> {
    let mut applied = lde;
    for (name, value) in overrides {
        if let Some(slot) = applied.iter_mut().find(|(n, _)| n == name) {
            slot.1 = value.clone();
        } else {
            applied.push((name.clone(), value.clone()));
        }
    }
    applied
}

/// The core of `_build_core_card`: instantiate the macro at the geometry (+
/// layout values + overrides), take its single MOS, select the bin, and
/// numericize it.
struct CoreBuild {
    model_parameters: ParamMap,
    instance_parameters: ParamMap,
    bin_name: String,
    model_type: String,
    bounds: ParamMap,
    applied: Vec<(String, ParamValue)>,
}

#[allow(clippy::too_many_arguments)]
fn build_core(
    program: &ElaboratedLibrary,
    polarity: &str,
    width_um: f64,
    length_um: f64,
    nf: i64,
    mult: i64,
    mismatch_v: f64,
    layout: &str,
    overrides: &[(String, ParamValue)],
) -> PdkResult<CoreBuild> {
    let macro_id = macro_name(polarity);
    let geometry = vec![
        ("w".to_string(), ParamValue::Num(width_um * 1e-6)),
        ("l".to_string(), ParamValue::Num(length_um * 1e-6)),
        ("nf".to_string(), ParamValue::Num(nf as f64)),
        ("multi".to_string(), ParamValue::Num(mult as f64)),
        ("_delvto".to_string(), ParamValue::Num(mismatch_v)),
    ];
    let mut lde: Vec<(String, ParamValue)> = Vec::new();
    if layout == "virtuoso" {
        let probe = program
            .instantiate(macro_id, &geometry)
            .map_err(wrap_elaboration)?;
        let scale = probe.scope.evaluate("scale").map_err(PdkError::from)?;
        lde = virtuoso_lde(width_um * 1e-6, length_um * 1e-6, nf, scale)?;
    }
    let applied = merge_applied(lde, overrides);
    let mut params = geometry;
    params.extend(applied.iter().cloned());
    let instance = program
        .instantiate(macro_id, &params)
        .map_err(wrap_elaboration)?;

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
    // BSIM4 bins on effective width per finger.
    let (selected, bounds) = select_bin(&instance, get("w")? / get("nf")?, get("l")?)?;
    let numeric = instance.numeric_model(selected, None)?;
    let bin_name = selected.name.clone().unwrap_or_default();
    check_numeric(&numeric, macro_id, polarity, &bin_name)?;
    Ok(CoreBuild {
        model_type: numeric.model_type.to_lowercase(),
        model_parameters: numeric.parameters,
        instance_parameters,
        bin_name,
        bounds,
        applied,
    })
}

/// The type / level-54 / version-4.5 checks of `_build_core_card` (shared with
/// TSMC65).
pub(crate) fn check_numeric(
    numeric: &co_spice::NumericModel,
    macro_id: &str,
    polarity: &str,
    bin_name: &str,
) -> PdkResult<()> {
    if numeric.model_type.to_lowercase() != polarity {
        return Err(PdkError::model(format!(
            "{macro_id} selected {}, expected {}",
            py_repr(&numeric.model_type),
            py_repr(polarity)
        )));
    }
    let level = numeric.parameters.get("level").copied().unwrap_or(-1.0) as i64;
    if level != 54 {
        return Err(PdkError::model(format!(
            "{bin_name} is not a BSIM4 level-54 model"
        )));
    }
    // version in {4.5, 4.50} (identical floats); absent -> unsupported.
    let version = numeric.parameters.get("version").copied();
    if version != Some(4.5) {
        return Err(PdkError::model(format!(
            "{bin_name} uses unsupported BSIM4 version {}",
            version_repr(version)
        )));
    }
    Ok(())
}

pub(crate) fn bin_from_bounds(name: &str, bounds: &ParamMap) -> Bin {
    Bin {
        name: name.to_string(),
        lmin: bounds.get("lmin").copied().unwrap_or_default(),
        lmax: bounds.get("lmax").copied().unwrap_or_default(),
        wmin: bounds.get("wmin").copied().unwrap_or_default(),
        wmax: bounds.get("wmax").copied().unwrap_or_default(),
    }
}

/// TSMC28 `device_card`: the unified request path, including
/// the `to_bsim4_cards()` `mulu0 -> u0` fold.
pub fn device_card(pdk: &CompiledPdk, req: &DeviceRequest) -> PdkResult<DeviceCard> {
    let (path, file) = model_path(pdk)?;
    let layout = normalize_layout(req.layout.as_deref().unwrap_or(DEFAULT_LAYOUT))?;
    let polarity = normalize_polarity(&req.polarity)?;
    let binding_pdk = req
        .pdk
        .as_deref()
        .unwrap_or("tsmc28hpcp")
        .trim()
        .to_lowercase();
    if binding_pdk != "tsmc28hpcp" {
        return Err(PdkError::model(format!(
            "TSMC28 core card cannot serve PDK {}",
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
    let corner = normalize_corner(req.corner.as_deref().unwrap_or("tt"))?;
    let section = section_or(req.section.as_deref(), &corner);
    if section.is_empty() {
        return Err(PdkError::model("TSMC28 section binding must be non-empty"));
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
        return Err(PdkError::model("TSMC28 bin binding must be non-empty"));
    }
    let (width_um, length_um, nf, mult) = (req.width_um, req.length_um, req.nf, req.mult);
    let (temp_c, mismatch_v) = (req.temperature_c, req.mismatch_v);
    if ![width_um, length_um, temp_c, mismatch_v]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(PdkError::model(
            "TSMC28 geometry, temperature, and mismatch must be finite",
        ));
    }
    if width_um <= 0.0 || length_um <= 0.0 {
        return Err(PdkError::model(
            "core MOS width and length must be positive",
        ));
    }
    if nf < 1 || mult < 1 {
        return Err(PdkError::model(
            "core MOS nf and mult must be positive integers",
        ));
    }
    if temp_c <= -273.15 {
        return Err(PdkError::model(
            "TSMC28 temperature must be above absolute zero",
        ));
    }
    let program = program(pdk, &path, file, &corner, temp_c)?;
    let overrides = normalize_instance_overrides(
        &req.instance,
        &macro_parameter_names(&program, polarity)?,
        macro_name(polarity),
    )?;
    let mut extra: Vec<(String, Extra)> = vec![("layout".into(), Extra::Other)];
    for (name, value) in &overrides {
        extra.push((format!("inst.{name}"), Extra::Float(*value)));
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
        temp_c,
        mismatch_v,
        &extra,
    )?;

    let numeric_overrides: Vec<(String, ParamValue)> = overrides
        .iter()
        .map(|(n, v)| (n.clone(), ParamValue::Num(*v)))
        .collect();
    let core = build_core(
        &program,
        polarity,
        width_um,
        length_um,
        nf,
        mult,
        mismatch_v,
        &layout,
        &numeric_overrides,
    )?;
    check_requested_bin(bin_selector, &core.bin_name)?;
    let mut card = DeviceCard {
        pdk: "tsmc28".into(),
        polarity: polarity.into(),
        polarity_sign: if polarity == "nmos" { 1 } else { -1 },
        corner,
        temperature_c: temp_c,
        model_name: core.bin_name.clone(),
        bin: Some(bin_from_bounds(&core.bin_name, &core.bounds)),
        bin_name: core.bin_name,
        model_type: core.model_type,
        bsim4_version: 4.5,
        source_version: 4.5,
        model_parameters: core.model_parameters,
        instance_parameters: core.instance_parameters,
        card_path: path,
        macro_name: Some(macro_name(polarity).into()),
        voltage: None,
        layout: Some(layout),
        instance_overrides: overrides,
        macro_overrides: core.applied,
        mulu0: None,
        card_u0: None,
    };
    fold_mulu0(&mut card)?;
    Ok(card)
}

/// `macro_parameters`: the numeric macro parameters an
/// instance line must pass for this layout (layout values, then the binding's
/// overrides, each evaluated in the macro's scope); `w`/`l`/`nf` excluded.
#[allow(clippy::too_many_arguments)]
pub fn macro_parameters(
    pdk: &CompiledPdk,
    polarity: &str,
    width_um: f64,
    length_um: f64,
    nf: i64,
    corner: &str,
    temperature_c: f64,
    instance: &[(String, InstanceValue)],
    layout: &str,
) -> PdkResult<Vec<(String, f64)>> {
    // The deck path is resolved (and can fail) before the request is validated.
    let (path, file) = model_path(pdk)?;
    let layout = normalize_layout(layout)?;
    if layout == "macro" && instance.is_empty() {
        return Ok(Vec::new()); // nothing to pass; no need to read the deck
    }
    let polarity = normalize_polarity(polarity)?;
    let corner = normalize_corner(corner)?;
    let program = program(pdk, &path, file, &corner, temperature_c)?;
    let overrides = normalize_instance_overrides(
        instance,
        &macro_parameter_names(&program, polarity)?,
        macro_name(polarity),
    )?;
    let macro_id = macro_name(polarity);
    let geometry = vec![
        ("w".to_string(), ParamValue::Num(width_um * 1e-6)),
        ("l".to_string(), ParamValue::Num(length_um * 1e-6)),
        ("nf".to_string(), ParamValue::Num(nf as f64)),
        ("multi".to_string(), ParamValue::Num(1.0)),
        ("_delvto".to_string(), ParamValue::Num(0.0)),
    ];
    let mut lde: Vec<(String, ParamValue)> = Vec::new();
    if layout == "virtuoso" {
        let probe = program
            .instantiate(macro_id, &geometry)
            .map_err(wrap_elaboration)?;
        let scale = probe.scope.evaluate("scale").map_err(PdkError::from)?;
        lde = virtuoso_lde(width_um * 1e-6, length_um * 1e-6, nf, scale)?;
    }
    let numeric_overrides: Vec<(String, ParamValue)> = overrides
        .iter()
        .map(|(n, v)| (n.clone(), ParamValue::Num(*v)))
        .collect();
    let applied = merge_applied(lde, &numeric_overrides);
    if applied.is_empty() {
        return Ok(Vec::new());
    }
    let mut params = geometry;
    params.extend(applied.iter().cloned());
    let scope = program
        .instantiate(macro_id, &params)
        .map_err(wrap_elaboration)?
        .scope;
    applied
        .iter()
        .map(|(name, _)| Ok((name.clone(), scope.evaluate(name)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(values: &[(String, ParamValue)], name: &str) -> f64 {
        match values.iter().find(|(k, _)| k == name).map(|(_, v)| v) {
            Some(ParamValue::Num(x)) => *x,
            other => panic!("{name}: {other:?}"),
        }
    }

    /// `virtuoso_lde` reproduces what a Virtuoso schematic netlists for core
    /// `nch_mac`/`pch_mac` at L = 30 nm (finger width nm, nf) -> values.
    #[test]
    fn virtuoso_lde_reproduces_netlisted_values() {
        #[rustfmt::skip]
        let cases: [((f64, i64), [f64; 9]); 5] = [
            // sa, sa1, sa2, sa3, sa4, as, ad, ps, pd
            ((500.0, 1), [75e-9, 75e-9, 75e-9, 75e-9, 75e-9, 3.75e-14, 3.75e-14, 1.15e-6, 1.15e-6]),
            ((500.0, 2), [112.742e-9, 93.6047e-9, 112.078e-9, 163.715e-9, 110.059e-9,
                          7.5e-14, 5e-14, 2.3e-6, 1.2e-6]),
            ((250.0, 6), [239.369e-9, 135.441e-9, 227.889e-9, 422.265e-9, 228.196e-9,
                          8.75e-14, 7.5e-14, 2.7e-6, 2.1e-6]),
            ((500.0, 10), [349.754e-9, 161.047e-9, 316.499e-9, 575.493e-9, 331.707e-9,
                           2.75e-13, 2.5e-13, 7.1e-6, 6e-6]),
            ((500.0, 40), [1038.54e-9, 257.328e-9, 718.772e-9, 1056.25e-9, 982.7e-9,
                           1.025e-12, 1e-12, 25.1e-6, 24e-6]),
        ];
        let names = ["sa", "sa1", "sa2", "sa3", "sa4", "as", "ad", "ps", "pd"];
        for ((fw_nm, nf), expected) in cases {
            let got = virtuoso_lde(fw_nm * 1e-9 * nf as f64, 30e-9, nf, 0.9).unwrap();
            for (name, want) in names.iter().zip(expected) {
                let value = num(&got, name);
                assert!(
                    ((value - want) / want).abs() < 1e-5,
                    "({fw_nm}, {nf}) {name}: {value} vs {want}"
                );
            }
            assert_eq!(num(&got, "sb"), num(&got, "sa"));
            assert_eq!(num(&got, "sb3"), num(&got, "sa3"));
            assert!((num(&got, "sd") - 100e-9).abs() < 1e-20);
            assert!(matches!(
                got.iter().find(|(k, _)| k == "sapb").map(|(_, v)| v),
                Some(ParamValue::Str(_))
            ));
        }
    }
}
