//! GPDK045 resistors and MIM capacitor expanded into linear R/C networks
//! (ported from the former Python passive expander; behaviour guarded by the
//! digest baseline).
//!
//! Each passive is a Spectre subckt of `bsource`/`resistor` elements,
//! capacitors (optionally a `capacitor`-kind model with `tnom`/`tc1`/`tc2`) and
//! series inductors. One instance is evaluated at zero bias (every `v(a,b)` is
//! replaced by `0`), inductors are shorted by a union-find over the subckt
//! nodes (a port stays the representative), and `mult` divides resistors and
//! multiplies capacitors.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use co_spice::{ScopeInner, SpectreModelLibrary, SpectreOrderEntry, parse_spectre_model_library};

use crate::gpdk045::{basename, key_error, normalize_corner};
use crate::pyfmt::{py_float, py_repr, py_str_list, py_str_tuple};
use crate::{CompiledPdk, FileKey, PdkError, PdkResult, abspath, file_key};

const TOP_FILE: &str = "gpdk045.scs";
/// `_FILES`, in order.
const FILES: [(&str, &str); 2] = [
    ("resistor", "gpdk045_resistor.scs"),
    ("mimcap", "gpdk045_mimcap.scs"),
];
/// Diffusion / n-well resistors (junction diodes to the body; not expanded).
const DIODE_RESISTORS: [&str; 6] = [
    "g45rnws", "g45rnwo", "g45rsnd", "g45rspd", "g45rnsnd", "g45rnspd",
];

/// `_CELL_TO_SUBCKT` (Virtuoso cell -> model subckt), including the `_2`
/// two-pin symbols of the non-metal resistors.
fn cell_to_subckt() -> Vec<(String, String)> {
    let mut table: Vec<(String, String)> = [
        ("resnwsti", "g45rnws"),
        ("resnwoxide", "g45rnwo"),
        ("ressndiff", "g45rsnd"),
        ("resspdiff", "g45rspd"),
        ("ressnpoly", "g45rsnp"),
        ("ressppoly", "g45rspp"),
        ("resnsndiff", "g45rnsnd"),
        ("resnspdiff", "g45rnspd"),
        ("resnsnpoly", "g45rnsnp"),
        ("resnsppoly", "g45rnspp"),
    ]
    .iter()
    .map(|(c, s)| (c.to_string(), s.to_string()))
    .collect();
    for i in 1..=11 {
        table.push((format!("resm{i}"), format!("g45rm{i}")));
    }
    table.push(("mimcap".into(), "g45cmim".into()));
    let twins: Vec<(String, String)> = table
        .iter()
        .filter(|(cell, _)| cell.starts_with("res") && !cell.starts_with("resm"))
        .map(|(cell, subckt)| (format!("{cell}_2"), subckt.clone()))
        .collect();
    table.extend(twins);
    table
}

/// `PASSIVE_MODELS`: every expandable cell name, sorted.
pub fn passive_models() -> Vec<String> {
    let mut names: Vec<String> = cell_to_subckt()
        .into_iter()
        .filter(|(_, subckt)| !DIODE_RESISTORS.contains(&subckt.as_str()))
        .map(|(cell, _)| cell)
        .collect();
    names.sort();
    names
}

/// `normalize_passive`: `(cell_or_subckt_name, subckt)`.
pub fn normalize_passive(model: &str) -> PdkResult<(String, String)> {
    let key = model.trim().to_lowercase();
    let table = cell_to_subckt();
    let subckt = table
        .iter()
        .find(|(cell, _)| *cell == key)
        .map(|(_, s)| s.clone())
        .or_else(|| table.iter().any(|(_, s)| *s == key).then(|| key.clone()));
    if let Some(subckt) = &subckt
        && DIODE_RESISTORS.contains(&subckt.as_str())
    {
        return Err(PdkError::model(format!(
            "GPDK045 passive {} ({subckt}) contains junction diodes to the body, \
             which this adapter does not model; use a poly or metal resistor",
            py_repr(model)
        )));
    }
    match subckt {
        Some(subckt) => Ok((key, subckt)),
        None => Err(PdkError::model(format!(
            "unknown GPDK045 passive {}; expected one of {}",
            py_repr(model),
            py_str_tuple(&passive_models())
        ))),
    }
}

/// One expanded passive instance (`ExpandedPassive`). Element tuples are
/// `(element name, node a, node b, value)`.
#[derive(Debug, Clone, Default)]
pub struct ExpandedPassive {
    pub model: String,
    pub subckt: String,
    pub internal_nodes: Vec<String>,
    pub resistors: Vec<(String, String, String, f64)>,
    pub capacitors: Vec<(String, String, String, f64)>,
}

type ScopeKey = (String, u64, Vec<(String, u64)>);
/// corner -> [(deck key, [sections])].
type CornerIncludes = Vec<(String, Vec<(&'static str, Vec<String>)>)>;

/// The parsed passive decks.
pub struct PassiveLibrary {
    /// `(file key, deck)` in `_FILES` order.
    decks: Vec<(&'static str, SpectreModelLibrary)>,
    /// corner -> [(file key, [sections])] as the top-level deck wires it.
    corners: CornerIncludes,
    process_variables: Vec<String>,
    mismatch_variables: Vec<String>,
    scopes: Mutex<HashMap<ScopeKey, Arc<ScopeInner>>>,
}

/// Cached passive library keyed on the three files' identities.
pub type PassiveSlot = Option<(Vec<FileKey>, Arc<PassiveLibrary>)>;

/// `(process_variables, mismatch_variables)` of the passive decks, each
/// de-duplicated and sorted (Python exposes them as `frozenset`s).
pub(crate) fn variables(pdk: &CompiledPdk) -> PdkResult<(Vec<String>, Vec<String>)> {
    let library = load(pdk)?;
    let sorted = |names: &[String]| {
        let mut out = names.to_vec();
        out.sort();
        out.dedup();
        out
    };
    Ok((
        sorted(&library.process_variables),
        sorted(&library.mismatch_variables),
    ))
}

/// Load (or reuse) the passive decks for the current file identities.
fn load(pdk: &CompiledPdk) -> PdkResult<Arc<PassiveLibrary>> {
    let root = pdk
        .root()
        .ok_or_else(|| PdkError::model("GPDK045 requires a model directory root"))?;
    let model_dir = abspath(root);
    let mut paths: Vec<(&str, String)> = vec![("top", format!("{model_dir}/{TOP_FILE}"))];
    for (key, name) in FILES {
        paths.push((key, format!("{model_dir}/{name}")));
    }
    let missing: Vec<&String> = paths
        .iter()
        .map(|(_, p)| p)
        .filter(|p| !std::path::Path::new(p).is_file())
        .collect();
    if !missing.is_empty() {
        return Err(PdkError::model(format!(
            "GPDK045 passive model files not found: {}; set GPDK045_MODEL_DIR",
            py_str_list(&missing)
        )));
    }
    let mut keys: Vec<FileKey> = Vec::new();
    for (_, path) in &paths {
        keys.push(file_key(path, || format!("{path}: not found"))?);
    }
    let mut slot = pdk
        .cache()
        .passives
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some((existing, library)) = slot.as_ref()
        && *existing == keys
    {
        return Ok(library.clone());
    }
    let top = parse_spectre_model_library(&paths[0].1)?;
    let mut decks: Vec<(&'static str, SpectreModelLibrary)> = Vec::new();
    for (index, (key, _)) in FILES.iter().enumerate() {
        decks.push((key, parse_spectre_model_library(&paths[index + 1].1)?));
    }
    // `_corner_includes`.
    let mut corners = Vec::new();
    for corner in ["tt", "ff", "ss", "fs", "sf", "mc"] {
        let Some(section) = top.sections.get(corner) else {
            continue;
        };
        let mut per_file: Vec<(&'static str, Vec<String>)> = Vec::new();
        for (filename, included) in &section.includes {
            for (key, name) in FILES {
                let Some(included) = included else { continue };
                if basename(filename) == name && !included.is_empty() {
                    match per_file.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, list)) => list.push(included.clone()),
                        None => per_file.push((key, vec![included.clone()])),
                    }
                }
            }
        }
        corners.push((corner.to_string(), per_file));
    }
    let mut process_variables = Vec::new();
    let mut mismatch_variables = Vec::new();
    for (_, deck) in &decks {
        for section in deck.sections.values() {
            for block in &section.statistics {
                process_variables.extend(block.process.keys().map(|n| n.to_lowercase()));
                mismatch_variables.extend(block.mismatch.keys().map(|n| n.to_lowercase()));
            }
        }
    }
    let library = Arc::new(PassiveLibrary {
        decks,
        corners,
        process_variables,
        mismatch_variables,
        scopes: Mutex::new(HashMap::new()),
    });
    *slot = Some((keys, library.clone()));
    Ok(library)
}

/// `_VOLTAGE_CALL.sub("0", expression)`: replace every `v(...)` call (no
/// nested parentheses; `\bv\s*\(`, case-insensitive) with `0`.
fn zero_voltage_calls(expression: &str) -> String {
    let chars: Vec<char> = expression.chars().collect();
    let is_word = |c: char| c == '_' || c.is_alphanumeric();
    let mut out = String::with_capacity(expression.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if (c == 'v' || c == 'V') && (i == 0 || !is_word(chars[i - 1])) {
            let mut j = i + 1;
            while j < chars.len()
                && (chars[j].is_whitespace() || matches!(chars[j], '\u{1c}'..='\u{1f}'))
            {
                j += 1;
            }
            if j < chars.len() && chars[j] == '(' {
                let mut k = j + 1;
                while k < chars.len() && chars[k] != '(' && chars[k] != ')' {
                    k += 1;
                }
                if k < chars.len() && chars[k] == ')' {
                    out.push('0');
                    i = k + 1;
                    continue;
                }
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

impl PassiveLibrary {
    fn deck(&self, key: &str) -> &SpectreModelLibrary {
        &self
            .decks
            .iter()
            .find(|(k, _)| *k == key)
            .expect("known deck")
            .1
    }

    /// `_load`: define parameters, follow same-deck includes, each section once.
    fn load_section(
        &self,
        deck_key: &'static str,
        scope: &Arc<ScopeInner>,
        section_name: &str,
        seen: &mut Vec<(&'static str, String)>,
    ) -> PdkResult<()> {
        if seen
            .iter()
            .any(|(k, n)| *k == deck_key && n == section_name)
        {
            return Ok(());
        }
        seen.push((deck_key, section_name.to_string()));
        let deck = self.deck(deck_key);
        let section = deck.section(section_name).map_err(key_error)?;
        for entry in &section.order {
            match entry {
                SpectreOrderEntry::Parameters(assignments) => {
                    for (key, expression) in assignments.iter() {
                        scope.define(key, expression);
                    }
                }
                SpectreOrderEntry::Include(filename, included) => {
                    if let Some(included) = included
                        && !included.is_empty()
                        && basename(filename) == basename(&deck.path)
                    {
                        self.load_section(deck_key, scope, included, seen)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// `_scope`: the per-(corner, temperature, process) global scope.
    fn scope(
        &self,
        corner: &str,
        temperature_c: f64,
        process: &[(String, f64)],
    ) -> PdkResult<Arc<ScopeInner>> {
        let key: ScopeKey = (
            corner.to_string(),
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
        let Some((_, per_file)) = self.corners.iter().find(|(c, _)| c == corner) else {
            return Err(PdkError::model(format!(
                "{TOP_FILE} has no section {}",
                py_repr(corner)
            )));
        };
        let scope = ScopeInner::new_root(HashMap::from([("temp".to_string(), temperature_c)]));
        let mut seen: Vec<(&'static str, String)> = Vec::new();
        for (deck_key, sections) in per_file {
            for name in sections {
                self.load_section(deck_key, &scope, name, &mut seen)?;
            }
        }
        for (name, value) in process {
            scope.set_value(name, *value);
        }
        if scopes.len() > 64 {
            scopes.clear();
        }
        scopes.insert(key, scope.clone());
        Ok(scope)
    }

    /// `_subckt`: the passive's subckt (decks in `_FILES` order).
    fn subckt(&self, name: &str) -> PdkResult<&co_spice::SpectreSubckt> {
        for (_, deck) in &self.decks {
            for section in deck.sections.values() {
                if let Some(subckt) = section.subckts.get(name) {
                    return Ok(subckt);
                }
            }
        }
        Err(PdkError::model(format!(
            "GPDK045 deck has no passive subckt {}",
            py_repr(name)
        )))
    }
}

/// `_value`: evaluate at zero bias; failures become `"{label}: {exc}"`.
fn value(scope: &Arc<ScopeInner>, expression: &str, label: &str) -> PdkResult<f64> {
    scope
        .evaluate(&zero_voltage_calls(expression))
        .map_err(|e| PdkError::model(format!("{label}: {}", e.message)))
}

/// One passive expansion request (`expand_passive` arguments).
#[derive(Debug, Clone)]
pub struct PassiveRequest {
    pub model: String,
    pub name: String,
    /// `{"p": net, "n": net, ["body": net]}`, in mapping order.
    pub terminals: Vec<(String, String)>,
    pub width_um: f64,
    pub length_um: f64,
    pub mult: f64,
    pub corner: String,
    pub temperature_c: f64,
    pub process: Vec<(String, f64)>,
    pub mismatch: Vec<(String, f64)>,
}

/// Expand one passive instance.
pub fn expand_passive(pdk: &CompiledPdk, req: &PassiveRequest) -> PdkResult<ExpandedPassive> {
    let lib = load(pdk)?;
    let name = req.name.as_str();
    let (cell, subckt_name) = normalize_passive(&req.model)?;
    let corner = normalize_corner(&req.corner)?;
    let (width_um, length_um) = (req.width_um, req.length_um);
    if width_um <= 0.0 || length_um <= 0.0 || !(width_um.is_finite() && length_um.is_finite()) {
        return Err(PdkError::model(format!("{name}: w and l must be positive")));
    }
    let mult = req.mult;
    if !mult.is_finite() || mult.trunc() != mult || mult < 1.0 {
        return Err(PdkError::model(format!(
            "{name}: mult must be a positive integer"
        )));
    }
    let mut process: Vec<(String, f64)> = req
        .process
        .iter()
        .map(|(k, v)| (k.to_lowercase(), *v))
        .collect();
    process.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let unknown: Vec<&String> = process
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !lib.process_variables.contains(k))
        .collect();
    if !unknown.is_empty() {
        return Err(PdkError::model(format!(
            "{name}: unknown process variables {}",
            py_str_list(&unknown)
        )));
    }
    if !process.is_empty() && corner != "mc" {
        return Err(PdkError::model(format!(
            "{name}: process variables only apply to the 'mc' corner"
        )));
    }
    let mut mismatch: Vec<(String, f64)> = Vec::new();
    for (k, v) in &req.mismatch {
        crate::device::ordered_set(&mut mismatch, k.to_lowercase(), *v);
    }
    let unknown: Vec<&String> = mismatch
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !lib.mismatch_variables.contains(k))
        .collect();
    if !unknown.is_empty() {
        return Err(PdkError::model(format!(
            "{name}: unknown mismatch variables {}",
            py_str_list(&unknown)
        )));
    }

    let subckt = lib.subckt(&subckt_name)?;
    let ports = &subckt.ports;
    let wanted: Vec<&str> = ["p", "n", "body"].into_iter().take(ports.len()).collect();
    let has = |key: &str| req.terminals.iter().any(|(k, _)| k == key);
    let missing: Vec<&str> = wanted.iter().copied().filter(|k| !has(k)).collect();
    if !missing.is_empty() {
        return Err(PdkError::model(format!(
            "{name}: {subckt_name} has ports {}; missing terminal(s) {}",
            py_str_list(ports),
            py_str_list(&missing)
        )));
    }
    let mut extra: Vec<&String> = req
        .terminals
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !wanted.contains(&k.as_str()))
        .collect();
    extra.sort();
    extra.dedup();
    if !extra.is_empty() {
        return Err(PdkError::model(format!(
            "{name}: {subckt_name} has no terminal(s) {}",
            py_str_list(&extra)
        )));
    }
    let port_net: Vec<(String, String)> = ports
        .iter()
        .zip(wanted.iter())
        .map(|(port, key)| {
            let net = req
                .terminals
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
                .expect("terminal present");
            (port.clone(), net)
        })
        .collect();
    let port_of = |node: &str| port_net.iter().find(|(p, _)| p == node).map(|(_, n)| n);

    let global = lib.scope(&corner, req.temperature_c, &process)?;
    let scope = ScopeInner::new_child(global, HashMap::new());
    for (key, expression) in subckt.parameters.iter() {
        scope.define(key, expression);
    }
    scope.set_value("w", width_um * 1e-6);
    scope.set_value("l", length_um * 1e-6);
    scope.set_value("factor", 1.0);
    scope.set_value("mf", 1.0); // multiplicity applied below, uniformly
    scope.set_value("trise", 0.0);
    for (key, v) in &mismatch {
        scope.set_value(key, *v);
    }

    // Union-find over the subckt's nodes so inductors can short them.
    let mut parent: HashMap<String, String> = HashMap::new();
    fn find(parent: &mut HashMap<String, String>, node: &str) -> String {
        parent
            .entry(node.to_string())
            .or_insert_with(|| node.to_string());
        let mut node = node.to_string();
        while parent[&node] != node {
            let grand = parent[&parent[&node]].clone();
            parent.insert(node.clone(), grand.clone());
            node = grand;
        }
        node
    }

    let mut elements: Vec<(char, String, String, String, f64)> = Vec::new();
    for inst in &subckt.instances {
        let master = inst.master.to_lowercase();
        if let Some(raw) = inst.parameters.get("__raw__") {
            return Err(PdkError::model(format!(
                "{subckt_name}.{}: cannot parse {}",
                inst.name,
                py_repr(raw)
            )));
        }
        if inst.nodes.len() != 2 {
            return Err(PdkError::model(format!(
                "{subckt_name}.{}: expected a two-terminal element",
                inst.name
            )));
        }
        let (a, b) = (&inst.nodes[0], &inst.nodes[1]);
        let label = format!("{subckt_name}.{}", inst.name);
        let model = subckt
            .models
            .iter()
            .rev()
            .find(|m| m.name.to_lowercase() == master);
        if master == "inductor" {
            let (mut ra, mut rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                // Keep a port as the representative so terminals keep their net.
                if port_of(&rb).is_some() && port_of(&ra).is_none() {
                    std::mem::swap(&mut ra, &mut rb);
                }
                parent.insert(rb, ra);
            }
            continue;
        }
        let param = |key: &str| {
            inst.parameters
                .get(key)
                .ok_or_else(|| key_error(key.to_string()))
        };
        if master == "bsource" || master == "resistor" {
            let v = value(&scope, param("r")?, &label)?;
            elements.push(('R', inst.name.clone(), a.clone(), b.clone(), v));
        } else if master == "capacitor"
            || model.is_some_and(|m| m.kind.to_lowercase() == "capacitor")
        {
            let mut v = value(&scope, param("c")?, &label)?;
            if let Some(model) = model {
                let card = &model.bins[0].parameters;
                let tnom = match card.get("tnom") {
                    Some(e) => value(&scope, e, &label)?,
                    None => 27.0,
                };
                let dt = req.temperature_c - tnom;
                let tc1 = match card.get("tc1") {
                    Some(e) => value(&scope, e, &label)?,
                    None => 0.0,
                };
                let tc2 = match card.get("tc2") {
                    Some(e) => value(&scope, e, &label)?,
                    None => 0.0,
                };
                v *= 1.0 + tc1 * dt + tc2 * dt * dt;
            }
            elements.push(('C', inst.name.clone(), a.clone(), b.clone(), v));
        } else {
            return Err(PdkError::model(format!(
                "{label}: unsupported element master {}",
                py_repr(&inst.master)
            )));
        }
    }

    let mut out = ExpandedPassive {
        model: cell,
        subckt: subckt_name.clone(),
        ..ExpandedPassive::default()
    };
    for (kind, inst_name, a, b, v) in elements {
        let mut net = |node: &str| {
            let root = find(&mut parent, node);
            port_of(&root)
                .cloned()
                .unwrap_or_else(|| format!("{name}.{root}"))
        };
        let (na, nb) = (net(&a), net(&b));
        if na == nb {
            continue;
        }
        if !(v.is_finite() && v > 0.0) {
            return Err(PdkError::model(format!(
                "{name}: {subckt_name}.{inst_name} evaluated to {}; geometry outside \
                 the model's range?",
                py_float(v)
            )));
        }
        for node in [&na, &nb] {
            if node.starts_with(&format!("{name}.")) && !out.internal_nodes.contains(node) {
                out.internal_nodes.push(node.clone());
            }
        }
        let element_name = format!("{name}.{inst_name}");
        if kind == 'R' {
            out.resistors.push((element_name, na, nb, v / mult));
        } else {
            out.capacitors.push((element_name, na, nb, v * mult));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voltage_calls_become_zero() {
        assert_eq!(zero_voltage_calls("r0*(1+vc1*v(p,n))"), "r0*(1+vc1*0)");
        assert_eq!(zero_voltage_calls("V (a, b)+abv(x)"), "0+abv(x)");
        assert_eq!(zero_voltage_calls("v(f(x))"), "v(f(x))");
    }

    #[test]
    fn passive_names() {
        assert_eq!(normalize_passive("resnsppoly").unwrap().1, "g45rnspp");
        assert_eq!(normalize_passive("ressnpoly_2").unwrap().1, "g45rsnp");
        assert_eq!(normalize_passive("g45cmim").unwrap().0, "g45cmim");
        assert!(
            normalize_passive("resnwsti")
                .unwrap_err()
                .message
                .contains("junction")
        );
        assert!(!passive_models().contains(&"resnwsti".to_string()));
    }
}
