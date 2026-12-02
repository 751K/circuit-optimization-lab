//! Structural parser for Spectre model libraries (`library`/`section` files).
//!
//! Ported from the former Python reader, whose behaviour it keeps. Foundry Spectre decks such as Cadence GPDK045 are model
//! libraries made of `section` blocks holding `parameters` statements,
//! `statistics` blocks, `include ... section=` references, `inline subckt`
//! device wrappers and binned `model NAME bsim4 { 1: ... 2: ... }` cards. This
//! module turns that text into plain data and evaluates nothing: every value is
//! kept as its expression string, so a PDK adapter evaluates it in a scope of
//! its choosing with [`crate::ScopeInner`].
//!
//! The former reader's regular expressions (`_ASSIGNMENT`, `_BIN_PREFIX`,
//! `_INSTANCE`, `_SUBCKT`, `_MODEL`, `_INCLUDE`) are reproduced by hand-written
//! scanners with the same greedy/backtracking outcome, including Python's
//! Unicode `\s` / `\w` classes and `re.IGNORECASE` folding (`ı`/`İ` match `i`,
//! `ſ` matches `s`, the Kelvin sign matches `k`).
//!
//! Structural failures raise [`ErrorKind::SpectreModelSyntax`] (the Python
//! `SpectreModelSyntaxError`, a `ValueError` subclass).
//!
//! [`ErrorKind::SpectreModelSyntax`]: crate::ErrorKind::SpectreModelSyntax

use crate::deck::OrderedMap;
use crate::error::{SpiceError, SpiceResult};
use crate::pystr::{
    decode_utf8_ignore, is_space, is_word, py_repr, rstrip, split_whitespace, splitlines, strip,
};

// ---------------------------------------------------------------------------
// Data model (mirrors the Python dataclasses field-for-field).
// ---------------------------------------------------------------------------

/// `ModelBin(index, parameters)`: one bin of a (possibly binned) model card.
#[derive(Debug, Clone)]
pub struct ModelBin {
    pub index: i64,
    pub parameters: OrderedMap<String>,
}

/// `SpectreModel(name, kind, bins)`.
#[derive(Debug, Clone)]
pub struct SpectreModel {
    pub name: String,
    pub kind: String,
    pub bins: Vec<ModelBin>,
}

/// `SpectreInstance(name, nodes, master, parameters)`. A parameter tail that
/// does not split into assignments is kept whole under the key `__raw__`.
#[derive(Debug, Clone)]
pub struct SpectreInstance {
    pub name: String,
    pub nodes: Vec<String>,
    pub master: String,
    pub parameters: OrderedMap<String>,
}

/// `SpectreSubckt(name, ports, inline, parameters, instances, models,
/// includes)`. Include sections keep their source case (unlike the section
/// level, which lower-cases them).
#[derive(Debug, Clone)]
pub struct SpectreSubckt {
    pub name: String,
    pub ports: Vec<String>,
    pub inline: bool,
    pub parameters: OrderedMap<String>,
    pub instances: Vec<SpectreInstance>,
    pub models: Vec<SpectreModel>,
    pub includes: Vec<(String, Option<String>)>,
}

/// `SpectreStatistics(process, mismatch)`: `vary` statements, `{name: rest}`.
#[derive(Debug, Clone, Default)]
pub struct SpectreStatistics {
    pub process: OrderedMap<String>,
    pub mismatch: OrderedMap<String>,
}

/// One entry of `SpectreSection.order`: the reference's `("parameters",
/// assignments)` / `("include", (path, section))` tuples.
#[derive(Debug, Clone)]
pub enum SpectreOrderEntry {
    Parameters(OrderedMap<String>),
    Include(String, Option<String>),
}

/// `SpectreSection`: everything one `section` (or the top level, named `""`)
/// declares. `subckts` keys are lower-cased (last definition wins, first
/// position kept); `models` keys are lower-cased (first definition wins,
/// `dict.setdefault`).
#[derive(Debug, Clone)]
pub struct SpectreSection {
    pub name: String,
    pub parameters: OrderedMap<String>,
    pub includes: Vec<(String, Option<String>)>,
    pub subckts: OrderedMap<SpectreSubckt>,
    pub models: OrderedMap<SpectreModel>,
    pub statistics: Vec<SpectreStatistics>,
    pub other: Vec<String>,
    pub order: Vec<SpectreOrderEntry>,
}

impl SpectreSection {
    fn new(name: String) -> Self {
        Self {
            name,
            parameters: OrderedMap::new(),
            includes: Vec::new(),
            subckts: OrderedMap::new(),
            models: OrderedMap::new(),
            statistics: Vec::new(),
            other: Vec::new(),
            order: Vec::new(),
        }
    }
}

/// `SpectreModelLibrary(path, sections)`; the top level is the section `""`.
#[derive(Debug, Clone)]
pub struct SpectreModelLibrary {
    pub path: String,
    pub sections: OrderedMap<SpectreSection>,
}

impl SpectreModelLibrary {
    /// `section(name)`: case-insensitive lookup. The error string is the
    /// reference's `KeyError` message.
    pub fn section(&self, name: &str) -> Result<&SpectreSection, String> {
        self.sections.get(&name.to_lowercase()).ok_or_else(|| {
            let base = self.path.rsplit('/').next().unwrap_or(&self.path);
            format!("{base} has no section {}", py_repr(name))
        })
    }
}

fn syntax(message: String) -> SpiceError {
    SpiceError::spectre_model_syntax(message)
}

// ---------------------------------------------------------------------------
// Character classes and IGNORECASE folding.
// ---------------------------------------------------------------------------

/// `[A-Za-z_]` without `re.IGNORECASE`.
fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

/// `[A-Za-z_]` under `re.IGNORECASE`: the ASCII letters also match the four
/// non-ASCII characters that case-fold onto them.
fn is_ident_start_ci(c: char) -> bool {
    is_ident_start(c) || matches!(c, '\u{130}' | '\u{131}' | '\u{17f}' | '\u{212a}')
}

/// `[\w.$]`.
fn is_name_rest(c: char) -> bool {
    is_word(c) || c == '.' || c == '$'
}

/// One literal ASCII letter under `re.IGNORECASE`.
fn ci_eq(c: char, expected: char) -> bool {
    if c.to_ascii_lowercase() == expected {
        return true;
    }
    match expected {
        'i' => matches!(c, '\u{130}' | '\u{131}'),
        's' => c == '\u{17f}',
        'k' => c == '\u{212a}',
        _ => false,
    }
}

/// Match `word` case-insensitively at `chars[at..]`; returns the end index.
fn ci_literal(chars: &[char], at: usize, word: &str) -> Option<usize> {
    let mut index = at;
    for expected in word.chars() {
        if index >= chars.len() || !ci_eq(chars[index], expected) {
            return None;
        }
        index += 1;
    }
    Some(index)
}

fn skip_space(chars: &[char], mut index: usize) -> usize {
    while index < chars.len() && is_space(chars[index]) {
        index += 1;
    }
    index
}

/// `\s+`: at least one whitespace character.
fn skip_space1(chars: &[char], index: usize) -> Option<usize> {
    let end = skip_space(chars, index);
    (end > index).then_some(end)
}

/// `<start>[\w.$]*` (greedy) with the given start class; returns the end.
fn ident(chars: &[char], at: usize, start: fn(char) -> bool) -> Option<usize> {
    if at >= chars.len() || !start(chars[at]) {
        return None;
    }
    let mut end = at + 1;
    while end < chars.len() && is_name_rest(chars[end]) {
        end += 1;
    }
    Some(end)
}

fn collect(chars: &[char], from: usize, to: usize) -> String {
    chars[from..to].iter().collect()
}

// ---------------------------------------------------------------------------
// `split_assignments`.
// ---------------------------------------------------------------------------

/// `_ASSIGNMENT = ([A-Za-z_][A-Za-z0-9_.$]*)\s*=(?!=)` tried at `at`;
/// returns `(match_end, name)`.
fn assignment_at(chars: &[char], at: usize) -> Option<(usize, String)> {
    if !is_ident_start(chars[at]) {
        return None;
    }
    let mut end = at + 1;
    while end < chars.len()
        && (chars[end].is_ascii_alphanumeric() || matches!(chars[end], '_' | '.' | '$'))
    {
        end += 1;
    }
    let equals = skip_space(chars, end);
    if equals < chars.len()
        && chars[equals] == '='
        && !(equals + 1 < chars.len() && chars[equals + 1] == '=')
    {
        Some((equals + 1, collect(chars, at, end)))
    } else {
        None
    }
}

/// Port of `split_assignments`: split `a=1 b = c+d e=f(x)` into an ordered
/// `{name: expression}`. The start of each `name=` marks the end of the
/// previous expression.
pub fn split_spectre_assignments(text: &str) -> SpiceResult<OrderedMap<String>> {
    let chars: Vec<char> = text.chars().collect();
    // `_ASSIGNMENT.finditer(text)`: (start, end, name).
    let mut matches: Vec<(usize, usize, String)> = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if let Some((end, name)) = assignment_at(&chars, index) {
            matches.push((index, end, name));
            index = end;
        } else {
            index += 1;
        }
    }
    if matches.is_empty() && !strip(text).is_empty() {
        return Err(syntax(format!(
            "expected name=value assignments: {}",
            py_repr(text)
        )));
    }
    if let Some((first, _, _)) = matches.first() {
        let prefix = collect(&chars, 0, *first);
        if !strip(&prefix).is_empty() {
            return Err(syntax(format!(
                "unexpected text before assignment: {}",
                py_repr(&prefix)
            )));
        }
    }
    let mut result = OrderedMap::new();
    for (position, (_, end, name)) in matches.iter().enumerate() {
        let stop = matches
            .get(position + 1)
            .map_or(chars.len(), |(start, _, _)| *start);
        let raw = collect(&chars, *end, stop);
        let expression = strip(&raw);
        if expression.is_empty() {
            return Err(syntax(format!(
                "empty expression for {} in {}",
                py_repr(name),
                py_repr(text)
            )));
        }
        result.insert(name.clone(), expression.to_string());
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Statement regexes.
// ---------------------------------------------------------------------------

/// `_BIN_PREFIX = ^(\d+)\s*:\s*(.*)$` -> `(index digits, rest)`.
///
/// `\d` is taken as ASCII digits; CPython's Unicode `\d` (any `Nd` digit, fed
/// to `int()`) is not reproduced for non-ASCII digits.
fn match_bin_prefix(text: &str) -> Option<(String, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut end = 0;
    while end < chars.len() && chars[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 {
        return None;
    }
    let colon = skip_space(&chars, end);
    if colon >= chars.len() || chars[colon] != ':' {
        return None;
    }
    let rest = skip_space(&chars, colon + 1);
    Some((collect(&chars, 0, end), collect(&chars, rest, chars.len())))
}

/// `_INSTANCE = ^([A-Za-z_][\w.$]*)\s*\(([^)]*)\)\s*([A-Za-z_][\w.$]*)\s*(.*)$`
/// -> `(name, nodes, master, rest)`.
fn match_instance(line: &str) -> Option<(String, String, String, String)> {
    let chars: Vec<char> = line.chars().collect();
    let name_end = ident(&chars, 0, is_ident_start)?;
    let open = skip_space(&chars, name_end);
    if open >= chars.len() || chars[open] != '(' {
        return None;
    }
    let close = (open + 1..chars.len()).find(|&i| chars[i] == ')')?;
    let master_start = skip_space(&chars, close + 1);
    let master_end = ident(&chars, master_start, is_ident_start)?;
    let rest = skip_space(&chars, master_end);
    Some((
        collect(&chars, 0, name_end),
        collect(&chars, open + 1, close),
        collect(&chars, master_start, master_end),
        collect(&chars, rest, chars.len()),
    ))
}

/// `_SUBCKT = ^(inline\s+)?subckt\s+([A-Za-z_][\w.$]*)\s*\(?([^)]*)\)?\s*$`
/// (IGNORECASE) -> `(inline, name, ports)`.
fn match_subckt(line: &str) -> Option<(bool, String, String)> {
    let chars: Vec<char> = line.chars().collect();
    // `(inline\s+)?`: when the group matches, the alternative without it would
    // need `subckt` at column 0, which an `inline` prefix rules out.
    let (inline, at) = match ci_literal(&chars, 0, "inline").and_then(|e| skip_space1(&chars, e)) {
        Some(end) => (true, end),
        None => (false, 0),
    };
    let after_keyword = ci_literal(&chars, at, "subckt")?;
    let name_start = skip_space1(&chars, after_keyword)?;
    let name_end = ident(&chars, name_start, is_ident_start_ci)?;
    let mut ports_start = skip_space(&chars, name_end);
    if ports_start < chars.len() && chars[ports_start] == '(' {
        ports_start += 1;
    }
    let ports_end = (ports_start..chars.len())
        .find(|&i| chars[i] == ')')
        .unwrap_or(chars.len());
    if ports_end < chars.len() && skip_space(&chars, ports_end + 1) != chars.len() {
        return None;
    }
    Some((
        inline,
        collect(&chars, name_start, name_end),
        collect(&chars, ports_start, ports_end),
    ))
}

/// `_MODEL = ^model\s+([A-Za-z_][\w.$]*)\s+([A-Za-z_][\w]*)\s*(\{)?\s*(.*)$`
/// (IGNORECASE) -> `(name, kind, brace, rest)`.
fn match_model(line: &str) -> Option<(String, String, bool, String)> {
    let chars: Vec<char> = line.chars().collect();
    let after_keyword = ci_literal(&chars, 0, "model")?;
    let name_start = skip_space1(&chars, after_keyword)?;
    let name_end = ident(&chars, name_start, is_ident_start_ci)?;
    let kind_start = skip_space1(&chars, name_end)?;
    if kind_start >= chars.len() || !is_ident_start_ci(chars[kind_start]) {
        return None;
    }
    let mut kind_end = kind_start + 1;
    while kind_end < chars.len() && is_word(chars[kind_end]) {
        kind_end += 1;
    }
    let mut rest = skip_space(&chars, kind_end);
    let brace = rest < chars.len() && chars[rest] == '{';
    if brace {
        rest = skip_space(&chars, rest + 1);
    }
    Some((
        collect(&chars, name_start, name_end),
        collect(&chars, kind_start, kind_end),
        brace,
        collect(&chars, rest, chars.len()),
    ))
}

/// `_INCLUDE = ^include\s+"([^"]+)"(?:\s+section\s*=\s*([A-Za-z_][\w.$]*))?\s*$`
/// (IGNORECASE) -> `(path, section)`.
fn match_include(line: &str) -> Option<(String, Option<String>)> {
    let chars: Vec<char> = line.chars().collect();
    let after_keyword = ci_literal(&chars, 0, "include")?;
    let open = skip_space1(&chars, after_keyword)?;
    if open >= chars.len() || chars[open] != '"' {
        return None;
    }
    let close = (open + 1..chars.len()).find(|&i| chars[i] == '"')?;
    if close == open + 1 {
        return None;
    }
    let path = collect(&chars, open + 1, close);
    let tail = close + 1;
    let section = (|| {
        let keyword = skip_space1(&chars, tail)?;
        let after = ci_literal(&chars, keyword, "section")?;
        let equals = skip_space(&chars, after);
        if equals >= chars.len() || chars[equals] != '=' {
            return None;
        }
        let name_start = skip_space(&chars, equals + 1);
        let name_end = ident(&chars, name_start, is_ident_start_ci)?;
        (skip_space(&chars, name_end) == chars.len()).then(|| collect(&chars, name_start, name_end))
    })();
    if section.is_some() {
        return Some((path, section));
    }
    (skip_space(&chars, tail) == chars.len()).then_some((path, None))
}

// ---------------------------------------------------------------------------
// Logical lines and block parsers.
// ---------------------------------------------------------------------------

/// Port of `_logical_lines`: strip `//` comments, drop blank and `*` comment
/// lines, join `+` continuation lines.
fn logical_lines(text: &str) -> SpiceResult<Vec<String>> {
    let mut lines: Vec<String> = Vec::new();
    for raw in splitlines(text) {
        let line = rstrip(raw.split("//").next().unwrap_or(""));
        let stripped = strip(line);
        if stripped.is_empty() || stripped.starts_with('*') {
            continue;
        }
        if let Some(rest) = stripped.strip_prefix('+') {
            let Some(last) = lines.last_mut() else {
                return Err(syntax("continuation line before any statement".to_string()));
            };
            last.push(' ');
            last.push_str(strip(rest));
            continue;
        }
        lines.push(stripped.to_string());
    }
    Ok(lines)
}

/// Port of `_parse_statistics`: consume a `statistics { process {...}
/// mismatch {...} }` block starting at `start`.
fn parse_statistics(lines: &[String], start: usize) -> SpiceResult<(SpectreStatistics, usize)> {
    #[derive(Clone, Copy, PartialEq)]
    enum Block {
        Process,
        Mismatch,
    }
    let mut depth: i64 = 0;
    let mut block: Option<Block> = None;
    let mut stats = SpectreStatistics::default();
    let mut index = start;
    while index < lines.len() {
        let line = &lines[index];
        let lower = line.to_lowercase();
        if lower.starts_with("process") {
            block = Some(Block::Process);
        } else if lower.starts_with("mismatch") {
            block = Some(Block::Mismatch);
        } else if lower.starts_with("vary") {
            let words = split_whitespace(line);
            let Some(current) = block.filter(|_| words.len() >= 2) else {
                return Err(syntax(format!("bad vary statement: {}", py_repr(line))));
            };
            let target = if current == Block::Process {
                &mut stats.process
            } else {
                &mut stats.mismatch
            };
            target.insert(words[1].to_string(), words[2..].join(" "));
        }
        depth += line.matches('{').count() as i64 - line.matches('}').count() as i64;
        index += 1;
        if depth <= 0 {
            return Ok((stats, index));
        }
    }
    Err(syntax("unterminated statistics block".to_string()))
}

/// The `consume` closure of `_parse_model`.
fn consume_model_text(text: &str, bins: &mut Vec<ModelBin>) -> SpiceResult<()> {
    let mut text = strip(text).to_string();
    if text.is_empty() {
        return Ok(());
    }
    if let Some((digits, rest)) = match_bin_prefix(&text) {
        let index = digits
            .parse::<i64>()
            .map_err(|_| syntax(format!("bin index out of range: {}", py_repr(&digits))))?;
        bins.push(ModelBin {
            index,
            parameters: OrderedMap::new(),
        });
        text = rest;
    }
    if bins.is_empty() {
        bins.push(ModelBin {
            index: 0,
            parameters: OrderedMap::new(),
        });
    }
    let parsed = split_spectre_assignments(&text)?;
    let current = bins.last_mut().expect("a bin was just ensured");
    for (name, expression) in parsed.iter() {
        current.parameters.insert(name.clone(), expression.clone());
    }
    Ok(())
}

/// Port of `_parse_model`: a single-line or brace-delimited (binned) model.
fn parse_model(lines: &[String], start: usize) -> SpiceResult<(SpectreModel, usize)> {
    let Some((name, kind, brace, rest)) = match_model(&lines[start]) else {
        // The reference crashes here (`None.groups()`, an AttributeError).
        return Err(syntax(format!(
            "malformed model statement: {}",
            py_repr(&lines[start])
        )));
    };
    if !brace {
        let parameters = split_spectre_assignments(&rest)?;
        let model = SpectreModel {
            name,
            kind,
            bins: vec![ModelBin {
                index: 0,
                parameters,
            }],
        };
        return Ok((model, start + 1));
    }
    let mut bins: Vec<ModelBin> = Vec::new();
    let mut index = start + 1;
    consume_model_text(strip(&rest), &mut bins)?;
    while index < lines.len() {
        let line = &lines[index];
        index += 1;
        if let Some(tail) = line.strip_prefix('}') {
            consume_model_text(tail, &mut bins)?;
            return Ok((SpectreModel { name, kind, bins }, index));
        }
        if let Some((head, tail)) = line.split_once('}') {
            consume_model_text(head, &mut bins)?;
            if !strip(tail).is_empty() {
                return Err(syntax(format!("text after model brace: {}", py_repr(tail))));
            }
            return Ok((SpectreModel { name, kind, bins }, index));
        }
        consume_model_text(line, &mut bins)?;
    }
    Err(syntax(format!("unterminated model {}", py_repr(&name))))
}

/// `line[len(keyword):]` — slice off a keyword by character count.
fn after_chars(line: &str, count: usize) -> &str {
    match line.char_indices().nth(count) {
        Some((offset, _)) => &line[offset..],
        None => "",
    }
}

/// Port of `_parse_subckt`.
fn parse_subckt(lines: &[String], start: usize) -> SpiceResult<(SpectreSubckt, usize)> {
    let Some((inline, name, ports)) = match_subckt(&lines[start]) else {
        // The reference crashes here (`None.groups()`, an AttributeError).
        return Err(syntax(format!(
            "malformed subckt statement: {}",
            py_repr(&lines[start])
        )));
    };
    let mut subckt = SpectreSubckt {
        ports: split_whitespace(&ports)
            .into_iter()
            .map(String::from)
            .collect(),
        name,
        inline,
        parameters: OrderedMap::new(),
        instances: Vec::new(),
        models: Vec::new(),
        includes: Vec::new(),
    };
    let mut index = start + 1;
    while index < lines.len() {
        let line = &lines[index];
        let lower = line.to_lowercase();
        if lower.starts_with("ends") {
            return Ok((subckt, index + 1));
        }
        if lower.starts_with("parameters") {
            let parsed = split_spectre_assignments(after_chars(line, "parameters".len()))?;
            for (key, value) in parsed.iter() {
                subckt.parameters.insert(key.clone(), value.clone());
            }
            index += 1;
        } else if lower.starts_with("model ") {
            let (model, next) = parse_model(lines, index)?;
            subckt.models.push(model);
            index = next;
        } else if lower.starts_with("include") {
            let Some(include) = match_include(line) else {
                return Err(syntax(format!("bad include: {}", py_repr(line))));
            };
            subckt.includes.push(include);
            index += 1;
        } else {
            let Some((inst_name, nodes, master, rest)) = match_instance(line) else {
                return Err(syntax(format!(
                    "unrecognised statement in subckt {}: {}",
                    py_repr(&subckt.name),
                    py_repr(line)
                )));
            };
            let parameters = split_spectre_assignments(&rest).unwrap_or_else(|_| {
                let mut raw = OrderedMap::new();
                raw.insert("__raw__".to_string(), rest.clone());
                raw
            });
            subckt.instances.push(SpectreInstance {
                name: inst_name,
                nodes: split_whitespace(&nodes)
                    .into_iter()
                    .map(String::from)
                    .collect(),
                master,
                parameters,
            });
            index += 1;
        }
    }
    Err(syntax(format!(
        "unterminated subckt {}",
        py_repr(&subckt.name)
    )))
}

/// The section statements currently land in (`current` in the reference).
fn current_section<'a>(
    sections: &'a mut OrderedMap<SpectreSection>,
    current: &str,
) -> &'a mut SpectreSection {
    sections
        .get_mut(current)
        .expect("the current section is always registered")
}

/// Port of `parse_spectre_model_library_text`.
pub fn parse_spectre_model_library_text(
    text: &str,
    path: &str,
) -> SpiceResult<SpectreModelLibrary> {
    let lines = logical_lines(text)?;
    let mut sections: OrderedMap<SpectreSection> = OrderedMap::new();
    sections.insert(String::new(), SpectreSection::new(String::new()));
    let mut current = String::new();
    let mut index = 0;
    while index < lines.len() {
        let line = &lines[index];
        let lower = line.to_lowercase();
        let head = split_whitespace(&lower)[0].to_string();
        match head.as_str() {
            "simulator" | "library" | "endlibrary" => index += 1,
            "section" => {
                let Some(raw_name) = split_whitespace(line).get(1).copied() else {
                    // The reference crashes here (an IndexError).
                    return Err(syntax(format!(
                        "section statement without a name: {}",
                        py_repr(line)
                    )));
                };
                let name = raw_name.to_lowercase();
                if sections.contains(&name) {
                    return Err(syntax(format!("duplicate section {}", py_repr(&name))));
                }
                sections.insert(name.clone(), SpectreSection::new(name.clone()));
                current = name;
                index += 1;
            }
            "endsection" => {
                current = String::new();
                index += 1;
            }
            "parameters" => {
                let section = current_section(&mut sections, &current);
                let assignments = split_spectre_assignments(after_chars(line, "parameters".len()))?;
                for (key, value) in assignments.iter() {
                    section.parameters.insert(key.clone(), value.clone());
                }
                section
                    .order
                    .push(SpectreOrderEntry::Parameters(assignments));
                index += 1;
            }
            _ if head.starts_with("statistics") => {
                let section = current_section(&mut sections, &current);
                let (stats, next) = parse_statistics(&lines, index)?;
                section.statistics.push(stats);
                index = next;
            }
            "include" => {
                let section = current_section(&mut sections, &current);
                let Some((file, included)) = match_include(line) else {
                    return Err(syntax(format!("bad include: {}", py_repr(line))));
                };
                let included = included.map(|s| s.to_lowercase());
                section.includes.push((file.clone(), included.clone()));
                section
                    .order
                    .push(SpectreOrderEntry::Include(file, included));
                index += 1;
            }
            "subckt" | "inline" => {
                let section = current_section(&mut sections, &current);
                let (subckt, next) = parse_subckt(&lines, index)?;
                section.subckts.insert(subckt.name.to_lowercase(), subckt);
                index = next;
            }
            "model" => {
                let section = current_section(&mut sections, &current);
                let (model, next) = parse_model(&lines, index)?;
                let key = model.name.to_lowercase();
                if !section.models.contains(&key) {
                    section.models.insert(key, model);
                }
                index = next;
            }
            _ => {
                current_section(&mut sections, &current)
                    .other
                    .push(line.clone());
                index += 1;
            }
        }
    }
    Ok(SpectreModelLibrary {
        path: path.to_string(),
        sections,
    })
}

/// Port of `parse_spectre_model_library`: read `path` as UTF-8 with
/// `errors="ignore"` (ill-formed bytes are dropped) and parse it. A read
/// failure raises [`crate::ErrorKind::Io`] (the reference's `OSError`).
pub fn parse_spectre_model_library(path: &str) -> SpiceResult<SpectreModelLibrary> {
    let bytes = std::fs::read(path).map_err(|e| SpiceError::io(format!("{path}: {e}")))?;
    parse_spectre_model_library_text(&decode_utf8_ignore(&bytes), path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(map: &OrderedMap<String>) -> Vec<(String, String)> {
        map.iter().cloned().collect()
    }

    #[test]
    fn split_assignments_boundaries() {
        let parsed = split_spectre_assignments("a=1 b = c+d e=f(x) g==h k=2").unwrap();
        assert_eq!(
            pairs(&parsed),
            vec![
                ("a".into(), "1".into()),
                ("b".into(), "c+d".into()),
                ("e".into(), "f(x) g==h".into()),
                ("k".into(), "2".into()),
            ]
        );
        assert!(split_spectre_assignments("   ").unwrap().is_empty());
        let err = split_spectre_assignments("junk").unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::SpectreModelSyntax);
        assert_eq!(err.message, "expected name=value assignments: 'junk'");
        assert!(split_spectre_assignments("x a=1").is_err());
        assert!(split_spectre_assignments("a= b=1").is_err());
        // Mid-identifier matches, as `finditer` scans every offset.
        let parsed = split_spectre_assignments("1a=2").unwrap_err();
        assert!(parsed.message.starts_with("unexpected text before"));
    }

    #[test]
    fn regex_ports() {
        assert_eq!(
            match_subckt("inline subckt Foo (d g s b)"),
            Some((true, "Foo".into(), "d g s b".into()))
        );
        assert_eq!(
            match_subckt("SUBCKT foo d g"),
            Some((false, "foo".into(), "d g".into()))
        );
        assert_eq!(match_subckt("subckt foo (a) b"), None);
        assert_eq!(
            match_subckt("subckt foo-bar (a)"),
            Some((false, "foo".into(), "-bar (a".into()))
        );
        assert_eq!(
            match_model("model n1 bsim4 { 1: a=1"),
            Some(("n1".into(), "bsim4".into(), true, "1: a=1".into()))
        );
        assert_eq!(match_model("model n1"), None);
        assert_eq!(
            match_include("include \"x.scs\" Section = TT"),
            Some(("x.scs".into(), Some("TT".into())))
        );
        assert_eq!(
            match_include("include \"x.scs\"  "),
            Some(("x.scs".into(), None))
        );
        assert_eq!(match_include("include \"x.scs\" junk"), None);
        assert_eq!(match_include("include \"\""), None);
        assert_eq!(
            match_instance("r1 (a b) res r=1"),
            Some(("r1".into(), "a b".into(), "res".into(), "r=1".into()))
        );
        assert_eq!(
            match_bin_prefix("12 : a=1"),
            Some(("12".into(), "a=1".into()))
        );
    }

    #[test]
    fn parses_a_small_library() {
        let text = "\
simulator lang=spectre // comment
library lib
section TT
parameters a=1 b=a*2
+ c=3
statistics {
  process {
    vary a dist=gauss std=0.1
  }
  mismatch {
    vary m1 dist=gauss std=1
  }
}
include \"x.scs\" section=FF
inline subckt NCH (d g s b)
  parameters w=1u l=1u
  include \"y.scs\" section=Cap
  main (d g s b) nch_mod w=w l=l
  odd (d) foo !bad
  model nch_mod bsim4 {
    1: lmin=0 lmax=1
       vth0=0.3
    2: lmin=1 lmax=2 }
ends NCH
model R1 resistor r=1
model r1 resistor r=2
analysisX tran stop=1
endsection TT
endlibrary
";
        let lib = parse_spectre_model_library_text(text, "<t>").unwrap();
        assert_eq!(
            lib.sections.keys().cloned().collect::<Vec<_>>(),
            vec!["", "tt"]
        );
        let tt = lib.section("TT").unwrap();
        assert_eq!(pairs(&tt.parameters).len(), 3);
        assert_eq!(tt.order.len(), 2);
        assert_eq!(tt.includes, vec![("x.scs".into(), Some("ff".into()))]);
        assert_eq!(
            tt.statistics[0].process.get("a").unwrap(),
            "dist=gauss std=0.1"
        );
        let sub = tt.subckts.get("nch").unwrap();
        assert!(sub.inline);
        assert_eq!(sub.includes, vec![("y.scs".into(), Some("Cap".into()))]);
        assert_eq!(sub.instances[1].parameters.get("__raw__").unwrap(), "!bad");
        assert_eq!(sub.models[0].bins.len(), 2);
        assert_eq!(sub.models[0].bins[0].parameters.len(), 3);
        assert_eq!(tt.models.len(), 1);
        assert_eq!(
            tt.models.get("r1").unwrap().bins[0]
                .parameters
                .get("r")
                .unwrap(),
            "1"
        );
        assert_eq!(tt.other, vec!["analysisX tran stop=1".to_string()]);
        assert!(lib.section("missing").is_err());
    }

    #[test]
    fn error_paths() {
        for text in [
            "+ a=1",
            "section a\nsection A",
            "statistics {\n vary x\n",
            "model m bsim4 {\n a=1\n",
            "model m bsim4 {\n a=1 } junk",
            "subckt s (a)\n r1 (a) res\n",
            "subckt s (a)\n 1bad\nends",
            "include junk",
            "statistics {\nvary a b\n}",
        ] {
            let err = parse_spectre_model_library_text(text, "<t>").unwrap_err();
            assert_eq!(err.kind, crate::ErrorKind::SpectreModelSyntax, "{text}");
        }
    }
}
