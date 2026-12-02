//! Escape-aware reader for flat Spectre circuit netlists (`.scs`).
//!
//! Ported from the former Python reader, whose behaviour it keeps. It reads a **circuit** — the instance statements a Cadence
//! `av_extracted` export emits — not a model library (see
//! [`crate::spectre_models`] for those). Scanning is character-by-character
//! with one rule: a backslash makes the next character a literal part of the
//! current token, never syntax, so escaped layout-hierarchy net names such as
//! `I10\|I0\(0\)\|M1` survive intact.
//!
//! The reader stops at syntax: continuations, comments, escapes and statement
//! shapes resolve into a typed statement stream ([`SpectreStatement`]); mapping
//! it onto a CircuitOpt circuit stays in Python
//! (`circuitopt.spice.spectre_import`). Nothing
//! is dropped silently: an unrecognised statement comes back as
//! [`SpectreStatement::Unknown`] carrying its source text.
//!
//! Failures raise [`SpectreSyntaxError`] (the Python `SpectreSyntaxError`, a
//! `ValueError` subclass carrying the 1-based `line`).

use std::fmt;

use crate::deck::OrderedMap;
use crate::pystr::{is_space, py_repr, rstrip, splitlines, strip};

/// `SpectreSyntaxError`: a netlist statement could not be read. Displays as
/// the reference's `str(exc)`, `"line {line}: {message}"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectreSyntaxError {
    pub message: String,
    pub line: usize,
}

impl SpectreSyntaxError {
    fn new(message: impl Into<String>, line: usize) -> Self {
        Self {
            message: message.into(),
            line,
        }
    }
}

impl fmt::Display for SpectreSyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for SpectreSyntaxError {}

/// Result alias for the netlist reader.
pub type SpectreNetlistResult<T> = Result<T, SpectreSyntaxError>;

/// One classified statement — the reference's `Instance | Directive | Include
/// | Global | Language | Unknown` union, field-for-field. Names, terminals and
/// masters are unescaped; parameter values stay raw text (quotes stripped,
/// escapes resolved).
#[derive(Debug, Clone)]
pub enum SpectreStatement {
    /// `name (t1 t2 ...) master p=v ...` — a device.
    Instance {
        name: String,
        terminals: Vec<String>,
        master: String,
        params: OrderedMap<String>,
        line: usize,
    },
    /// A parenthesis-free statement: `simulatorOptions options reltol=1e-3`.
    Directive {
        name: String,
        keyword: String,
        params: OrderedMap<String>,
        line: usize,
    },
    /// `include "path" section=tt_lib` (or `ahdl_include`).
    Include {
        path: String,
        section: Option<String>,
        ahdl: bool,
        line: usize,
    },
    /// `global 0 vdd!` — nodes shared by every scope.
    Global { nodes: Vec<String>, line: usize },
    /// `simulator lang=spectre`.
    Language { lang: String, line: usize },
    /// A statement this reader has no shape for, kept so nothing vanishes.
    Unknown { text: String, line: usize },
}

impl SpectreStatement {
    /// The 1-based first physical line of the statement.
    pub fn line(&self) -> usize {
        match self {
            Self::Instance { line, .. }
            | Self::Directive { line, .. }
            | Self::Include { line, .. }
            | Self::Global { line, .. }
            | Self::Language { line, .. }
            | Self::Unknown { line, .. } => *line,
        }
    }
}

/// `SpectreNetlist(statements, path)`: every statement of one `.scs` file, in
/// source order.
#[derive(Debug, Clone)]
pub struct SpectreNetlist {
    pub statements: Vec<SpectreStatement>,
    pub path: Option<String>,
}

impl SpectreNetlist {
    /// `global_nodes`: distinct `global` nodes in first-seen order.
    pub fn global_nodes(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for statement in &self.statements {
            if let SpectreStatement::Global { nodes, .. } = statement {
                for node in nodes {
                    if !out.contains(node) {
                        out.push(node.clone());
                    }
                }
            }
        }
        out
    }

    /// `masters()`: instance count per master, most common first, ties by name.
    pub fn masters(&self) -> Vec<(String, usize)> {
        let mut counts: OrderedMap<usize> = OrderedMap::new();
        for statement in &self.statements {
            if let SpectreStatement::Instance { master, .. } = statement {
                let next = counts.get(master).copied().unwrap_or(0) + 1;
                counts.insert(master.clone(), next);
            }
        }
        let mut out: Vec<(String, usize)> = counts.iter().cloned().collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// `nodes()`: every distinct instance terminal, in first-seen order.
    pub fn nodes(&self) -> Vec<String> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for statement in &self.statements {
            if let SpectreStatement::Instance { terminals, .. } = statement {
                for terminal in terminals {
                    if seen.insert(terminal.clone()) {
                        out.push(terminal.clone());
                    }
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Lexing.
// ---------------------------------------------------------------------------

/// Port of `unescape`: drop Spectre's backslash escapes (`CONFIG\(1\)` ->
/// `CONFIG(1)`). A trailing lone backslash is kept.
pub fn unescape(token: &str) -> String {
    if !token.contains('\\') {
        return token.to_string();
    }
    let chars: Vec<char> = token.chars().collect();
    let mut out = String::with_capacity(token.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            out.push(chars[i + 1]);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Port of `_strip_comments`: remove `//` and `/* */` comments, honouring
/// escapes and double quotes. Returns the kept text and the block state.
fn strip_comments(line: &str, mut in_block: bool) -> (String, bool) {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(line.len());
    let mut quoted = false;
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if in_block {
            if c == '*' && i + 1 < n && chars[i + 1] == '/' {
                in_block = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if c == '\\' && i + 1 < n {
            out.push(c);
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '"' {
            quoted = !quoted;
            out.push(c);
            i += 1;
            continue;
        }
        if !quoted && c == '/' && i + 1 < n {
            let next = chars[i + 1];
            if next == '/' {
                break;
            }
            if next == '*' {
                in_block = true;
                i += 2;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    (out, in_block)
}

/// Port of `_continues`: the line ends in an unescaped backslash.
fn continues(line: &str) -> bool {
    let trailing = line.chars().rev().take_while(|&c| c == '\\').count();
    trailing % 2 == 1
}

/// Port of `logical_lines`: `(line_number, statement)` with comments and
/// continuations resolved; the number is the 1-based *first* physical line.
pub fn spectre_logical_lines(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut buffer: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut in_block = false;
    let join = |buffer: &[String]| -> String {
        buffer
            .iter()
            .filter(|part| !part.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    };
    for (offset, raw) in splitlines(text).into_iter().enumerate() {
        let number = offset + 1;
        let (stripped, block) = strip_comments(raw, in_block);
        in_block = block;
        if continues(&stripped) {
            let piece = &stripped[..stripped.len() - 1];
            if buffer.is_empty() {
                start = number;
                buffer.push(rstrip(piece).to_string());
            } else {
                buffer.push(strip(piece).to_string());
            }
            continue;
        }
        if !buffer.is_empty() {
            buffer.push(strip(&stripped).to_string());
            let statement = join(&buffer);
            buffer.clear();
            let statement = strip(&statement);
            if !statement.is_empty() {
                out.push((start, statement.to_string()));
            }
            continue;
        }
        let statement = strip(&stripped);
        if !statement.is_empty() {
            out.push((number, statement.to_string()));
        }
    }
    if !buffer.is_empty() {
        let statement = join(&buffer);
        let statement = strip(&statement);
        if !statement.is_empty() {
            out.push((start, statement.to_string()));
        }
    }
    out
}

/// Port of `tokenize`: split one logical line into tokens, treating `\x` as a
/// literal `x`. Unescaped parentheses come back as their own `(`/`)` tokens;
/// a double-quoted run stays in one token. Tokens are returned still escaped.
pub fn spectre_tokenize(line: &str) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == '\\' && i + 1 < n {
            current.push(c);
            current.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '"' {
            let mut j = i + 1;
            while j < n && chars[j] != '"' {
                j += if chars[j] == '\\' { 2 } else { 1 };
            }
            current.extend(&chars[i..(j + 1).min(n)]);
            i = j + 1;
            continue;
        }
        if c == '(' || c == ')' {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            tokens.push(c.to_string());
            i += 1;
            continue;
        }
        if is_space(c) {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            i += 1;
            continue;
        }
        current.push(c);
        i += 1;
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

// ---------------------------------------------------------------------------
// Statement shapes.
// ---------------------------------------------------------------------------

/// `_DIRECTIVE_KEYWORDS`.
const DIRECTIVE_KEYWORDS: &[&str] = &[
    "options",
    "info",
    "statistics",
    "save",
    "shell",
    "check",
    "checklimit",
];

/// Port of `_split_assignment`: split `k=v` at the first *unescaped* `=`.
fn split_assignment(token: &str) -> Option<(String, String)> {
    let chars: Vec<char> = token.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if chars[i] == '=' {
            return Some((chars[..i].iter().collect(), chars[i + 1..].iter().collect()));
        }
        i += 1;
    }
    None
}

/// Port of `_needs_value`: a dangling `k=` whose value is the next token.
fn needs_value(token: &str) -> bool {
    matches!(split_assignment(token), Some((_, value)) if value.is_empty())
}

/// Port of `_merge_assignments`: glue `k = v` and `k= v` back into `k=v`.
fn merge_assignments(tokens: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for token in tokens {
        if let Some(last) = out.last_mut() {
            if needs_value(last) {
                last.push_str(token);
                continue;
            }
            if let Some((key, _)) = split_assignment(token)
                && key.is_empty()
                && split_assignment(last).is_none()
            {
                last.push_str(token);
                continue;
            }
        }
        out.push(token.clone());
    }
    out
}

/// Port of `_parse_params`: `k=v` pairs, tolerating whitespace around `=`; a
/// bare word is kept as a flag with an empty value (`setdefault`).
fn parse_params(tokens: &[String], line: usize) -> SpectreNetlistResult<OrderedMap<String>> {
    let mut params = OrderedMap::new();
    for token in merge_assignments(tokens) {
        let Some((key, value)) = split_assignment(&token) else {
            let flag = unescape(&token);
            if !params.contains(&flag) {
                params.insert(flag, String::new());
            }
            continue;
        };
        if key.is_empty() {
            return Err(SpectreSyntaxError::new("stray '=' in parameter list", line));
        }
        if value.is_empty() {
            return Err(SpectreSyntaxError::new(
                format!("parameter {} has no value", py_repr(&unescape(&key))),
                line,
            ));
        }
        params.insert(unescape(&key), unescape(value.trim_matches('"')));
    }
    Ok(params)
}

/// Port of `_parse_instance`.
fn parse_instance(tokens: &[String], line: usize) -> SpectreNetlistResult<SpectreStatement> {
    let Some(close) = tokens.iter().position(|t| t == ")") else {
        return Err(SpectreSyntaxError::new(
            "instance terminals are not closed",
            line,
        ));
    };
    let terminals: Vec<String> = if close > 2 {
        tokens[2..close].iter().map(|t| unescape(t)).collect()
    } else {
        Vec::new()
    };
    let rest = &tokens[close + 1..];
    let Some(first) = rest.first() else {
        return Err(SpectreSyntaxError::new("instance has no master", line));
    };
    let master = unescape(first);
    if master == "(" || master == ")" {
        return Err(SpectreSyntaxError::new("instance has no master", line));
    }
    Ok(SpectreStatement::Instance {
        name: unescape(&tokens[0]),
        terminals,
        master,
        params: parse_params(&rest[1..], line)?,
        line,
    })
}

/// Port of `parse_statement`: classify one logical line.
pub fn parse_spectre_statement(text: &str, line: usize) -> SpectreNetlistResult<SpectreStatement> {
    let tokens = spectre_tokenize(text);
    let Some(first) = tokens.first() else {
        return Ok(SpectreStatement::Unknown {
            text: text.to_string(),
            line,
        });
    };
    let head = unescape(first);

    if head == "simulator" {
        let params = parse_params(&tokens[1..], line)?;
        return Ok(SpectreStatement::Language {
            lang: params.get("lang").cloned().unwrap_or_default(),
            line,
        });
    }

    if head == "global" {
        return Ok(SpectreStatement::Global {
            nodes: tokens[1..].iter().map(|t| unescape(t)).collect(),
            line,
        });
    }

    if head == "include" || head == "ahdl_include" {
        if tokens.len() < 2 {
            return Err(SpectreSyntaxError::new(format!("{head} has no path"), line));
        }
        let params = parse_params(&tokens[2..], line)?;
        return Ok(SpectreStatement::Include {
            path: unescape(&tokens[1]).trim_matches('"').to_string(),
            section: params.get("section").cloned(),
            ahdl: head == "ahdl_include",
            line,
        });
    }

    if tokens.len() >= 2 && tokens[1] == "(" {
        return parse_instance(&tokens, line);
    }

    if tokens.len() >= 2 {
        let keyword = unescape(&tokens[1]);
        if DIRECTIVE_KEYWORDS.contains(&keyword.as_str()) {
            return Ok(SpectreStatement::Directive {
                name: head,
                keyword,
                params: parse_params(&tokens[2..], line)?,
                line,
            });
        }
    }

    Ok(SpectreStatement::Unknown {
        text: text.to_string(),
        line,
    })
}

/// Port of `parse_spectre_netlist`: read a flat Spectre netlist into a typed
/// statement stream. Hierarchy is not elaborated (`subckt` bodies come back as
/// `Unknown` statements).
pub fn parse_spectre_netlist(
    text: &str,
    path: Option<&str>,
) -> SpectreNetlistResult<SpectreNetlist> {
    let statements = spectre_logical_lines(text)
        .into_iter()
        .map(|(line, statement)| parse_spectre_statement(&statement, line))
        .collect::<SpectreNetlistResult<Vec<_>>>()?;
    Ok(SpectreNetlist {
        statements,
        path: path.map(str::to_string),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescape_and_tokenize() {
        assert_eq!(unescape("CONFIG\\(1\\)"), "CONFIG(1)");
        assert_eq!(unescape("a\\"), "a\\");
        assert_eq!(
            spectre_tokenize("I1\\(0\\) (a\\:b c) nch w=1"),
            vec!["I1\\(0\\)", "(", "a\\:b", "c", ")", "nch", "w=1"]
        );
        assert_eq!(
            spectre_tokenize("include \"/p/a b/x.scs\" section=tt"),
            vec!["include", "\"/p/a b/x.scs\"", "section=tt"]
        );
    }

    #[test]
    fn logical_lines_and_comments() {
        let text = "m1 (a b) \\\n  nch w=1 // tail\n/* block\n still */ r1 (a) res r=1\n\n";
        assert_eq!(
            spectre_logical_lines(text),
            vec![
                (1, "m1 (a b) nch w=1".to_string()),
                (4, "r1 (a) res r=1".to_string()),
            ]
        );
        assert_eq!(
            spectre_logical_lines("include \"/pdk//x.scs\""),
            vec![(1, "include \"/pdk//x.scs\"".to_string())]
        );
    }

    #[test]
    fn statements() {
        let netlist = parse_spectre_netlist(
            "simulator lang=spectre\nglobal 0 vdd!\nm1 (a b 0 0) nch w = 1 l= 2 flag\n\
             m2 (a c 0 0) nch\nopts options reltol=1e-3\nsubckt foo a\n",
            Some("x.scs"),
        )
        .unwrap();
        assert_eq!(netlist.statements.len(), 6);
        match &netlist.statements[2] {
            SpectreStatement::Instance { params, .. } => {
                let pairs: Vec<_> = params.iter().cloned().collect();
                assert_eq!(
                    pairs,
                    vec![
                        ("w".to_string(), "1".to_string()),
                        ("l".to_string(), "2".to_string()),
                        ("flag".to_string(), String::new()),
                    ]
                );
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            netlist.statements[5],
            SpectreStatement::Unknown { .. }
        ));
        assert_eq!(netlist.masters(), vec![("nch".to_string(), 2)]);
        assert_eq!(netlist.nodes(), vec!["a", "b", "0", "c"]);
        assert_eq!(netlist.global_nodes(), vec!["0", "vdd!"]);
    }

    #[test]
    fn errors() {
        let err = parse_spectre_netlist("\nm1 (a b nch", None).unwrap_err();
        assert_eq!(err.to_string(), "line 2: instance terminals are not closed");
        let err = parse_spectre_statement("m1 (a b)", 3).unwrap_err();
        assert_eq!(err.message, "instance has no master");
        let err = parse_spectre_statement("m1 (a) nch =1", 1).unwrap_err();
        assert_eq!(err.message, "stray '=' in parameter list");
        let err = parse_spectre_statement("include", 1).unwrap_err();
        assert_eq!(err.message, "include has no path");
    }
}
