//! Python `str` semantics shared by the Spectre readers.
//!
//! The Spectre model-library and netlist readers were ported from Python code
//! that leaned on `str.splitlines`, `str.strip`, `str.split()`, `str.isspace`,
//! the Unicode `\s` / `\w` regex classes, `repr()` and the `utf-8` / `ascii`
//! codecs with `errors="ignore"`. These helpers reproduce those semantics for
//! the full Unicode range (the HSPICE deck parser in `deck.rs` keeps its own
//! ASCII-scoped helpers, which are exact for the strict-ASCII decks it reads).

/// `str.isspace()` for one character (also the Unicode `\s` regex class).
///
/// CPython's whitespace set is Rust's `White_Space` property plus the four
/// ASCII information separators `\x1c`..`\x1f`.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// The Unicode `\w` regex class (`[a-zA-Z0-9_]` plus every `str.isalnum()`
/// character).
///
/// Rust's `is_alphanumeric` (Alphabetic | Numeric) is used for the non-ASCII
/// range; it differs from CPython's `isalnum` only for a handful of combining
/// marks (`Other_Alphabetic`), which never occur in identifiers of real decks.
pub(crate) fn is_word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// `s.strip()`.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `s.rstrip()`.
pub(crate) fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// `s.split()` (no separator): whitespace runs, no empty fields.
pub(crate) fn split_whitespace(s: &str) -> Vec<&str> {
    s.split(is_space).filter(|part| !part.is_empty()).collect()
}

/// `str.splitlines()` over the full Python line-boundary set.
pub(crate) fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        lines.push(&text[start..index]);
        let mut end = index + c.len_utf8();
        if c == '\r'
            && let Some(&(next, '\n')) = chars.peek()
        {
            chars.next();
            end = next + 1;
        }
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Whether CPython's `repr()` prints `c` verbatim (`str.isprintable`).
///
/// Exact for ASCII and Latin-1; beyond that the common non-printable classes
/// (separators, format characters, surrogates are impossible in `str`) are
/// escaped, which covers every character met in model decks and netlists.
fn is_printable(c: char) -> bool {
    match c {
        ' ' => true,
        '\u{00}'..='\u{1f}' | '\u{7f}'..='\u{a0}' | '\u{ad}' => false,
        '\u{1680}'
        | '\u{2000}'..='\u{200f}'
        | '\u{2028}'..='\u{202f}'
        | '\u{205f}'..='\u{2064}'
        | '\u{2066}'..='\u{206f}'
        | '\u{3000}'
        | '\u{feff}'
        | '\u{fff9}'..='\u{fffb}'
        | '\u{e000}'..='\u{f8ff}' => false,
        c => !c.is_control(),
    }
}

/// Python `repr()` of a string (quote choice and escapes as CPython).
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let code = c as u32;
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// `bytes.decode("utf-8", errors="ignore")`: keep every well-formed UTF-8
/// sequence and drop the bytes of every ill-formed one.
pub fn decode_utf8_ignore(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
    }
    out
}

/// `bytes.decode("ascii", errors="ignore")`: drop every byte `>= 0x80`.
///
/// This is the TSMC65 deck read (the former Python `load_cached_spice_library(...,
/// errors="ignore")`): the copyright banners carry non-ASCII bytes that the
/// structural parser never needs.
pub fn decode_ascii_ignore(bytes: &[u8]) -> String {
    bytes
        .iter()
        .filter(|b| b.is_ascii())
        .map(|&b| b as char)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_matches_python() {
        assert_eq!(splitlines("a\r\nb\rc\nd"), vec!["a", "b", "c", "d"]);
        assert_eq!(splitlines("a\n\nb\n"), vec!["a", "", "b"]);
        assert_eq!(splitlines("a\u{2028}b\u{85}c"), vec!["a", "b", "c"]);
        assert!(splitlines("").is_empty());
        assert_eq!(splitlines("\n"), vec![""]);
    }

    #[test]
    fn whitespace_and_repr() {
        assert_eq!(strip("\u{1f} a \u{a0}"), "a");
        assert_eq!(split_whitespace(" a\tb  c "), vec!["a", "b", "c"]);
        assert_eq!(py_repr("a'b"), "\"a'b\"");
        assert_eq!(py_repr("a\"b'"), "'a\"b\\''");
        assert_eq!(py_repr("x\u{1}\\"), "'x\\x01\\\\'");
    }

    #[test]
    fn lossy_decoders() {
        assert_eq!(decode_utf8_ignore(b"a\xffb\xe2\x82c\xc3\xa9"), "abcé");
        assert_eq!(decode_ascii_ignore(b"a\xc3\xa9b"), "ab");
    }
}
