//! Python `repr()` / container formatting for error messages.
//!
//! The adapters' error messages (kept from the former Python adapters) embed
//! `{value!r}`, lists and tuples of strings, and floats. These helpers render
//! the same text so a Rust error message equals the Python one character for
//! character. String quoting is `co_spice::py_repr` (CPython's rules).

pub(crate) use co_spice::py_repr;

/// `repr(float)`: the shortest round-trip digits, fixed notation for decimal
/// exponents in `[-4, 16)` (with a trailing `.0` when integral), otherwise
/// scientific with a signed, at-least-two-digit exponent (`1e-05`, `1e+16`).
pub(crate) fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    // Rust's `{:e}` prints the shortest round-trip digits, like Python's repr.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exponent) = sci.split_once('e').expect("scientific form");
    let exp: i32 = exponent.parse().expect("valid exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let body = if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = (exp + 1) as usize;
            if digits.len() <= int_len {
                format!("{digits}{}.0", "0".repeat(int_len - digits.len()))
            } else {
                format!("{}.{}", &digits[..int_len], &digits[int_len..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let head = &digits[..1];
        let tail = &digits[1..];
        let mant = if tail.is_empty() {
            head.to_string()
        } else {
            format!("{head}.{tail}")
        };
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{esign}{:02}", exp.abs())
    };
    format!("{sign}{body}")
}

/// `repr(Optional[str])`: `None` or the quoted string.
pub(crate) fn py_opt_str(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_string(), py_repr)
}

/// `repr(list[str])`: `['a', 'b']`.
pub(crate) fn py_str_list<S: AsRef<str>>(items: &[S]) -> String {
    let parts: Vec<String> = items.iter().map(|s| py_repr(s.as_ref())).collect();
    format!("[{}]", parts.join(", "))
}

/// `repr(tuple[str, ...])`: `()`, `('a',)`, `('a', 'b')`.
pub(crate) fn py_str_tuple<S: AsRef<str>>(items: &[S]) -> String {
    let parts: Vec<String> = items.iter().map(|s| py_repr(s.as_ref())).collect();
    if parts.len() == 1 {
        format!("({},)", parts[0])
    } else {
        format!("({})", parts.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (4.0, "4.0"),
            (-1.0, "-1.0"),
            (4.5, "4.5"),
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (0.0001, "0.0001"),
            (123.456, "123.456"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (2.5e-6, "2.5e-06"),
            (f64::NAN, "nan"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (value, expected) in cases {
            assert_eq!(py_float(value), expected, "{value}");
        }
    }

    #[test]
    fn containers() {
        assert_eq!(py_str_list::<&str>(&[]), "[]");
        assert_eq!(py_str_list(&["a", "b"]), "['a', 'b']");
        assert_eq!(py_str_tuple(&["a"]), "('a',)");
        assert_eq!(py_str_tuple(&["a", "b"]), "('a', 'b')");
        assert_eq!(py_opt_str(None), "None");
    }
}
