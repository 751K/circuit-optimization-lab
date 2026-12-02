//! Error type mirroring the Python exception hierarchy.
//!
//! The Python reference raises five exception classes, all `ValueError`
//! subclasses:
//!
//! * `SpiceExpressionError` — base parse/evaluation failure (expressions).
//! * `UnknownSymbolError`   — a symbol or function is absent from scope.
//! * `ParameterCycleError`  — a lazy-parameter dependency cycle.
//! * `SpiceSyntaxError`     — malformed structural SPICE syntax (deck parser).
//! * `SpiceElaborationError`— a structurally valid library cannot elaborate.
//!
//! We carry the same distinction in [`ErrorKind`] so the `co-py` boundary can
//! map each variant to the matching Python class by exact name.

use std::error::Error;
use std::fmt;

/// Which Python exception a [`SpiceError`] maps to at the `co-py` boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Maps to `SpiceExpressionError` (the base; a `ValueError` subclass).
    Expression,
    /// Maps to `UnknownSymbolError` (a `SpiceExpressionError` subclass).
    UnknownSymbol,
    /// Maps to `ParameterCycleError` (a `SpiceExpressionError` subclass).
    ParameterCycle,
    /// Maps to `SpiceSyntaxError` (a direct `ValueError` subclass).
    Syntax,
    /// Maps to `SpiceElaborationError` (a direct `ValueError` subclass).
    Elaboration,
    /// Maps to `SpectreModelSyntaxError` (a direct `ValueError` subclass):
    /// malformed Spectre model-library structure.
    SpectreModelSyntax,
    /// Maps to `OSError`: a library file could not be read.
    Io,
    /// A raw Python arithmetic exception (`ZeroDivisionError`,
    /// `OverflowError`, `ValueError: math domain error` ...) raised inside an
    /// expression. The reference never lets one escape an evaluation: the
    /// innermost lazy parameter (`failed to evaluate parameter 'x': ...`) or
    /// the top-level `evaluate` (`failed to evaluate expression '...': ...`)
    /// rewraps it as a `SpiceExpressionError`, and [`crate::ScopeInner`] does
    /// the same. Should one ever reach the boundary it maps to
    /// `SpiceExpressionError`.
    Arithmetic,
}

/// A parse/evaluation failure carrying its target Python exception class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpiceError {
    pub kind: ErrorKind,
    pub message: String,
}

impl SpiceError {
    pub fn expression(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Expression,
            message: message.into(),
        }
    }

    /// A raw arithmetic failure (see [`ErrorKind::Arithmetic`]).
    pub fn arithmetic(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Arithmetic,
            message: message.into(),
        }
    }

    pub fn unknown(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::UnknownSymbol,
            message: message.into(),
        }
    }

    pub fn cycle(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::ParameterCycle,
            message: message.into(),
        }
    }

    pub fn syntax(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Syntax,
            message: message.into(),
        }
    }

    pub fn elaboration(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Elaboration,
            message: message.into(),
        }
    }
}

impl SpiceError {
    pub fn spectre_model_syntax(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::SpectreModelSyntax,
            message: message.into(),
        }
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Io,
            message: message.into(),
        }
    }

    /// The symbol an unknown-symbol error names, if this is one.
    ///
    /// Mirrors the TSMC65 adapter's `_UNKNOWN_SYMBOL` regex
    /// (`unknown HSPICE symbol '([^']+)'`, searched in `str(exc)`), so a caller
    /// can inject a nominal value for that symbol and retry. Unknown
    /// *functions* (`unknown HSPICE function ...`) return `None`.
    pub fn unknown_symbol_name(&self) -> Option<&str> {
        if self.kind != ErrorKind::UnknownSymbol {
            return None;
        }
        const MARKER: &str = "unknown HSPICE symbol '";
        let start = self.message.find(MARKER)? + MARKER.len();
        let rest = &self.message[start..];
        let end = rest.find('\'')?;
        (end > 0).then(|| &rest[..end])
    }
}

impl fmt::Display for SpiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for SpiceError {}

/// Convenience result alias used throughout the crate.
pub type SpiceResult<T> = Result<T, SpiceError>;
