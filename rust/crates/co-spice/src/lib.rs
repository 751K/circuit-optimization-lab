//! co-spice — CircuitOpt's SPICE/Spectre front end.
//!
//! This crate is the only SPICE/Spectre parsing and expression-evaluation
//! implementation; Python calls it through `circuitopt_core`. It provides:
//!
//! * a SPICE-number aware lexer ([`tokenize`]),
//! * a Pratt parser producing an immutable AST ([`Expr`]) behind a thread-safe
//!   compile cache ([`compile_expression`]),
//! * a deterministic evaluator and a case-insensitive lazy parameter scope
//!   ([`ScopeInner`]) with user-defined functions, cycle detection, and lexical
//!   parent fallback,
//! * a convenience one-shot evaluator ([`spice_eval`]) and the dependency
//!   walk [`expression_symbols`],
//! * the HSPICE model-library deck parser and elaborator (`deck`, `elaborate`),
//!   with [`decode_ascii_ignore`] for decks that must drop non-ASCII bytes
//!   (TSMC65) while the default strict-ASCII read stays strict,
//! * the Spectre model-library parser ([`spectre_models`]) and flat Spectre
//!   netlist reader ([`spectre_netlist`]).
//!
//! Errors carry an [`ErrorKind`] so the PyO3 boundary in `co-py` can raise the
//! matching Python class (`SpiceExpressionError` / `UnknownSymbolError` /
//! `ParameterCycleError`).
//!
//! The code was ported from the former Python modules (`circuitopt.spice`) and
//! keeps their behaviour: operation order (no fast-math, no reordering), error
//! messages, CPython arithmetic and dict insertion order. Comments that say
//! "the reference" mean that behaviour; it is guarded by the frozen digest
//! baseline (`tools/pdk_card_digests.py`). `co-pdk` consumes the parser,
//! elaborator and evaluator entirely within Rust.

mod ast;
mod deck;
mod elaborate;
mod error;
mod lexer;
mod params;
mod parser;
mod pystr;
mod scope;
pub mod spectre_models;
pub mod spectre_netlist;

pub use ast::{BinaryOp, Expr, UnaryOp};
pub use deck::{
    LibrarySection, OrderedMap, ParameterAssignment, SourceLocation, SpiceModelLibrary, Statement,
    Subcircuit, logical_lines, parse_assignments, parse_spice_library_text, parse_spice_number,
};
pub use elaborate::{
    ElaboratedLibrary, NumericModel, ParamValue, SectionSelection, SubcircuitInstance,
    apply_assignments, elaborate_library, select_library_sections,
};
pub use error::{ErrorKind, SpiceError, SpiceResult};
pub use lexer::{Token, TokenKind, spice_number_value, tokenize};
pub use params::ParamMap;
pub use parser::{compile_expression, expression_symbols};
pub use pystr::{decode_ascii_ignore, decode_utf8_ignore, py_repr};
pub use scope::{EvalCtx, ScopeInner, spice_eval};
pub use spectre_models::{
    ModelBin, SpectreInstance, SpectreModel, SpectreModelLibrary, SpectreOrderEntry,
    SpectreSection, SpectreStatistics, SpectreSubckt, parse_spectre_model_library,
    parse_spectre_model_library_text, split_spectre_assignments,
};
pub use spectre_netlist::{
    SpectreNetlist, SpectreNetlistResult, SpectreStatement, SpectreSyntaxError,
    parse_spectre_netlist, parse_spectre_statement, spectre_logical_lines, spectre_tokenize,
    unescape as spectre_unescape,
};
