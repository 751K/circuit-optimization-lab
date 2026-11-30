//! Stable errors for failures at the coarse solver boundary.

use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CoreError {
    #[error("invalid {analysis}")]
    InvalidTopology { analysis: &'static str },
    #[error("invalid {analysis} input: {detail}")]
    InvalidInput {
        analysis: &'static str,
        detail: &'static str,
    },
    #[error("singular {analysis} system")]
    Singular { analysis: &'static str },
    /// LTV noise input that does not fit (shapes, time grid), with detail.
    #[error("ltv noise input: {0}")]
    LtvInput(String),
    /// LTV noise step matrix C/h + G that cannot be factored.
    #[error("ltv noise: {0}")]
    LtvSingular(String),
}
