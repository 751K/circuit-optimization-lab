//! co-core - CircuitOpt numerical solver core.
//!
//! The crate owns the AT4000TG OTFT device equations, terminal resolution,
//! one linear-algebra layer (`linalg`: dense and sparse LU, real and
//! complex), circuit Newton, fixed and adaptive transient integration,
//! complex LTI solves, and the device transient engine (`transient_engine`)
//! every compact-model family -- native BSIM4 and the Verilog-A OTFT -- runs on.

pub mod autodiff;
pub mod campaign;
pub mod error;
pub mod integrator;
pub mod linalg;
pub mod lti;
pub mod ltv_noise;
pub mod mna;
pub mod otft;
pub mod otft_campaign;
pub mod otft_va;
pub mod periodic;
pub mod periodic_orbit;
pub mod recording;
pub mod sar;
pub mod step_control;
pub mod stimulus;
pub mod transient;
pub mod transient_engine;

pub use error::CoreError;

/// Canonical crate version, surfaced to Python through `engine_info()`.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Minimal numeric ABI probe retained for build and linkage diagnostics.
pub fn core_probe(x: f64) -> f64 {
    2.0 * x + 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_nonempty() {
        assert!(!version().is_empty());
    }

    #[test]
    fn core_probe_is_affine() {
        assert_eq!(core_probe(2.0), 5.0);
    }
}
