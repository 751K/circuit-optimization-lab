//! The one linear-algebra layer under every analysis: dense and sparse LU
//! and the [`LinearSystem`] that chooses between them. DC and transient
//! Newton, the periodic orbit operator and the frequency-domain solves all
//! build a [`LinearSystem`]; nothing above this module factors a matrix
//! itself.

pub mod dense;
mod scalar;
pub mod sparse;
mod system;

pub use dense::{
    factor_dense_in_place, factor_dense_neg_rhs_in_place, solve_dense_in_place,
    solve_dense_lu_columns_in_place, solve_dense_lu_neg_columns_in_place,
    solve_dense_lu_neg_rhs_in_place, solve_dense_lu_transposed_neg_rhs_in_place,
    solve_dense_neg_rhs_in_place,
};
pub use scalar::Scalar;
pub use system::{LinearSystem, PrivateGroup, SPARSE_THRESHOLD};
