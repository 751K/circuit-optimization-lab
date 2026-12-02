//! Dense partial-pivot LU on row-major matrices: one-shot solves, retained
//! factors, and multi-right-hand-side solves. Generic over [`Scalar`]; the
//! `neg_rhs` entry points solve `A x = -b`, the Newton convention.

use super::scalar::Scalar;

/// `2^-e` for `2^e <= |value| < 2^(e+1)`: the power of two that brings
/// `|value|` into `[1, 2)`, or `1` for a zero, subnormal or non-finite value.
pub(super) fn power_of_two_reciprocal(value: f64) -> f64 {
    if !value.is_normal() {
        return 1.0;
    }
    // The biased exponent field holds `e + 1023`, so `2^-e` has biased
    // exponent `2046 - (e + 1023)`; clamped to stay a normal number.
    let biased = ((value.to_bits() >> 52) & 0x7ff) as i64;
    f64::from_bits(((2046 - biased).clamp(1, 2046) as u64) << 52)
}

/// Solve `matrix * x = -rhs` using the historical in-place GEPP algorithm.
pub fn solve_dense_neg_rhs_in_place<T: Scalar>(matrix: &mut [T], rhs: &mut [T]) -> bool {
    let n = rhs.len();
    if matrix.len() != n * n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = matrix[k * n + k].magnitude();
        for row in (k + 1)..n {
            let value = matrix[row * n + k].magnitude();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs == 0.0 || !pivot_abs.is_finite() {
            return false;
        }
        if pivot != k {
            for col in k..n {
                matrix.swap(k * n + col, pivot * n + col);
            }
            rhs.swap(k, pivot);
        }
        let diagonal = matrix[k * n + k];
        for row in (k + 1)..n {
            let factor = matrix[row * n + k] / diagonal;
            if !factor.is_zero() {
                matrix[row * n + k] = T::default();
                for col in (k + 1)..n {
                    matrix[row * n + col] -= factor * matrix[k * n + col];
                }
                rhs[row] -= factor * rhs[k];
            }
        }
    }
    for row in (0..n).rev() {
        let mut accumulator = rhs[row];
        for col in (row + 1)..n {
            accumulator -= matrix[row * n + col] * rhs[col];
        }
        let diagonal = matrix[row * n + row];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        rhs[row] = accumulator / diagonal;
        if !rhs[row].is_finite() {
            return false;
        }
    }
    true
}

/// Factor `matrix` as pivoted LU and solve `matrix * x = -rhs`.
///
/// Unlike [`solve_dense_neg_rhs_in_place`], the strict lower triangle retains
/// the elimination factors and `pivots` records each row interchange. Callers
/// can therefore solve another right-hand side with
/// [`solve_dense_lu_neg_rhs_in_place`] without stamping or factoring the same
/// Jacobian again.
pub fn factor_dense_neg_rhs_in_place<T: Scalar>(
    matrix: &mut [T],
    rhs: &mut [T],
    pivots: &mut [usize],
) -> bool {
    let n = rhs.len();
    if matrix.len() != n * n || pivots.len() != n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    factor_dense(matrix, Some(rhs), pivots) && back_substitute_lu(matrix, rhs)
}

/// The pivoted LU itself: `matrix` becomes its factors, `pivots` the row
/// interchanges, and a right-hand side, when given, is carried through the
/// elimination (forward-substituted) on the way.
fn factor_dense<T: Scalar>(
    matrix: &mut [T],
    mut rhs: Option<&mut [T]>,
    pivots: &mut [usize],
) -> bool {
    let n = pivots.len();
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = matrix[k * n + k].magnitude();
        for row in (k + 1)..n {
            let value = matrix[row * n + k].magnitude();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs == 0.0 || !pivot_abs.is_finite() {
            return false;
        }
        pivots[k] = pivot;
        if pivot != k {
            for col in 0..n {
                matrix.swap(k * n + col, pivot * n + col);
            }
            if let Some(rhs) = rhs.as_deref_mut() {
                rhs.swap(k, pivot);
            }
        }
        let diagonal = matrix[k * n + k];
        for row in (k + 1)..n {
            let factor = matrix[row * n + k] / diagonal;
            matrix[row * n + k] = factor;
            if !factor.is_zero() {
                for col in (k + 1)..n {
                    matrix[row * n + col] -= factor * matrix[k * n + col];
                }
                if let Some(rhs) = rhs.as_deref_mut() {
                    rhs[row] -= factor * rhs[k];
                }
            }
        }
    }
    true
}

/// Solve `LU * x = -rhs` using factors and row pivots retained by
/// [`factor_dense_neg_rhs_in_place`].
pub fn solve_dense_lu_neg_rhs_in_place<T: Scalar>(
    lu: &[T],
    pivots: &[usize],
    rhs: &mut [T],
) -> bool {
    let n = rhs.len();
    if lu.len() != n * n || pivots.len() != n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    // The factorisation swaps whole rows, multipliers included, so `lu`'s
    // strict lower triangle is L in the FINAL row order: apply every
    // interchange first (LAPACK `getrs`), then substitute. Interleaving a
    // swap with the elimination of its own column would pair a row's
    // right-hand side with another row's multipliers as soon as a later
    // step pivots.
    for (k, &pivot) in pivots.iter().enumerate() {
        if pivot >= n {
            return false;
        }
        if pivot != k {
            rhs.swap(k, pivot);
        }
    }
    for k in 0..n {
        let value = rhs[k];
        if !value.is_zero() {
            for row in (k + 1)..n {
                rhs[row] -= lu[row * n + k] * value;
            }
        }
    }
    back_substitute_lu(lu, rhs)
}

/// [`solve_dense_lu_neg_rhs_in_place`] for `columns` right-hand sides at
/// once (`rhs` row-major `n x columns`): `LU * X = -rhs`.
pub fn solve_dense_lu_neg_columns_in_place<T: Scalar>(
    lu: &[T],
    pivots: &[usize],
    rhs: &mut [T],
    columns: usize,
) -> bool {
    let n = pivots.len();
    if lu.len() != n * n || rhs.len() != n * columns {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    for (k, &pivot) in pivots.iter().enumerate() {
        if pivot >= n {
            return false;
        }
        if pivot != k {
            for c in 0..columns {
                rhs.swap(k * columns + c, pivot * columns + c);
            }
        }
    }
    for k in 0..n {
        let (head, tail) = rhs.split_at_mut((k + 1) * columns);
        let source = &head[k * columns..];
        for (offset, line) in tail.chunks_exact_mut(columns).enumerate() {
            let factor = lu[(k + 1 + offset) * n + k];
            if !factor.is_zero() {
                for (o, v) in line.iter_mut().zip(source) {
                    *o -= factor * *v;
                }
            }
        }
    }
    for row in (0..n).rev() {
        let diagonal = lu[row * n + row];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        let (head, tail) = rhs.split_at_mut((row + 1) * columns);
        let target = &mut head[row * columns..];
        for (offset, line) in tail.chunks_exact(columns).enumerate() {
            let u = lu[row * n + row + 1 + offset];
            if !u.is_zero() {
                for (o, v) in target.iter_mut().zip(line) {
                    *o -= u * *v;
                }
            }
        }
        for value in target.iter_mut() {
            *value = *value / diagonal;
        }
    }
    rhs.iter().all(|value| value.is_finite())
}

/// Solve `(LU)^T x = -rhs`, the transposed system, against factors and row
/// pivots retained by [`factor_dense_neg_rhs_in_place`] or
/// [`factor_dense_in_place`]: `U^T` forward, `L^T` backward, then the row
/// interchanges undone in reverse (LAPACK `getrs` with `trans = 'T'`). The
/// pivoting is the one chosen for the matrix itself, so an adjoint solve is
/// exactly as stable as the forward one.
pub fn solve_dense_lu_transposed_neg_rhs_in_place<T: Scalar>(
    lu: &[T],
    pivots: &[usize],
    rhs: &mut [T],
) -> bool {
    let n = rhs.len();
    if lu.len() != n * n || pivots.len() != n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    // U^T z = b: U^T is lower triangular with U's diagonal.
    for row in 0..n {
        let mut accumulator = rhs[row];
        for k in 0..row {
            accumulator -= lu[k * n + row] * rhs[k];
        }
        let diagonal = lu[row * n + row];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        rhs[row] = accumulator / diagonal;
    }
    // L^T w = z: L^T is unit upper triangular.
    for row in (0..n).rev() {
        let mut accumulator = rhs[row];
        for k in (row + 1)..n {
            accumulator -= lu[k * n + row] * rhs[k];
        }
        rhs[row] = accumulator;
    }
    for (k, &pivot) in pivots.iter().enumerate().rev() {
        if pivot >= n {
            return false;
        }
        if pivot != k {
            rhs.swap(k, pivot);
        }
    }
    rhs.iter().all(|value| value.is_finite())
}

/// Solve `matrix * x = rhs` in place by partial-pivot LU (`matrix` is
/// destroyed).
pub fn solve_dense_in_place<T: Scalar>(matrix: &mut [T], rhs: &mut [T]) -> bool {
    // The kernel solves for `-rhs`; negating is exact, so this is the same
    // arithmetic with the sign carried by the caller's convention.
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    solve_dense_neg_rhs_in_place(matrix, rhs)
}

/// Factor `matrix` in place as pivoted LU, for
/// [`solve_dense_lu_columns_in_place`].
pub fn factor_dense_in_place<T: Scalar>(matrix: &mut [T], pivots: &mut [usize]) -> bool {
    matrix.len() == pivots.len() * pivots.len() && factor_dense(matrix, None, pivots)
}

/// Solve `LU * X = rhs` for `columns` right-hand sides at once (`rhs`
/// row-major `n x columns`) against [`factor_dense_in_place`]'s factors.
pub fn solve_dense_lu_columns_in_place<T: Scalar>(
    lu: &[T],
    pivots: &[usize],
    rhs: &mut [T],
    columns: usize,
) -> bool {
    if columns == 0 {
        return rhs.is_empty();
    }
    for value in rhs.iter_mut() {
        *value = value.negated();
    }
    solve_dense_lu_neg_columns_in_place(lu, pivots, rhs, columns)
}

fn back_substitute_lu<T: Scalar>(lu: &[T], rhs: &mut [T]) -> bool {
    let n = rhs.len();
    for row in (0..n).rev() {
        let mut accumulator = rhs[row];
        for col in (row + 1)..n {
            accumulator -= lu[row * n + col] * rhs[col];
        }
        let diagonal = lu[row * n + row];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        rhs[row] = accumulator / diagonal;
        if !rhs[row].is_finite() {
            return false;
        }
    }
    true
}
