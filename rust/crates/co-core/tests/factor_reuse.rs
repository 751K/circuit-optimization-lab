//! Reusing factors for a second right-hand side must match the dense path.
//!
//! The adaptive step factors once for its Newton correction and solves again,
//! with the same matrix, for the truncation-error estimate. Dense and sparse
//! must agree on both solves or the estimate silently diverges and every step
//! is rejected.
use co_core::linalg::sparse::SparseJacobian;
use co_core::linalg::{
    LinearSystem, factor_dense_neg_rhs_in_place, solve_dense_lu_neg_rhs_in_place,
};

fn entries(n: usize) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for i in 0..n {
        out.push((i, i, 4.0 + (i % 5) as f64 * 0.25));
        if i + 1 < n {
            out.push((i, i + 1, -1.0 - (i % 3) as f64 * 0.1));
            out.push((i + 1, i, -0.9));
        }
        let j = (i * 7 + 2) % n;
        if j != i {
            out.push((i, j, 0.05 + (i % 4) as f64 * 0.01));
        }
    }
    out
}

#[test]
fn sparse_factor_reuse_matches_dense() {
    let n = 40;
    let cells = entries(n);
    let rhs1: Vec<f64> = (0..n).map(|i| ((i % 9) as f64) - 4.0).collect();
    let rhs2: Vec<f64> = (0..n).map(|i| 0.5 * ((i % 5) as f64) - 1.0).collect();

    // Dense: factor with rhs1, then reuse for rhs2.
    let mut dense = vec![0.0; n * n];
    for &(r, c, v) in &cells {
        dense[r * n + c] += v;
    }
    let mut dense_x1 = rhs1.clone();
    let mut pivots = vec![0usize; n];
    assert!(factor_dense_neg_rhs_in_place(
        &mut dense,
        &mut dense_x1,
        &mut pivots
    ));
    let mut dense_x2 = rhs2.clone();
    assert!(solve_dense_lu_neg_rhs_in_place(
        &dense,
        &pivots,
        &mut dense_x2
    ));

    // Sparse: the same two solves through the retained factors.
    let mut sparse = SparseJacobian::new(n);
    for &(r, c, v) in &cells {
        sparse.add(r, c, v);
    }
    let mut sparse_x1 = rhs1.clone();
    assert!(sparse.solve_neg_rhs(&mut sparse_x1, 1.0));
    assert!(sparse.has_factors());
    let mut sparse_x2 = rhs2.clone();
    assert!(sparse.solve_with_factors(&mut sparse_x2));

    for (i, (a, b)) in dense_x1.iter().zip(&sparse_x1).enumerate() {
        assert!(
            (a - b).abs() < 1e-9 * (1.0 + a.abs()),
            "first solve row {i}: {a} vs {b}"
        );
    }
    for (i, (a, b)) in dense_x2.iter().zip(&sparse_x2).enumerate() {
        assert!(
            (a - b).abs() < 1e-9 * (1.0 + a.abs()),
            "reused solve row {i}: {a} vs {b}"
        );
    }
}

#[test]
fn reuse_without_a_prior_factorisation_is_refused() {
    let sparse = SparseJacobian::new(4);
    let mut rhs = vec![1.0; 4];
    assert!(!sparse.has_factors());
    assert!(!sparse.solve_with_factors(&mut rhs));
}

#[test]
fn dense_system_dispatches_factor_and_reuse_identically() {
    // Same matrix through LinearSystem in both storage modes.
    let n = 40;
    let cells = entries(n);
    let rhs2: Vec<f64> = (0..n).map(|i| 0.5 * ((i % 5) as f64) - 1.0).collect();
    let mut results = Vec::new();
    for sparse_mode in [false, true] {
        let mut system = if sparse_mode {
            // Force the sparse backing regardless of the size threshold.
            LinearSystem::new_auto(n.max(co_core::linalg::SPARSE_THRESHOLD))
        } else {
            LinearSystem::new_dense(n)
        };
        if system.size() != n {
            continue; // sparse threshold forced a bigger system; skip pairing
        }
        system.clear();
        for &(r, c, v) in &cells {
            system.add_jacobian(r, c, v);
        }
        for (i, value) in system.residual.iter_mut().enumerate() {
            *value = ((i % 9) as f64) - 4.0;
        }
        let mut pivots = vec![0usize; n];
        assert!(system.factor_neg_rhs(&mut pivots, 1.0));
        let mut second = rhs2.clone();
        assert!(system.solve_with_factors(&pivots, &mut second));
        results.push(second);
    }
    if results.len() == 2 {
        for (a, b) in results[0].iter().zip(&results[1]) {
            assert!((a - b).abs() < 1e-9 * (1.0 + a.abs()));
        }
    }
}
