//! Device-private unknowns at fixed terminals: settling a device's internal
//! nodes and flow variables, and reducing its linearization to its terminals.

use super::*;

/// Newton controls for [`settle_internal_unknowns`].
#[derive(Clone, Copy, Debug)]
pub struct SettleOptions {
    /// Converged when the largest update is at most this.
    pub tolerance: f64,
    /// Largest update applied in one iteration (the step is scaled down).
    pub step_limit: f64,
    pub max_iterations: usize,
    /// The node-to-ground conductance [`solve_dc`] stamps on every node row,
    /// internal ones included. Settling with the same value makes a settled
    /// state the DC root's own internal solution, so a small-signal or
    /// transient start built from the circuit nodes alone sits on the same
    /// operating point the DC solve found.
    pub gmin: f64,
}

impl Default for SettleOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-12,
            step_limit: 1.0,
            max_iterations: 200,
            gmin: 1e-12,
        }
    }
}

/// Solve every device's internal unknowns at DC with its terminals held.
///
/// An internal unknown (a state index in `internal`) belongs to exactly one
/// device, so each device is a small independent Newton over its internal
/// slots: the rows of those slots carry the device's own DC currents, and the
/// conductance block is their Jacobian. This makes a state given only on the
/// circuit's nodes consistent before a transient starts from it, the way a
/// simulator initialises a device's internal nodes from its terminals.
/// Returns `false` when a device's block does not converge; `state` then holds
/// the last iterate.
pub fn settle_internal_unknowns<const N: usize, E: Evaluator<N>>(
    devices: &[Device<N>],
    evaluator: &mut E,
    state: &mut [f64],
    inputs: &[f64],
    internal: std::ops::Range<usize>,
    options: SettleOptions,
) -> bool {
    let mut converged = true;
    for device in devices {
        let mut slots = [0usize; N];
        let mut count = 0;
        for slot in 0..N {
            let term = device.terms[slot];
            if term.kind == 0
                && internal.contains(&term.reference)
                && device.rows[slot] == Some(term.reference)
            {
                slots[count] = slot;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let slots = &slots[..count];
        let mut values = [0.0; N];
        for (value, term) in values.iter_mut().zip(&device.terms) {
            match term.resolve(state, inputs) {
                Some(resolved) => *value = resolved,
                None => return false,
            }
        }
        let Some(done) = settle_device(
            evaluator,
            device.evaluator_index,
            &mut values,
            slots,
            options,
        ) else {
            return false;
        };
        for &slot in slots {
            state[device.terms[slot].reference] = values[slot];
        }
        converged &= done;
    }
    converged
}

/// Newton on one device's `internal` slots of `values` at DC, every other
/// slot held: the rows of those slots carry the device's own DC currents (plus
/// `options.gmin` to ground), the conductance block is their Jacobian.
/// `Some(converged)`, or `None` when the device or the linear solve fails
/// (`values` then holds the last iterate).
pub fn settle_device<const N: usize, E: Evaluator<N>>(
    evaluator: &mut E,
    index: usize,
    values: &mut [f64; N],
    internal: &[usize],
    options: SettleOptions,
) -> Option<bool> {
    let SettleOptions {
        tolerance,
        step_limit,
        max_iterations,
        gmin,
    } = options;
    let count = internal.len();
    if count == 0 {
        return Some(true);
    }
    let mut matrix = vec![0.0; count * count];
    let mut rhs = vec![0.0; count];
    for _ in 0..max_iterations {
        let evaluation = evaluator.evaluate_dc(index, *values)?;
        for (i, &row) in internal.iter().enumerate() {
            rhs[i] = evaluation.currents[row] + gmin * values[row];
            for (j, &col) in internal.iter().enumerate() {
                matrix[i * count + j] = evaluation.conductance[row][col];
            }
            matrix[i * count + i] += gmin;
        }
        if !crate::linalg::solve_dense_neg_rhs_in_place(&mut matrix, &mut rhs) {
            return None;
        }
        let largest = rhs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if !largest.is_finite() {
            return None;
        }
        let scale = if largest > step_limit {
            step_limit / largest
        } else {
            1.0
        };
        for (i, &slot) in internal.iter().enumerate() {
            values[slot] += scale * rhs[i];
        }
        if largest <= tolerance {
            return Some(true);
        }
    }
    Some(false)
}

/// A device's small-signal block reduced onto its first `terminals` slots:
/// every other slot (internal nodes, `ddt` unknowns) is eliminated by the
/// Schur complement of `G + sC`, kept to first order in `s`. Row-major
/// `terminals x terminals` `(G, C)`:
///
/// ```text
/// G_t = G_tt - G_ti X,                       X = G_ii^-1 G_it,  Y = G_ti G_ii^-1
/// C_t = C_tt - C_ti X - Y C_it + Y C_ii X
/// ```
///
/// `G_t` is the exact DC terminal conductance (the derivatives of the terminal
/// currents with the internal unknowns re-solved), `C_t` the exact
/// low-frequency terminal capacitance. `None` when `G_ii` is singular.
pub fn reduce_to_terminals<const N: usize>(
    evaluation: &Evaluation<N>,
    terminals: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let t = terminals.min(N);
    let m = N - t;
    let g = &evaluation.conductance;
    let c = &evaluation.capacitance;
    let mut gt = vec![0.0; t * t];
    let mut ct = vec![0.0; t * t];
    for a in 0..t {
        for b in 0..t {
            gt[a * t + b] = g[a][b];
            ct[a * t + b] = c[a][b];
        }
    }
    if m == 0 {
        return Some((gt, ct));
    }
    // X = G_ii^-1 G_it (m x t), Y^T = G_ii^-T G_ti^T (m x t).
    let gii: Vec<f64> = (0..m * m).map(|k| g[t + k / m][t + k % m]).collect();
    let mut x: Vec<f64> = (0..m * t).map(|k| g[t + k / t][k % t]).collect();
    let mut yt: Vec<f64> = (0..m * t).map(|k| g[k % t][t + k / t]).collect();
    let giit: Vec<f64> = (0..m * m).map(|k| gii[(k % m) * m + k / m]).collect();
    let solve = |mut a: Vec<f64>, b: &mut [f64]| {
        let mut pivots = vec![0usize; m];
        crate::linalg::factor_dense_in_place(&mut a, &mut pivots)
            && crate::linalg::solve_dense_lu_columns_in_place(&a, &pivots, b, t)
    };
    if !solve(gii, &mut x) || !solve(giit, &mut yt) {
        return None;
    }
    for a in 0..t {
        for b in 0..t {
            let mut gsum = 0.0;
            let mut csum = 0.0;
            for i in 0..m {
                gsum += g[a][t + i] * x[i * t + b];
                csum += c[a][t + i] * x[i * t + b] + yt[i * t + a] * c[t + i][b];
                for j in 0..m {
                    csum -= yt[i * t + a] * c[t + i][t + j] * x[j * t + b];
                }
            }
            gt[a * t + b] -= gsum;
            ct[a * t + b] -= csum;
        }
    }
    (gt.iter().chain(&ct).all(|v| v.is_finite())).then_some((gt, ct))
}
