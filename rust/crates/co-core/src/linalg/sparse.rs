//! Sparse MNA: fixed-pattern CSC storage, fill-reducing ordering, and LU.
//!
//! Why this exists
//! ---------------
//! [`crate::mna::LinearSystem`] stores an `n x n` Jacobian and factors it with
//! GEPP. A circuit Jacobian is nothing like dense: the extracted 10-bit SAR ADC
//! that motivated this module is 5119 x 5119 with 27,695 nonzeros — 0.106% of
//! the 26.2 M entries. Dense factorisation spends 44.7 Gflop on a matrix
//! carrying 0.3 MB of information, and measured 815 ms per Newton iteration.
//!
//! Sparsity alone does not fix that. Measured on the same matrix:
//!
//! | ordering | factor | fill-in |
//! |----------|--------|---------|
//! | natural  | 791 ms | 272x nnz |
//! | minimum degree on A+A' | 5.5 ms | 1.8x nnz |
//!
//! Natural-order sparse LU is no faster than dense. **The fill-reducing
//! ordering is the entire win**, which is why the ordering here gets as much
//! care as the factorisation.
//!
//! Structure
//! ---------
//! The sparsity pattern of an MNA Jacobian is fixed: the same stamps run every
//! Newton iteration and every timestep, only the values change. So the
//! expensive analysis happens once —
//!
//! 1. discover the pattern by watching one full stamp pass;
//! 2. order it with minimum degree on `A + A'`;
//! 3. reuse that ordering for every later factorisation.
//!
//! Only the numeric factorisation repeats, which is the same split KLU makes
//! for the same reason.

use super::scalar::Scalar;

/// Compressed-sparse-column pattern plus values, in the original ordering.
///
/// Stamping addresses entries by `(row, col)`; the slot is found by binary
/// search inside the column, which is cheap because a circuit matrix has a
/// handful of entries per column.
#[derive(Clone, Debug, Default)]
pub struct SparsePattern {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
}

impl SparsePattern {
    pub fn size(&self) -> usize {
        self.n
    }

    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// Build from unsorted `(row, col)` coordinates, deduplicating.
    pub fn from_coordinates(n: usize, coords: &[(usize, usize)]) -> Self {
        let mut counts = vec![0usize; n + 1];
        for &(_, col) in coords {
            counts[col + 1] += 1;
        }
        for i in 0..n {
            counts[i + 1] += counts[i];
        }
        let mut rows = vec![0usize; coords.len()];
        let mut cursor = counts.clone();
        for &(row, col) in coords {
            rows[cursor[col]] = row;
            cursor[col] += 1;
        }

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(coords.len());
        col_ptr.push(0);
        for col in 0..n {
            let start = counts[col];
            let end = counts[col + 1];
            let slice = &mut rows[start..end];
            slice.sort_unstable();
            let mut last = usize::MAX;
            for &row in slice.iter() {
                if row != last {
                    row_idx.push(row);
                    last = row;
                }
            }
            col_ptr.push(row_idx.len());
        }
        Self {
            n,
            col_ptr,
            row_idx,
        }
    }

    /// Position of `(row, col)` in the value array, if the pattern holds it.
    #[inline]
    pub fn find(&self, row: usize, col: usize) -> Option<usize> {
        if col >= self.n {
            return None;
        }
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        self.row_idx[start..end]
            .binary_search(&row)
            .ok()
            .map(|offset| start + offset)
    }

    /// The symmetric pattern `A + A'` without diagonal, as adjacency lists.
    ///
    /// Minimum degree is a symmetric algorithm; a circuit Jacobian is only
    /// *nearly* symmetric (a voltage-source row and its column differ), so it
    /// is symmetrised first rather than assumed symmetric.
    fn symmetric_adjacency(&self) -> Vec<Vec<usize>> {
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); self.n];
        for col in 0..self.n {
            for &row in &self.row_idx[self.col_ptr[col]..self.col_ptr[col + 1]] {
                if row != col {
                    adjacency[col].push(row);
                    adjacency[row].push(col);
                }
            }
        }
        for list in adjacency.iter_mut() {
            list.sort_unstable();
            list.dedup();
        }
        adjacency
    }
}

/// Minimum-degree fill-reducing permutation of `A + A'`.
///
/// Plain minimum degree on a quotient graph, not the approximate degrees AMD
/// uses. AMD's approximation exists to keep degree updates cheap on matrices
/// with hundreds of thousands of rows; this runs once per circuit, on a
/// five-thousand-row matrix, and is amortised over every factorisation of
/// every Newton iteration of every timestep — so the exact degree is
/// affordable and gives slightly less fill.
///
/// The quotient graph keeps eliminated cliques as *elements* rather than
/// materialising their edges, which is what stops the graph from densifying as
/// elimination proceeds.
pub fn minimum_degree_order(pattern: &SparsePattern) -> Vec<usize> {
    let n = pattern.size();
    if n == 0 {
        return Vec::new();
    }
    let adjacency = pattern.symmetric_adjacency();

    // Variable -> still-uneliminated neighbours; variable -> incident elements.
    let mut neighbours: Vec<Vec<usize>> = adjacency;
    let mut elements: Vec<Vec<usize>> = vec![Vec::new(); n];
    // Element -> the variables it still touches.
    let mut element_vars: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut eliminated = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut mark = vec![usize::MAX; n];

    // Reachable set of a variable: direct neighbours plus everything reachable
    // through the elements it belongs to. `stamp` deduplicates without clearing.
    let mut reach: Vec<usize> = Vec::with_capacity(n);
    let degree_of = |variable: usize,
                     neighbours: &Vec<Vec<usize>>,
                     elements: &Vec<Vec<usize>>,
                     element_vars: &Vec<Vec<usize>>,
                     eliminated: &Vec<bool>,
                     mark: &mut Vec<usize>,
                     stamp: usize,
                     reach: &mut Vec<usize>| {
        reach.clear();
        mark[variable] = stamp;
        for &other in &neighbours[variable] {
            if !eliminated[other] && mark[other] != stamp {
                mark[other] = stamp;
                reach.push(other);
            }
        }
        for &element in &elements[variable] {
            for &other in &element_vars[element] {
                if !eliminated[other] && mark[other] != stamp {
                    mark[other] = stamp;
                    reach.push(other);
                }
            }
        }
        reach.len()
    };

    let mut stamp = 0usize;
    let mut degree_cache: Vec<usize> = Vec::with_capacity(n);
    for variable in 0..n {
        stamp += 1;
        degree_cache.push(degree_of(
            variable,
            &neighbours,
            &elements,
            &element_vars,
            &eliminated,
            &mut mark,
            stamp,
            &mut reach,
        ));
    }

    for _ in 0..n {
        // Pick the live variable of least degree. A linear scan costs O(n) per
        // step; on circuit-sized matrices that is far below the elimination
        // work it guides, and it keeps the degree bookkeeping honest.
        let mut pivot = usize::MAX;
        let mut best = usize::MAX;
        for variable in 0..n {
            if !eliminated[variable] && degree_cache[variable] < best {
                best = degree_cache[variable];
                pivot = variable;
            }
        }
        if pivot == usize::MAX {
            break;
        }

        stamp += 1;
        degree_of(
            pivot,
            &neighbours,
            &elements,
            &element_vars,
            &eliminated,
            &mut mark,
            stamp,
            &mut reach,
        );
        let clique: Vec<usize> = reach.clone();

        eliminated[pivot] = true;
        order.push(pivot);

        // The pivot becomes an element covering its whole reachable set, and
        // absorbs the elements it was part of — that absorption is what keeps
        // the representation from growing.
        element_vars[pivot] = clique.clone();
        for &element in &elements[pivot].clone() {
            element_vars[element].clear();
        }
        for &member in &clique {
            elements[member].retain(|&e| !element_vars[e].is_empty() && e != pivot);
            elements[member].push(pivot);
            neighbours[member].retain(|&other| !eliminated[other]);
        }

        for &member in &clique {
            stamp += 1;
            degree_cache[member] = degree_of(
                member,
                &neighbours,
                &elements,
                &element_vars,
                &eliminated,
                &mut mark,
                stamp,
                &mut reach,
            );
        }
        degree_cache[pivot] = usize::MAX;
    }
    order
}

/// Numeric LU factors of a permuted matrix, in CSC form.
#[derive(Clone, Debug, Default)]
pub struct LuFactors<T = f64> {
    n: usize,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_values: Vec<T>,
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
    u_values: Vec<T>,
    /// Row permutation chosen by partial pivoting: `pivot_row[k]` is the
    /// original row that became pivot `k`.
    pivot_row: Vec<usize>,
    /// Inverse of `pivot_row`.
    row_rank: Vec<usize>,
}

impl<T> LuFactors<T> {
    pub fn nnz(&self) -> usize {
        self.l_values.len() + self.u_values.len()
    }
}

/// Depth-first search over the graph of `L` to find the nonzero pattern of the
/// solution of `L x = b` for one column — the symbolic half of Gilbert-Peierls.
///
/// Reaches every column of `L` that the right-hand side touches, transitively.
/// The result is pushed in reverse topological order, which is exactly the
/// order the numeric loop then consumes.
#[allow(clippy::too_many_arguments)]
fn reach(
    start_rows: &[usize],
    l_col_ptr: &[usize],
    l_row_idx: &[usize],
    row_rank: &[usize],
    n: usize,
    mark: &mut [usize],
    stamp: usize,
    stack: &mut Vec<(usize, usize)>,
    out: &mut Vec<usize>,
) {
    out.clear();
    for &row in start_rows {
        if mark[row] == stamp {
            continue;
        }
        stack.clear();
        stack.push((row, 0));
        mark[row] = stamp;
        while let Some(&mut (node, ref mut child)) = stack.last_mut() {
            // A row that is not yet a pivot has no column in L to descend into.
            let pivot = row_rank[node];
            let (start, end) = if pivot < n {
                (l_col_ptr[pivot], l_col_ptr[pivot + 1])
            } else {
                (0, 0)
            };
            let mut advanced = false;
            while start + *child < end {
                let next = l_row_idx[start + *child];
                *child += 1;
                if mark[next] != stamp {
                    mark[next] = stamp;
                    stack.push((next, 0));
                    advanced = true;
                    break;
                }
            }
            if !advanced {
                out.push(node);
                stack.pop();
            }
        }
    }
}

/// Factor `P * A * Q = L * U` with partial pivoting.
///
/// `column_order` is the fill-reducing permutation from
/// [`minimum_degree_order`]; the row permutation is chosen here, by partial
/// pivoting for numerical stability. `pivot_tolerance` in `(0, 1]` trades
/// stability for sparsity the way SuperLU's `diag_pivot_thresh` does: 1.0 is
/// strict partial pivoting, and a smaller value prefers the diagonal entry
/// when it is within that fraction of the largest candidate.
pub fn factor<T: Scalar>(
    pattern: &SparsePattern,
    values: &[T],
    column_order: &[usize],
    pivot_tolerance: f64,
) -> Option<LuFactors<T>> {
    let n = pattern.size();
    if values.len() != pattern.nnz() || column_order.len() != n {
        return None;
    }
    let tolerance = if pivot_tolerance.is_finite() {
        pivot_tolerance.clamp(f64::MIN_POSITIVE, 1.0)
    } else {
        1.0
    };

    let mut factors = LuFactors {
        n,
        l_col_ptr: Vec::with_capacity(n + 1),
        l_row_idx: Vec::new(),
        l_values: Vec::new(),
        u_col_ptr: Vec::with_capacity(n + 1),
        u_row_idx: Vec::new(),
        u_values: Vec::new(),
        pivot_row: vec![usize::MAX; n],
        row_rank: vec![usize::MAX; n],
    };
    factors.l_col_ptr.push(0);
    factors.u_col_ptr.push(0);

    let mut work = vec![T::default(); n];
    let mut mark = vec![usize::MAX; n];
    let mut pattern_buf: Vec<usize> = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(n);

    for (k, &col) in column_order.iter().enumerate() {
        let start = pattern.col_ptr[col];
        let end = pattern.col_ptr[col + 1];
        let rows = &pattern.row_idx[start..end];

        reach(
            rows,
            &factors.l_col_ptr,
            &factors.l_row_idx,
            &factors.row_rank,
            n,
            &mut mark,
            k,
            &mut stack,
            &mut pattern_buf,
        );

        for (offset, &row) in rows.iter().enumerate() {
            work[row] = values[start + offset];
        }

        // Numeric sparse triangular solve, consuming the DFS output in
        // topological order (it was produced reversed).
        for &row in pattern_buf.iter().rev() {
            let pivot = factors.row_rank[row];
            if pivot == usize::MAX {
                continue;
            }
            let x = work[row];
            if x.is_zero() {
                continue;
            }
            for slot in factors.l_col_ptr[pivot]..factors.l_col_ptr[pivot + 1] {
                work[factors.l_row_idx[slot]] -= factors.l_values[slot] * x;
            }
        }

        // Pivot among rows that are not yet pivots.
        let mut best_abs = 0.0f64;
        let mut diagonal_abs = 0.0f64;
        let mut chosen = usize::MAX;
        for &row in pattern_buf.iter() {
            if factors.row_rank[row] != usize::MAX {
                continue;
            }
            let magnitude = work[row].magnitude();
            if magnitude > best_abs {
                best_abs = magnitude;
                chosen = row;
            }
            if row == col {
                diagonal_abs = magnitude;
            }
        }
        if chosen == usize::MAX || best_abs == 0.0 || !best_abs.is_finite() {
            return None;
        }
        if diagonal_abs >= tolerance * best_abs && diagonal_abs > 0.0 {
            chosen = col;
        }

        let pivot_value = work[chosen];
        factors.pivot_row[k] = chosen;
        factors.row_rank[chosen] = k;

        for &row in pattern_buf.iter() {
            let x = work[row];
            work[row] = T::default();
            if x.is_zero() {
                continue;
            }
            if factors.row_rank[row] != usize::MAX && row != chosen {
                if factors.row_rank[row] < k {
                    factors.u_row_idx.push(row);
                    factors.u_values.push(x);
                }
            } else if row != chosen {
                factors.l_row_idx.push(row);
                factors.l_values.push(x / pivot_value);
            }
        }
        factors.u_row_idx.push(chosen);
        factors.u_values.push(pivot_value);
        factors.l_col_ptr.push(factors.l_row_idx.len());
        factors.u_col_ptr.push(factors.u_row_idx.len());
    }
    Some(factors)
}

/// Solve `A x = -rhs` in place, mirroring [`crate::mna::solve_dense_neg_rhs_in_place`].
///
/// The negated right-hand side is not a quirk of this module: every Newton step
/// in the solver stack asks for `-residual`, and matching the dense entry point
/// exactly means the sparse path can be swapped in without touching a caller.
pub fn solve_neg_rhs_in_place<T: Scalar>(
    factors: &LuFactors<T>,
    column_order: &[usize],
    rhs: &mut [T],
) -> bool {
    let n = factors.n;
    if rhs.len() != n || column_order.len() != n {
        return false;
    }
    let mut work = vec![T::default(); n];
    for (row, value) in rhs.iter().enumerate() {
        work[row] = value.negated();
    }

    // Forward substitution through L, in pivot order (L has a unit diagonal).
    for k in 0..n {
        let row = factors.pivot_row[k];
        let x = work[row];
        if !x.is_zero() {
            for slot in factors.l_col_ptr[k]..factors.l_col_ptr[k + 1] {
                work[factors.l_row_idx[slot]] -= factors.l_values[slot] * x;
            }
        }
    }

    // Back substitution through U. Column k's last entry is its diagonal.
    for k in (0..n).rev() {
        let start = factors.u_col_ptr[k];
        let end = factors.u_col_ptr[k + 1];
        if end == start {
            return false;
        }
        let diagonal = factors.u_values[end - 1];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        let pivot_row = factors.pivot_row[k];
        let x = work[pivot_row] / diagonal;
        if !x.is_finite() {
            return false;
        }
        work[pivot_row] = x;
        if !x.is_zero() {
            for slot in start..end - 1 {
                work[factors.u_row_idx[slot]] -= factors.u_values[slot] * x;
            }
        }
    }

    // Undo the column permutation: pivot k solved for original column
    // `column_order[k]`, whose value sits in row `pivot_row[k]`.
    for (k, &column) in column_order.iter().enumerate() {
        rhs[column] = work[factors.pivot_row[k]];
    }
    true
}

/// Solve `A^T x = -rhs` in place against the factors of `A`.
///
/// With `P A Q = L U` (`P` the pivot rows, `Q` the column order),
/// `A^T = P^T ... ` gives `U^T L^T x' = b'` where `b'[k] = b[column_order[k]]`
/// and `x[pivot_row[k]] = x'[k]`: `U^T` is solved forward and `L^T` backward,
/// each reading the stored columns as rows. The pivoting is `A`'s own.
pub fn solve_transposed_neg_rhs_in_place<T: Scalar>(
    factors: &LuFactors<T>,
    column_order: &[usize],
    rhs: &mut [T],
) -> bool {
    let n = factors.n;
    if rhs.len() != n || column_order.len() != n {
        return false;
    }
    // `work[k]` is the unknown at pivot position `k`.
    let mut work = vec![T::default(); n];
    for (k, &column) in column_order.iter().enumerate() {
        work[k] = rhs[column].negated();
    }
    // U^T z = b': column k of U lists U[i][k] for earlier pivots i, then its
    // diagonal last.
    for k in 0..n {
        let start = factors.u_col_ptr[k];
        let end = factors.u_col_ptr[k + 1];
        if end == start {
            return false;
        }
        let mut accumulator = work[k];
        for slot in start..end - 1 {
            accumulator -= factors.u_values[slot] * work[factors.row_rank[factors.u_row_idx[slot]]];
        }
        let diagonal = factors.u_values[end - 1];
        if diagonal.is_zero() || !diagonal.is_finite() {
            return false;
        }
        let x = accumulator / diagonal;
        if !x.is_finite() {
            return false;
        }
        work[k] = x;
    }
    // L^T x' = z: column k of L lists L[i][k] for later pivots i.
    for k in (0..n).rev() {
        let mut accumulator = work[k];
        for slot in factors.l_col_ptr[k]..factors.l_col_ptr[k + 1] {
            accumulator -= factors.l_values[slot] * work[factors.row_rank[factors.l_row_idx[slot]]];
        }
        work[k] = accumulator;
    }
    for (k, value) in work.iter().enumerate() {
        rhs[factors.pivot_row[k]] = *value;
    }
    true
}

/// One-shot analysis: pattern -> fill-reducing order, reusable for every
/// later factorisation of the same circuit.
///
/// This is the split that makes the sparse path pay. Ordering an MNA pattern
/// costs far more than one factorisation, but the pattern never changes across
/// Newton iterations or timesteps, so the cost is paid once per circuit and
/// amortised over thousands of numeric factorisations.
#[derive(Clone, Debug, Default)]
pub struct SymbolicAnalysis {
    pub pattern: SparsePattern,
    pub column_order: Vec<usize>,
}

impl SymbolicAnalysis {
    pub fn analyse(n: usize, coords: &[(usize, usize)]) -> Self {
        let pattern = SparsePattern::from_coordinates(n, coords);
        let column_order = minimum_degree_order(&pattern);
        Self {
            pattern,
            column_order,
        }
    }

    pub fn factor<T: Scalar>(&self, values: &[T], pivot_tolerance: f64) -> Option<LuFactors<T>> {
        factor(&self.pattern, values, &self.column_order, pivot_tolerance)
    }
}

/// An accumulating sparse Jacobian that learns its own pattern.
///
/// The stamp routines address entries by `(row, col)` and cannot be asked to
/// declare a pattern up front, so the first pass records coordinates as they
/// arrive. From the second pass on the pattern is fixed and stamping is a
/// binary search into a preallocated value array.
///
/// A stamp that lands outside the learned pattern is not an error and not
/// silently dropped: it is recorded and forces a re-analysis on the next
/// clear, so a conditional stamp that only fires in some states still ends up
/// represented.
#[derive(Clone, Debug)]
pub struct SparseJacobian<T = f64> {
    n: usize,
    analysis: Option<SymbolicAnalysis>,
    values: Vec<T>,
    learn_coords: Vec<(usize, usize)>,
    learn_values: Vec<T>,
    reanalyse: bool,
    /// Retained factors, so an adaptive step can factor once and then solve
    /// again for its local-truncation-error estimate.
    factors: Option<LuFactors<T>>,
}

impl<T: Scalar> SparseJacobian<T> {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            analysis: None,
            values: Vec::new(),
            learn_coords: Vec::new(),
            learn_values: Vec::new(),
            reanalyse: false,
            factors: None,
        }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    /// Fix the pattern up front instead of learning it from the first stamp
    /// pass, and order it now. A caller that knows its structure (the same
    /// matrix refilled at every frequency, say) pays for the ordering once
    /// and can copy the analysed system rather than re-learning it.
    pub fn declare_pattern(&mut self, coords: &[(usize, usize)]) {
        let analysis = SymbolicAnalysis::analyse(self.n, coords);
        self.values = vec![T::default(); analysis.pattern.nnz()];
        self.analysis = Some(analysis);
        self.learn_coords.clear();
        self.learn_values.clear();
        self.reanalyse = false;
        self.factors = None;
    }

    /// Nonzeros in the learned pattern, or 0 before the first solve.
    pub fn nnz(&self) -> usize {
        self.analysis.as_ref().map_or(0, |a| a.pattern.nnz())
    }

    /// Reset the values for the next stamp pass, keeping the pattern.
    pub fn clear(&mut self) {
        if self.reanalyse {
            self.analysis = None;
            self.reanalyse = false;
        }
        if self.analysis.is_some() {
            self.values.fill(T::default());
        } else {
            self.learn_coords.clear();
            self.learn_values.clear();
        }
    }

    #[inline]
    pub fn add(&mut self, row: usize, col: usize, value: T) {
        match &self.analysis {
            Some(analysis) => match analysis.pattern.find(row, col) {
                Some(slot) => self.values[slot] += value,
                None => {
                    // Outside the learned pattern: keep it for the next
                    // analysis rather than losing the contribution.
                    self.learn_coords.push((row, col));
                    self.learn_values.push(value);
                    self.reanalyse = true;
                }
            },
            None => {
                self.learn_coords.push((row, col));
                self.learn_values.push(value);
            }
        }
    }

    /// Factor the current values and solve `A x = -rhs` in place.
    pub fn solve_neg_rhs(&mut self, rhs: &mut [T], pivot_tolerance: f64) -> bool {
        if self.analysis.is_none() || self.reanalyse {
            // Fold anything learned this pass into a fresh pattern.
            let mut coords = self.learn_coords.clone();
            if let Some(existing) = &self.analysis {
                for col in 0..existing.pattern.size() {
                    let span = existing.pattern.col_ptr()[col]..existing.pattern.col_ptr()[col + 1];
                    for &row in &existing.pattern.row_idx()[span] {
                        coords.push((row, col));
                    }
                }
            }
            let analysis = SymbolicAnalysis::analyse(self.n, &coords);
            let mut values = vec![T::default(); analysis.pattern.nnz()];
            // Values already accumulated under the previous pattern survive.
            if let Some(existing) = &self.analysis {
                for col in 0..existing.pattern.size() {
                    let span = existing.pattern.col_ptr()[col]..existing.pattern.col_ptr()[col + 1];
                    for slot in span {
                        let row = existing.pattern.row_idx()[slot];
                        if let Some(target) = analysis.pattern.find(row, col) {
                            values[target] += self.values[slot];
                        }
                    }
                }
            }
            for (&(row, col), &value) in self.learn_coords.iter().zip(&self.learn_values) {
                if let Some(slot) = analysis.pattern.find(row, col) {
                    values[slot] += value;
                }
            }
            self.analysis = Some(analysis);
            self.values = values;
            self.learn_coords.clear();
            self.learn_values.clear();
            self.reanalyse = false;
        }
        let Some(analysis) = &self.analysis else {
            return false;
        };
        let Some(factors) = analysis.factor(&self.values, pivot_tolerance) else {
            self.factors = None;
            return false;
        };
        let ok = solve_neg_rhs_in_place(&factors, &analysis.column_order, rhs);
        self.factors = Some(factors);
        ok
    }

    /// Factor the current values and solve the transposed system
    /// `A^T x = -rhs` in place, with the pivoting chosen for `A`.
    pub fn solve_transposed_neg_rhs(&mut self, rhs: &mut [T], pivot_tolerance: f64) -> bool {
        // Factor exactly as a forward solve would (pattern learning
        // included), on a throwaway right-hand side.
        let mut scratch = vec![T::default(); self.n];
        if !self.solve_neg_rhs(&mut scratch, pivot_tolerance) {
            return false;
        }
        let (Some(analysis), Some(factors)) = (&self.analysis, &self.factors) else {
            return false;
        };
        solve_transposed_neg_rhs_in_place(factors, &analysis.column_order, rhs)
    }

    /// Solve another right-hand side against the factors the last
    /// [`SparseJacobian::solve_neg_rhs`] produced.
    ///
    /// The sparse counterpart of reusing a dense LU: an adaptive step factors
    /// once for its Newton correction and then wants a second solve, with the
    /// same matrix, for the truncation-error estimate. Returns false when no
    /// factors are held — the caller must not mistake a stale answer for a
    /// fresh one.
    pub fn solve_with_factors(&self, rhs: &mut [T]) -> bool {
        let (Some(analysis), Some(factors)) = (&self.analysis, &self.factors) else {
            return false;
        };
        solve_neg_rhs_in_place(factors, &analysis.column_order, rhs)
    }

    /// Whether factors from a previous solve are available for reuse.
    pub fn has_factors(&self) -> bool {
        self.factors.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::solve_dense_neg_rhs_in_place;

    /// Deterministic pseudo-random source; the tests must not depend on a crate.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn dense_from(pattern: &SparsePattern, values: &[f64]) -> Vec<f64> {
        let n = pattern.size();
        let mut dense = vec![0.0; n * n];
        for col in 0..n {
            for slot in pattern.col_ptr()[col]..pattern.col_ptr()[col + 1] {
                dense[pattern.row_idx()[slot] * n + col] = values[slot];
            }
        }
        dense
    }

    fn solve_both(
        n: usize,
        coords: &[(usize, usize)],
        values: &[f64],
        rhs: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let pattern = SparsePattern::from_coordinates(n, coords);
        let mut packed = vec![0.0; pattern.nnz()];
        for (&(row, col), &value) in coords.iter().zip(values) {
            packed[pattern
                .find(row, col)
                .expect("coordinate is in the pattern")] += value;
        }
        let order = minimum_degree_order(&pattern);
        let factors = factor(&pattern, &packed, &order, 1.0).expect("factorisation");
        let mut sparse_rhs = rhs.to_vec();
        assert!(solve_neg_rhs_in_place(&factors, &order, &mut sparse_rhs));

        let mut dense = dense_from(&pattern, &packed);
        let mut dense_rhs = rhs.to_vec();
        assert!(solve_dense_neg_rhs_in_place(&mut dense, &mut dense_rhs));
        (sparse_rhs, dense_rhs)
    }

    #[test]
    fn pattern_deduplicates_and_sorts_coordinates() {
        // Stamping hits the same entry repeatedly; the pattern must hold it once.
        let coords = [(2, 0), (0, 0), (2, 0), (1, 1), (0, 1)];
        let pattern = SparsePattern::from_coordinates(3, &coords);
        assert_eq!(pattern.nnz(), 4);
        assert_eq!(pattern.col_ptr(), &[0, 2, 4, 4]);
        assert_eq!(pattern.row_idx(), &[0, 2, 0, 1]);
        assert_eq!(pattern.find(2, 0), Some(1));
        assert_eq!(pattern.find(1, 0), None);
        assert_eq!(pattern.find(0, 9), None);
    }

    #[test]
    fn minimum_degree_is_a_permutation() {
        let coords: Vec<(usize, usize)> = (0..40)
            .flat_map(|i| [(i, i), (i, (i + 1) % 40), ((i + 1) % 40, i)])
            .collect();
        let pattern = SparsePattern::from_coordinates(40, &coords);
        let mut order = minimum_degree_order(&pattern);
        assert_eq!(order.len(), 40);
        order.sort_unstable();
        assert_eq!(order, (0..40).collect::<Vec<_>>());
    }

    #[test]
    fn sparse_solve_matches_dense_on_a_resistor_ladder() {
        // A ladder is the shape an RC interconnect actually has.
        let n = 60;
        let mut coords = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            coords.push((i, i));
            values.push(2.5 + i as f64 * 0.01);
            if i + 1 < n {
                coords.push((i, i + 1));
                values.push(-1.0);
                coords.push((i + 1, i));
                values.push(-1.0);
            }
        }
        let rhs: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 3.0).collect();
        let (sparse, dense) = solve_both(n, &coords, &values, &rhs);
        for (a, b) in sparse.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }

    #[test]
    fn sparse_solve_matches_dense_on_an_unsymmetric_matrix() {
        // A voltage-source row makes an MNA matrix unsymmetric; the ordering
        // symmetrises A+A' but the factorisation must not assume symmetry.
        let n = 30;
        let mut rng = Lcg(0x5eed);
        let mut coords = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            coords.push((i, i));
            values.push(4.0 + rng.next_f64());
            let j = (i * 7 + 3) % n;
            if j != i {
                coords.push((i, j));
                values.push(rng.next_f64() - 0.5);
            }
        }
        let rhs: Vec<f64> = (0..n).map(|_| rng.next_f64() - 0.5).collect();
        let (sparse, dense) = solve_both(n, &coords, &values, &rhs);
        for (a, b) in sparse.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-8 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }

    #[test]
    fn a_zero_pivot_column_is_reported_not_silently_wrong() {
        // A floating node yields a structurally singular matrix; the caller
        // needs a false, not a NaN that propagates into a "converged" answer.
        let coords = [(0, 0), (2, 2)];
        let pattern = SparsePattern::from_coordinates(3, &coords);
        let packed = vec![1.0, 1.0];
        let order = minimum_degree_order(&pattern);
        assert!(factor(&pattern, &packed, &order, 1.0).is_none());
    }

    #[test]
    fn ordering_cuts_fill_against_the_natural_order() {
        // An arrow matrix is the classic case: eliminating the hub first fills
        // the whole trailing block, eliminating it last costs nothing.
        let n = 80;
        let mut coords = vec![(0usize, 0usize)];
        for i in 1..n {
            coords.extend([(i, i), (0, i), (i, 0)]);
        }
        let pattern = SparsePattern::from_coordinates(n, &coords);
        let mut packed = vec![0.0; pattern.row_idx().len()];
        for col in 0..n {
            let span = pattern.col_ptr()[col]..pattern.col_ptr()[col + 1];
            for (value, &row) in packed[span.clone()]
                .iter_mut()
                .zip(&pattern.row_idx()[span])
            {
                *value = if row == col { n as f64 } else { 1.0 };
            }
        }
        let natural: Vec<usize> = (0..n).collect();
        let ordered = minimum_degree_order(&pattern);
        let natural_fill = factor(&pattern, &packed, &natural, 1.0).unwrap().nnz();
        let ordered_fill = factor(&pattern, &packed, &ordered, 1.0).unwrap().nnz();
        assert!(
            ordered_fill < natural_fill,
            "ordering must reduce fill: {ordered_fill} vs {natural_fill}"
        );
        // The hub survives into the trailing 2x2, where it ties with the last
        // leaf on degree; which of the two goes first costs no fill either way.
        let hub_position = ordered.iter().position(|&v| v == 0).unwrap();
        assert!(
            hub_position >= n - 2,
            "the hub was eliminated at {hub_position}"
        );
    }
}
