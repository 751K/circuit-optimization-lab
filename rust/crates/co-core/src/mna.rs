//! Dense MNA primitives shared by the Rust solver paths.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub kind: i64,
    pub reference: usize,
    pub value: f64,
}

impl Term {
    pub fn resolve(self, state: &[f64], inputs: &[f64]) -> Option<f64> {
        match self.kind {
            0 => state.get(self.reference).copied(),
            1 => inputs.get(self.reference).copied(),
            _ => Some(self.value),
        }
    }

    /// Validate a compiled terminal before it reaches an indexing hot path.
    pub fn is_valid(self, state_size: usize, allow_input: bool) -> bool {
        match self.kind {
            0 => self.reference < state_size,
            1 => allow_input,
            2 => true,
            _ => false,
        }
    }
}

/// Size at or above which a system stores its Jacobian sparsely.
///
/// Below this, dense wins: the matrix fits in cache, the triple loop
/// vectorises, and the symbolic analysis would not pay for itself. Above it
/// the `n^3` term takes over — on the 5119-row extracted ADC that motivated
/// the sparse path, dense factorisation measured 815 ms against 0.97 ms
/// sparse. The threshold sits well above the amplifier-sized circuits whose
/// numerics are pinned by existing tests, so their arithmetic is untouched.
pub const SPARSE_THRESHOLD: usize = 256;

#[derive(Debug)]
pub struct DenseSystem {
    size: usize,
    pub residual: Vec<f64>,
    /// Dense storage. Empty when the system is in sparse mode.
    pub jacobian: Vec<f64>,
    sparse: Option<crate::sparse::SparseJacobian>,
    /// Per row, the largest single contribution added through
    /// [`DenseSystem::add_residual`] / [`DenseSystem::note_row_scale`] since
    /// the last clear: the reference a relative residual tolerance scales
    /// with. Empty (and never touched) unless [`DenseSystem::track_row_scale`]
    /// turned it on.
    pub row_scale: Vec<f64>,
    /// Device-private unknowns condensed out of the dense factorisation (see
    /// [`DenseSystem::set_private_groups`]); `None` solves the full matrix.
    condensation: Option<Box<Condensation>>,
    /// Power-of-two row and column scales of the last full dense
    /// factorisation (see [`DenseSystem::equilibrate`]).
    row_equilibration: Vec<f64>,
    column_equilibration: Vec<f64>,
}

/// Componentwise backward error a condensed solve must reach to be used:
/// `|J x + r|_i <= tol * (|J| |x| + |r|)_i` for every row `i` (Oettli and
/// Prager). A few hundred ulps -- what a stable partial-pivot LU delivers on
/// these systems, row by row. Componentwise rather than normwise because it
/// is invariant under scaling any row or column: a normwise bound is
/// dominated by the largest entries, so an unknown written in small units
/// (large column entries) loosens the test for every other unknown, and the
/// units a device model happens to choose would decide which answers pass.
const CONDENSED_BACKWARD_ERROR: f64 = 1e-13;

/// One device's private unknowns -- rows and columns no element but this
/// device touches -- and the device's other unknowns they couple to.
#[derive(Clone, Debug, PartialEq)]
pub struct PrivateGroup {
    pub private: Vec<usize>,
    pub ports: Vec<usize>,
}

impl PrivateGroup {
    /// The private groups a structural pattern implies, without knowing the
    /// device family: `candidates` (a compact model's internal unknowns) split
    /// into the connected components of the entries among them -- one per
    /// device -- and each component's ports are the other unknowns its rows
    /// and columns touch. `entries` are `(row, column)` structural nonzeros
    /// of every matrix the system will be built from.
    pub fn from_pattern(
        size: usize,
        entries: &[(usize, usize)],
        candidates: std::ops::Range<usize>,
    ) -> Vec<PrivateGroup> {
        let candidates = candidates.start.min(size)..candidates.end.min(size);
        if candidates.is_empty() {
            return Vec::new();
        }
        let inside = |i: usize| candidates.contains(&i);
        let mut parent: Vec<usize> = (0..size).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for &(row, col) in entries {
            if row < size && col < size && inside(row) && inside(col) {
                let (a, b) = (find(&mut parent, row), find(&mut parent, col));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        // Components in order of their smallest member.
        let mut slot = vec![usize::MAX; size];
        let mut groups: Vec<PrivateGroup> = Vec::new();
        for i in candidates.clone() {
            let root = find(&mut parent, i);
            if slot[root] == usize::MAX {
                slot[root] = groups.len();
                groups.push(PrivateGroup {
                    private: Vec::new(),
                    ports: Vec::new(),
                });
            }
            groups[slot[root]].private.push(i);
        }
        for &(row, col) in entries {
            if row >= size || col >= size || inside(row) == inside(col) {
                continue;
            }
            let (member, port) = if inside(row) { (row, col) } else { (col, row) };
            let root = find(&mut parent, member);
            groups[slot[root]].ports.push(port);
        }
        for group in &mut groups {
            group.ports.sort_unstable();
            group.ports.dedup();
        }
        groups
    }
}

/// Static condensation of the private groups: each group's block is factored
/// on its own and folded onto its ports as a Schur complement, the outer
/// unknowns are factored densely, and the private ones are back-substituted.
/// Exact -- the elimination order a sparse solver would choose -- but the
/// dense factorisation runs on the outer unknowns only.
#[derive(Debug)]
struct Condensation {
    outer: Vec<usize>,
    /// Full index -> position in `outer` (`usize::MAX` when private).
    position: Vec<usize>,
    groups: Vec<PrivateGroup>,
    factors: Vec<GroupFactors>,
    reduced: Vec<f64>,
    reduced_pivots: Vec<usize>,
    /// The factored matrix's nonzeros by row (compressed rows: `row_start`,
    /// then column and value), what the backward-error check multiplies by:
    /// a condensed system is sparse by construction (each device's private
    /// block touches only its ports), so the check costs its nonzeros rather
    /// than `size^2` per right-hand side.
    row_start: Vec<usize>,
    row_columns: Vec<usize>,
    row_values: Vec<f64>,
    /// Whether the last `factor_neg_rhs` used the condensed factors (false:
    /// a private block was singular and the full matrix was factored).
    active: bool,
}

#[derive(Debug, Default)]
struct GroupFactors {
    lu: Vec<f64>,
    pivots: Vec<usize>,
    /// `Y_pp^-1 Y_pq`, row-major `p x q`.
    coupling: Vec<f64>,
    /// `Y_qp`, row-major `q x p`.
    port_rows: Vec<f64>,
}

impl Condensation {
    fn new(size: usize, groups: Vec<PrivateGroup>) -> Option<Self> {
        let mut position = vec![0usize; size];
        let mut private = vec![false; size];
        for group in &groups {
            for &i in &group.private {
                if i >= size || private[i] {
                    return None;
                }
                private[i] = true;
            }
            if group.ports.iter().any(|&j| j >= size) {
                return None;
            }
        }
        let mut outer = Vec::with_capacity(size);
        for index in 0..size {
            if private[index] {
                position[index] = usize::MAX;
            } else {
                position[index] = outer.len();
                outer.push(index);
            }
        }
        if outer.is_empty() || outer.len() == size {
            return None;
        }
        let m = outer.len();
        let factors = groups.iter().map(|_| GroupFactors::default()).collect();
        Some(Self {
            outer,
            position,
            groups,
            factors,
            reduced: vec![0.0; m * m],
            reduced_pivots: vec![0; m],
            row_start: Vec::with_capacity(size + 1),
            row_columns: Vec::new(),
            row_values: Vec::new(),
            active: false,
        })
    }

    /// Factor `jacobian` (row-major, `size x size`, left untouched) and solve
    /// `jacobian * x = -rhs` in place. False, with `rhs` unchanged, if any
    /// block is singular or the answer fails [`Condensation::solve_checked`].
    fn factor_neg_rhs(&mut self, jacobian: &[f64], size: usize, rhs: &mut [f64]) -> bool {
        self.active = false;
        let m = self.outer.len();
        let at = |r: usize, c: usize| jacobian[r * size + c];
        for (r, &i) in self.outer.iter().enumerate() {
            for (c, &j) in self.outer.iter().enumerate() {
                self.reduced[r * m + c] = at(i, j);
            }
        }
        let mut column = Vec::new();
        for (group, f) in self.groups.iter().zip(self.factors.iter_mut()) {
            let p = group.private.len();
            let q = group.ports.len();
            f.lu.clear();
            f.lu.extend(
                group
                    .private
                    .iter()
                    .flat_map(|&i| group.private.iter().map(move |&j| (i, j)))
                    .map(|(i, j)| at(i, j)),
            );
            f.pivots.resize(p, 0);
            // Factor Y_pp while solving its first column of -Y_pq; the other
            // columns reuse the factors.
            f.coupling.resize(p * q, 0.0);
            column.clear();
            column.resize(p, 0.0);
            for c in 0..q {
                for (k, &i) in group.private.iter().enumerate() {
                    column[k] = -at(i, group.ports[c]);
                }
                let ok = if c == 0 {
                    factor_dense_neg_rhs_in_place(&mut f.lu, &mut column, &mut f.pivots)
                } else {
                    solve_dense_lu_neg_rhs_in_place(&f.lu, &f.pivots, &mut column)
                };
                if !ok {
                    return false;
                }
                for (k, value) in column.iter().enumerate() {
                    f.coupling[k * q + c] = *value;
                }
            }
            if q == 0 {
                column.fill(0.0);
                if !factor_dense_neg_rhs_in_place(&mut f.lu, &mut column, &mut f.pivots) {
                    return false;
                }
            }
            f.port_rows.clear();
            f.port_rows.extend(
                group
                    .ports
                    .iter()
                    .flat_map(|&j| group.private.iter().map(move |&k| (j, k)))
                    .map(|(j, k)| at(j, k)),
            );
            // Schur complement onto the ports: Y_qq -= Y_qp (Y_pp^-1 Y_pq).
            for (a, &port_row) in group.ports.iter().enumerate() {
                let row = self.position[port_row];
                for (b, &port_col) in group.ports.iter().enumerate() {
                    let mut sum = 0.0;
                    for k in 0..p {
                        sum += f.port_rows[a * p + k] * f.coupling[k * q + b];
                    }
                    self.reduced[row * m + self.position[port_col]] -= sum;
                }
            }
        }
        let mut reduced_rhs = vec![0.0; m];
        if !factor_dense_neg_rhs_in_place(
            &mut self.reduced,
            &mut reduced_rhs,
            &mut self.reduced_pivots,
        ) {
            return false;
        }
        self.row_start.clear();
        self.row_columns.clear();
        self.row_values.clear();
        self.row_start.push(0);
        for line in jacobian.chunks_exact(size) {
            for (column, &value) in line.iter().enumerate() {
                if value != 0.0 {
                    self.row_columns.push(column);
                    self.row_values.push(value);
                }
            }
            self.row_start.push(self.row_columns.len());
        }
        self.active = true;
        self.solve_checked(rhs)
    }

    /// Solve `jacobian * x = -rhs` in place against the stored factors, then
    /// check the answer against `jacobian` itself: one step of iterative
    /// refinement when the componentwise backward error is above
    /// [`CONDENSED_BACKWARD_ERROR`], and false if it still is. A private block
    /// pivots only inside itself, so this is what guarantees the condensed
    /// answer is as good as a full partial-pivot LU's -- or is not used. On
    /// false `rhs` is left as it came in.
    fn solve_checked(&self, rhs: &mut [f64]) -> bool {
        let original = rhs.to_vec();
        let solved = self.solve_refined(&original, rhs);
        if !solved {
            rhs.copy_from_slice(&original);
        }
        solved
    }

    fn solve_refined(&self, original: &[f64], rhs: &mut [f64]) -> bool {
        if !self.solve_neg_rhs(rhs) {
            return false;
        }
        let mut defect = original.to_vec();
        for attempt in 0..2 {
            // defect = J x + r (zero for an exact solve of J x = -r), checked
            // row by row against that row's own |J| |x| + |r| -- over the
            // row's nonzeros, in column order (a zero entry adds nothing).
            defect.copy_from_slice(original);
            let mut stable = true;
            for (row, d) in defect.iter_mut().enumerate() {
                let span = self.row_start[row]..self.row_start[row + 1];
                let mut sum = 0.0;
                let mut bound = original[row].abs();
                for (a, &column) in self.row_values[span.clone()]
                    .iter()
                    .zip(&self.row_columns[span])
                {
                    let term = a * rhs[column];
                    sum += term;
                    bound += term.abs();
                }
                *d += sum;
                stable &= d.abs() <= CONDENSED_BACKWARD_ERROR * bound;
            }
            if stable {
                return true;
            }
            if attempt == 1 {
                return false;
            }
            // J dx = -defect, x += dx.
            if !self.solve_neg_rhs(&mut defect) {
                return false;
            }
            for (x, dx) in rhs.iter_mut().zip(&defect) {
                *x += dx;
            }
        }
        false
    }

    /// [`Condensation::solve_checked`] for `columns` right-hand sides at
    /// once (`rhs` row-major `size x columns`): every column is solved and
    /// checked componentwise, the block refined once if any column misses
    /// [`CONDENSED_BACKWARD_ERROR`], and false (with `rhs` unchanged) if one
    /// still does.
    fn solve_columns_checked(&self, rhs: &mut [f64], columns: usize) -> bool {
        let original = rhs.to_vec();
        let solved = self.solve_columns_refined(&original, rhs, columns);
        if !solved {
            rhs.copy_from_slice(&original);
        }
        solved
    }

    fn solve_columns_refined(&self, original: &[f64], rhs: &mut [f64], columns: usize) -> bool {
        if !self.solve_columns(rhs, columns) {
            return false;
        }
        let mut defect = original.to_vec();
        let mut bound = vec![0.0; columns];
        for attempt in 0..2 {
            defect.copy_from_slice(original);
            let mut stable = true;
            for (row, d) in defect.chunks_exact_mut(columns).enumerate() {
                let span = self.row_start[row]..self.row_start[row + 1];
                for (b, r) in bound.iter_mut().zip(&original[row * columns..]) {
                    *b = r.abs();
                }
                for (a, &column) in self.row_values[span.clone()]
                    .iter()
                    .zip(&self.row_columns[span])
                {
                    let x = &rhs[column * columns..(column + 1) * columns];
                    for ((dv, b), xv) in d.iter_mut().zip(bound.iter_mut()).zip(x) {
                        let term = a * xv;
                        *dv += term;
                        *b += term.abs();
                    }
                }
                for (dv, b) in d.iter().zip(&bound) {
                    stable &= dv.abs() <= CONDENSED_BACKWARD_ERROR * b;
                }
            }
            if stable {
                return true;
            }
            if attempt == 1 {
                return false;
            }
            if !self.solve_columns(&mut defect, columns) {
                return false;
            }
            for (x, dx) in rhs.iter_mut().zip(&defect) {
                *x += dx;
            }
        }
        false
    }

    /// [`Condensation::solve_neg_rhs`] for `columns` right-hand sides at once
    /// (`rhs` row-major `size x columns`).
    fn solve_columns(&self, rhs: &mut [f64], columns: usize) -> bool {
        let row = |data: &[f64], i: usize| data[i * columns..(i + 1) * columns].to_vec();
        let m = self.outer.len();
        let mut reduced_rhs = vec![0.0; m * columns];
        for (r, &i) in self.outer.iter().enumerate() {
            reduced_rhs[r * columns..(r + 1) * columns].copy_from_slice(&row(rhs, i));
        }
        let mut private_solutions: Vec<Vec<f64>> = Vec::with_capacity(self.groups.len());
        for (group, f) in self.groups.iter().zip(&self.factors) {
            let p = group.private.len();
            let mut z = vec![0.0; p * columns];
            for (k, &i) in group.private.iter().enumerate() {
                z[k * columns..(k + 1) * columns]
                    .copy_from_slice(&rhs[i * columns..(i + 1) * columns]);
            }
            if !solve_dense_lu_neg_columns_in_place(&f.lu, &f.pivots, &mut z, columns) {
                return false;
            }
            for (a, &port) in group.ports.iter().enumerate() {
                let target = self.position[port] * columns;
                for k in 0..p {
                    let y = f.port_rows[a * p + k];
                    if y != 0.0 {
                        let zk = &z[k * columns..(k + 1) * columns];
                        for (o, v) in reduced_rhs[target..target + columns].iter_mut().zip(zk) {
                            *o += y * v;
                        }
                    }
                }
            }
            private_solutions.push(z);
        }
        if !solve_dense_lu_neg_columns_in_place(
            &self.reduced,
            &self.reduced_pivots,
            &mut reduced_rhs,
            columns,
        ) {
            return false;
        }
        for (r, &i) in self.outer.iter().enumerate() {
            rhs[i * columns..(i + 1) * columns]
                .copy_from_slice(&reduced_rhs[r * columns..(r + 1) * columns]);
        }
        for ((group, f), z) in self
            .groups
            .iter()
            .zip(&self.factors)
            .zip(&private_solutions)
        {
            let q = group.ports.len();
            for (k, &i) in group.private.iter().enumerate() {
                let mut value = z[k * columns..(k + 1) * columns].to_vec();
                for (c, &port) in group.ports.iter().enumerate() {
                    let coupling = f.coupling[k * q + c];
                    if coupling != 0.0 {
                        let xq = &rhs[port * columns..(port + 1) * columns];
                        for (o, v) in value.iter_mut().zip(xq) {
                            *o -= coupling * v;
                        }
                    }
                }
                rhs[i * columns..(i + 1) * columns].copy_from_slice(&value);
            }
        }
        rhs.iter().all(|value| value.is_finite())
    }

    /// Solve `jacobian * x = -rhs` in place against the stored factors.
    fn solve_neg_rhs(&self, rhs: &mut [f64]) -> bool {
        // z_p = Y_pp^-1 (-r_p): the private solve with the ports held at zero,
        // every group's `z_p` back to back in one buffer.
        let mut private_solutions = Vec::with_capacity(self.position.len() - self.outer.len());
        let mut reduced_rhs: Vec<f64> = self.outer.iter().map(|&i| rhs[i]).collect();
        for (group, f) in self.groups.iter().zip(&self.factors) {
            let p = group.private.len();
            let start = private_solutions.len();
            private_solutions.extend(group.private.iter().map(|&i| rhs[i]));
            let z = &mut private_solutions[start..];
            if !solve_dense_lu_neg_rhs_in_place(&f.lu, &f.pivots, z) {
                return false;
            }
            // -r_q -= Y_qp z_p  <=>  r_q += Y_qp z_p.
            for (a, &port) in group.ports.iter().enumerate() {
                let row = &f.port_rows[a * p..(a + 1) * p];
                let sum: f64 = row.iter().zip(z.iter()).map(|(y, v)| y * v).sum();
                reduced_rhs[self.position[port]] += sum;
            }
        }
        if !solve_dense_lu_neg_rhs_in_place(&self.reduced, &self.reduced_pivots, &mut reduced_rhs) {
            return false;
        }
        for (r, &i) in self.outer.iter().enumerate() {
            rhs[i] = reduced_rhs[r];
        }
        // x_p = z_p - (Y_pp^-1 Y_pq) x_q.
        let mut offset = 0;
        for (group, f) in self.groups.iter().zip(&self.factors) {
            let q = group.ports.len();
            let z = &private_solutions[offset..offset + group.private.len()];
            offset += group.private.len();
            for (k, &i) in group.private.iter().enumerate() {
                let mut value = z[k];
                for (c, &port) in group.ports.iter().enumerate() {
                    value -= f.coupling[k * q + c] * rhs[port];
                }
                rhs[i] = value;
            }
        }
        rhs.iter().all(|value| value.is_finite())
    }
}

impl DenseSystem {
    /// Dense storage regardless of size — the historical constructor.
    pub fn new(size: usize) -> Self {
        Self {
            size,
            residual: vec![0.0; size],
            jacobian: vec![0.0; size * size],
            sparse: None,
            row_scale: Vec::new(),
            condensation: None,
            row_equilibration: vec![1.0; size],
            column_equilibration: vec![1.0; size],
        }
    }

    /// Pick dense or sparse storage by size (see [`SPARSE_THRESHOLD`]).
    ///
    /// Callers that reach into `jacobian` directly — the explicit
    /// factor/solve-LU pair — must keep using [`DenseSystem::new`]; this
    /// constructor is for the ones that stamp and then call
    /// [`DenseSystem::solve_neg_rhs`].
    pub fn new_auto(size: usize) -> Self {
        if size < SPARSE_THRESHOLD {
            return Self::new(size);
        }
        Self {
            size,
            residual: vec![0.0; size],
            jacobian: Vec::new(),
            sparse: Some(crate::sparse::SparseJacobian::new(size)),
            row_scale: Vec::new(),
            condensation: None,
            row_equilibration: Vec::new(),
            column_equilibration: Vec::new(),
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn is_sparse(&self) -> bool {
        self.sparse.is_some()
    }

    /// Condense these device-private unknowns out of every dense solve. Each
    /// group's `private` unknowns must be touched by no element other than
    /// the one device whose `ports` they couple to. Ignored in sparse mode,
    /// whose own ordering already eliminates them cheaply.
    pub fn set_private_groups(&mut self, groups: Vec<PrivateGroup>) {
        self.condensation = if self.sparse.is_none() && !groups.is_empty() {
            Condensation::new(self.size, groups).map(Box::new)
        } else {
            None
        };
    }

    /// Record, per row, the largest single residual contribution (see
    /// [`DenseSystem::row_scale`]).
    pub fn track_row_scale(&mut self) {
        self.row_scale = vec![0.0; self.size];
    }

    /// Add one contribution to a residual row.
    #[inline]
    pub fn add_residual(&mut self, row: usize, value: f64) {
        self.residual[row] += value;
        self.note_row_scale(row, value.abs());
    }

    /// Widen a row's scale without touching its residual, for a row whose
    /// contributions are added as one combined value.
    #[inline]
    pub fn note_row_scale(&mut self, row: usize, magnitude: f64) {
        if let Some(scale) = self.row_scale.get_mut(row) {
            *scale = scale.max(magnitude);
        }
    }

    #[inline]
    pub fn add_jacobian(&mut self, row: usize, col: usize, value: f64) {
        match &mut self.sparse {
            Some(sparse) => sparse.add(row, col, value),
            None => self.jacobian[row * self.size + col] += value,
        }
    }

    /// Zero the residual and the Jacobian for the next stamp pass.
    ///
    /// In sparse mode this keeps the learned pattern, so only the values are
    /// touched — and it is the only way to clear a sparse system, since its
    /// `jacobian` field is empty by design.
    pub fn clear(&mut self) {
        self.residual.fill(0.0);
        self.row_scale.fill(0.0);
        match &mut self.sparse {
            Some(sparse) => sparse.clear(),
            None => self.jacobian.fill(0.0),
        }
    }

    /// Factor the Jacobian and solve `jacobian * x = -residual` in place,
    /// retaining the factors for [`DenseSystem::solve_with_factors`].
    ///
    /// `pivots` is used only by the dense path, which records its row
    /// interchanges there; the sparse path keeps its own factors internally.
    /// Both leave the caller able to solve a second right-hand side against
    /// the same matrix without stamping or factoring again — what an adaptive
    /// step needs for its truncation-error estimate.
    pub fn factor_neg_rhs(&mut self, pivots: &mut [usize], pivot_tolerance: f64) -> bool {
        match &mut self.sparse {
            Some(sparse) => sparse.solve_neg_rhs(&mut self.residual, pivot_tolerance),
            None => {
                if self.solve_condensed() {
                    return true;
                }
                self.equilibrate();
                let solved =
                    factor_dense_neg_rhs_in_place(&mut self.jacobian, &mut self.residual, pivots);
                self.unscale_solution();
                solved
            }
        }
    }

    /// Solve `rhs` against the factors [`DenseSystem::factor_neg_rhs`] left.
    pub fn solve_with_factors(&self, pivots: &[usize], rhs: &mut [f64]) -> bool {
        match &self.sparse {
            Some(sparse) => sparse.solve_with_factors(rhs),
            None => match &self.condensation {
                Some(c) if c.active => c.solve_checked(rhs),
                _ => {
                    for (value, scale) in rhs.iter_mut().zip(&self.row_equilibration) {
                        *value *= scale;
                    }
                    let solved = solve_dense_lu_neg_rhs_in_place(&self.jacobian, pivots, rhs);
                    for (value, scale) in rhs.iter_mut().zip(&self.column_equilibration) {
                        *value *= scale;
                    }
                    solved
                }
            },
        }
    }

    /// [`DenseSystem::solve_with_factors`] for `columns` right-hand sides at
    /// once: `rhs` is row-major `size x columns` and holds `X` on return
    /// (`jacobian * X = -rhs`). The condensed path checks every column's
    /// componentwise backward error, as the single solve does.
    pub fn solve_columns_with_factors(
        &self,
        pivots: &[usize],
        rhs: &mut [f64],
        columns: usize,
    ) -> bool {
        if columns == 0 || rhs.len() != self.size * columns {
            return columns == 0 && rhs.is_empty();
        }
        match &self.sparse {
            Some(sparse) => {
                let mut column = vec![0.0; self.size];
                for c in 0..columns {
                    for (i, v) in column.iter_mut().enumerate() {
                        *v = rhs[i * columns + c];
                    }
                    if !sparse.solve_with_factors(&mut column) {
                        return false;
                    }
                    for (i, v) in column.iter().enumerate() {
                        rhs[i * columns + c] = *v;
                    }
                }
                true
            }
            None => match &self.condensation {
                Some(c) if c.active => c.solve_columns_checked(rhs, columns),
                _ => {
                    for (line, scale) in rhs.chunks_exact_mut(columns).zip(&self.row_equilibration)
                    {
                        for value in line.iter_mut() {
                            *value *= scale;
                        }
                    }
                    let solved =
                        solve_dense_lu_neg_columns_in_place(&self.jacobian, pivots, rhs, columns);
                    for (line, scale) in rhs
                        .chunks_exact_mut(columns)
                        .zip(&self.column_equilibration)
                    {
                        for value in line.iter_mut() {
                            *value *= scale;
                        }
                    }
                    solved
                }
            },
        }
    }

    /// Solve `jacobian * x = -residual`, leaving the solution in `residual`.
    ///
    /// Dispatches to the dense or sparse factorisation. `pivot_tolerance`
    /// applies only to the sparse path, where preferring the diagonal buys
    /// sparsity; the dense path is strict partial pivoting on the
    /// equilibrated matrix.
    pub fn solve_neg_rhs(&mut self, pivot_tolerance: f64) -> bool {
        match &mut self.sparse {
            Some(sparse) => sparse.solve_neg_rhs(&mut self.residual, pivot_tolerance),
            None => {
                if self.solve_condensed() {
                    return true;
                }
                self.equilibrate();
                let solved = solve_dense_neg_rhs_in_place(&mut self.jacobian, &mut self.residual);
                self.unscale_solution();
                solved
            }
        }
    }

    /// The condensed solve (see [`Condensation`]), leaving `residual`
    /// untouched and the condensation inactive when it is not used.
    fn solve_condensed(&mut self) -> bool {
        let Some(c) = &mut self.condensation else {
            return false;
        };
        if c.factor_neg_rhs(&self.jacobian, self.size, &mut self.residual) {
            return true;
        }
        c.active = false;
        false
    }

    /// Equilibrate the dense Jacobian and residual in place before a full
    /// factorisation: `J <- R J C`, `r <- R r`, with `R` and `C` diagonal
    /// powers of two (so the scaling itself is exact) that bring every row's,
    /// then every column's, largest entry into `[1, 2)` -- LAPACK `dgeequ`'s
    /// scaling. Partial pivoting then compares entries in the matrix's own
    /// proportions rather than in whatever units each equation and unknown
    /// happens to be written in (volts, amperes, a device's scaled `ddt`
    /// variables). The scaled system's solution is `C^-1 x`;
    /// [`DenseSystem::unscale_solution`] maps it back.
    fn equilibrate(&mut self) {
        let n = self.size;
        for ((line, scale), residual) in self
            .jacobian
            .chunks_exact_mut(n)
            .zip(self.row_equilibration.iter_mut())
            .zip(self.residual.iter_mut())
        {
            *scale = power_of_two_reciprocal(line.iter().fold(0.0f64, |m, v| m.max(v.abs())));
            for value in line.iter_mut() {
                *value *= *scale;
            }
            *residual *= *scale;
        }
        let columns = &mut self.column_equilibration;
        columns.fill(0.0);
        for line in self.jacobian.chunks_exact(n) {
            for (largest, value) in columns.iter_mut().zip(line) {
                *largest = largest.max(value.abs());
            }
        }
        for scale in columns.iter_mut() {
            *scale = power_of_two_reciprocal(*scale);
        }
        for line in self.jacobian.chunks_exact_mut(n) {
            for (value, scale) in line.iter_mut().zip(columns.iter()) {
                *value *= scale;
            }
        }
    }

    /// Map the equilibrated system's solution back to the unknowns' own
    /// units: `x = C y`.
    fn unscale_solution(&mut self) {
        for (value, scale) in self.residual.iter_mut().zip(&self.column_equilibration) {
            *value *= scale;
        }
    }

    pub fn stamp_gmin(&mut self, state: &[f64], node_count: usize, gmin: f64) {
        for (row, voltage) in state.iter().copied().take(node_count).enumerate() {
            self.residual[row] -= voltage * gmin;
            self.add_jacobian(row, row, -gmin);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_resistor(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        ai: Option<usize>,
        bi: Option<usize>,
        conductance: f64,
    ) -> bool {
        let Some(va) = a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = b.resolve(state, inputs) else {
            return false;
        };
        let current = (va - vb) * conductance;
        if let Some(row) = ai {
            self.residual[row] -= current;
            self.add_jacobian(row, row, -conductance);
            if let Some(col) = bi {
                self.add_jacobian(row, col, conductance);
            }
        }
        if let Some(row) = bi {
            self.residual[row] += current;
            self.add_jacobian(row, row, -conductance);
            if let Some(col) = ai {
                self.add_jacobian(row, col, conductance);
            }
        }
        true
    }

    pub fn stamp_current_source(&mut self, pi: Option<usize>, qi: Option<usize>, value: f64) {
        if let Some(row) = pi {
            self.residual[row] -= value;
        }
        if let Some(row) = qi {
            self.residual[row] += value;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_capacitor(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        ai: Option<usize>,
        bi: Option<usize>,
        capacitance: f64,
        inv_h: f64,
        bdf: [f64; 3],
        previous_dv: f64,
        previous2_dv: f64,
    ) -> bool {
        let Some(va) = a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = b.resolve(state, inputs) else {
            return false;
        };
        let current = capacitance
            * inv_h
            * (bdf[0] * (va - vb) + bdf[1] * previous_dv + bdf[2] * previous2_dv);
        let gc = bdf[0] * capacitance * inv_h;
        if let Some(row) = ai {
            self.residual[row] -= current;
            self.add_jacobian(row, row, -gc);
            if let Some(col) = bi {
                self.add_jacobian(row, col, gc);
            }
        }
        if let Some(row) = bi {
            self.residual[row] += current;
            self.add_jacobian(row, row, -gc);
            if let Some(col) = ai {
                self.add_jacobian(row, col, gc);
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_voltage_source(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        pi: Option<usize>,
        qi: Option<usize>,
        branch: usize,
        emf: f64,
    ) -> bool {
        let Some(va) = a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = b.resolve(state, inputs) else {
            return false;
        };
        let branch_current = state[branch];
        if let Some(row) = pi {
            self.residual[row] -= branch_current;
            self.add_jacobian(row, branch, -1.0);
            self.add_jacobian(branch, row, 1.0);
        }
        if let Some(row) = qi {
            self.residual[row] += branch_current;
            self.add_jacobian(row, branch, 1.0);
            self.add_jacobian(branch, row, -1.0);
        }
        self.residual[branch] = va - vb - emf;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_vcvs(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        cp: Term,
        cn: Term,
        pi: Option<usize>,
        qi: Option<usize>,
        cpi: Option<usize>,
        cni: Option<usize>,
        branch: usize,
        mu: f64,
    ) -> bool {
        if !self.stamp_voltage_source(state, inputs, a, b, pi, qi, branch, 0.0) {
            return false;
        }
        let Some(vcp) = cp.resolve(state, inputs) else {
            return false;
        };
        let Some(vcn) = cn.resolve(state, inputs) else {
            return false;
        };
        self.residual[branch] -= mu * (vcp - vcn);
        if let Some(col) = cpi {
            self.add_jacobian(branch, col, -mu);
        }
        if let Some(col) = cni {
            self.add_jacobian(branch, col, mu);
        }
        true
    }

    pub fn stamp_cccs(
        &mut self,
        state: &[f64],
        pi: Option<usize>,
        qi: Option<usize>,
        control_branch: usize,
        beta: f64,
    ) {
        let current = beta * state[control_branch];
        if let Some(row) = pi {
            self.residual[row] += current;
            self.add_jacobian(row, control_branch, beta);
        }
        if let Some(row) = qi {
            self.residual[row] -= current;
            self.add_jacobian(row, control_branch, -beta);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stamp_ccvs(
        &mut self,
        state: &[f64],
        inputs: &[f64],
        a: Term,
        b: Term,
        pi: Option<usize>,
        qi: Option<usize>,
        branch: usize,
        control_branch: usize,
        gamma: f64,
    ) -> bool {
        if !self.stamp_voltage_source(state, inputs, a, b, pi, qi, branch, 0.0) {
            return false;
        }
        self.residual[branch] -= gamma * state[control_branch];
        self.add_jacobian(branch, control_branch, -gamma);
        true
    }
}

/// `2^-e` for `2^e <= |value| < 2^(e+1)`: the power of two that brings
/// `|value|` into `[1, 2)`, or `1` for a zero, subnormal or non-finite value.
fn power_of_two_reciprocal(value: f64) -> f64 {
    if !value.is_normal() {
        return 1.0;
    }
    // The biased exponent field holds `e + 1023`, so `2^-e` has biased
    // exponent `2046 - (e + 1023)`; clamped to stay a normal number.
    let biased = ((value.to_bits() >> 52) & 0x7ff) as i64;
    f64::from_bits(((2046 - biased).clamp(1, 2046) as u64) << 52)
}

/// Solve `matrix * x = -rhs` using the historical in-place GEPP algorithm.
pub fn solve_dense_neg_rhs_in_place(matrix: &mut [f64], rhs: &mut [f64]) -> bool {
    let n = rhs.len();
    if matrix.len() != n * n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = -*value;
    }
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = matrix[k * n + k].abs();
        for row in (k + 1)..n {
            let value = matrix[row * n + k].abs();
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
            if factor != 0.0 {
                matrix[row * n + k] = 0.0;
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
        if diagonal == 0.0 || !diagonal.is_finite() {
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
pub fn factor_dense_neg_rhs_in_place(
    matrix: &mut [f64],
    rhs: &mut [f64],
    pivots: &mut [usize],
) -> bool {
    let n = rhs.len();
    if matrix.len() != n * n || pivots.len() != n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = -*value;
    }
    for k in 0..n {
        let mut pivot = k;
        let mut pivot_abs = matrix[k * n + k].abs();
        for row in (k + 1)..n {
            let value = matrix[row * n + k].abs();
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
            rhs.swap(k, pivot);
        }
        let diagonal = matrix[k * n + k];
        for row in (k + 1)..n {
            let factor = matrix[row * n + k] / diagonal;
            matrix[row * n + k] = factor;
            if factor != 0.0 {
                for col in (k + 1)..n {
                    matrix[row * n + col] -= factor * matrix[k * n + col];
                }
                rhs[row] -= factor * rhs[k];
            }
        }
    }
    back_substitute_lu(matrix, rhs)
}

/// Solve `LU * x = -rhs` using factors and row pivots retained by
/// [`factor_dense_neg_rhs_in_place`].
pub fn solve_dense_lu_neg_rhs_in_place(lu: &[f64], pivots: &[usize], rhs: &mut [f64]) -> bool {
    let n = rhs.len();
    if lu.len() != n * n || pivots.len() != n {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = -*value;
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
        if value != 0.0 {
            for row in (k + 1)..n {
                rhs[row] -= lu[row * n + k] * value;
            }
        }
    }
    back_substitute_lu(lu, rhs)
}

/// [`solve_dense_lu_neg_rhs_in_place`] for `columns` right-hand sides at
/// once (`rhs` row-major `n x columns`): `LU * X = -rhs`.
pub fn solve_dense_lu_neg_columns_in_place(
    lu: &[f64],
    pivots: &[usize],
    rhs: &mut [f64],
    columns: usize,
) -> bool {
    let n = pivots.len();
    if lu.len() != n * n || rhs.len() != n * columns {
        return false;
    }
    for value in rhs.iter_mut() {
        *value = -*value;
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
            if factor != 0.0 {
                for (o, v) in line.iter_mut().zip(source) {
                    *o -= factor * v;
                }
            }
        }
    }
    for row in (0..n).rev() {
        let diagonal = lu[row * n + row];
        if diagonal == 0.0 || !diagonal.is_finite() {
            return false;
        }
        let (head, tail) = rhs.split_at_mut((row + 1) * columns);
        let target = &mut head[row * columns..];
        for (offset, line) in tail.chunks_exact(columns).enumerate() {
            let u = lu[row * n + row + 1 + offset];
            if u != 0.0 {
                for (o, v) in target.iter_mut().zip(line) {
                    *o -= u * v;
                }
            }
        }
        for value in target.iter_mut() {
            *value /= diagonal;
        }
    }
    rhs.iter().all(|value| value.is_finite())
}

fn back_substitute_lu(lu: &[f64], rhs: &mut [f64]) -> bool {
    let n = rhs.len();
    for row in (0..n).rev() {
        let mut accumulator = rhs[row];
        for col in (row + 1)..n {
            accumulator -= lu[row * n + col] * rhs[col];
        }
        let diagonal = lu[row * n + row];
        if diagonal == 0.0 || !diagonal.is_finite() {
            return false;
        }
        rhs[row] = accumulator / diagonal;
        if !rhs[row].is_finite() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn condensed_private_groups_match_the_full_factorisation() {
        // 7 unknowns: outer {0,1,2}; device A owns {3,4} on ports {0,1};
        // device B owns {5,6} on ports {1,2}.
        let n = 7;
        let mut jac = vec![0.0; n * n];
        let couple = |jac: &mut Vec<f64>, set: &[usize], seed: f64| {
            for (a, &i) in set.iter().enumerate() {
                for (b, &j) in set.iter().enumerate() {
                    let v = ((seed + (a * 5 + b * 3) as f64) * 0.71).sin();
                    jac[i * n + j] += if i == j { 4.0 + v } else { v };
                }
            }
        };
        couple(&mut jac, &[0, 1, 3, 4], 1.0);
        couple(&mut jac, &[1, 2, 5, 6], 2.0);
        jac[2 * n + 2] += 1e-3; // an outer-only element
        jac[2] += 0.3; // (0, 2)
        let residual = vec![0.4, -1.0, 0.25, 0.7, -0.2, 0.05, 1.3];
        let second = vec![-0.3, 0.6, 0.1, 0.0, 0.9, -0.4, 0.2];
        let groups = vec![
            PrivateGroup {
                private: vec![3, 4],
                ports: vec![0, 1],
            },
            PrivateGroup {
                private: vec![5, 6],
                ports: vec![1, 2],
            },
        ];
        let run = |condense: bool| {
            let mut s = DenseSystem::new(n);
            if condense {
                s.set_private_groups(groups.clone());
                assert!(s.condensation.is_some());
            }
            s.jacobian.copy_from_slice(&jac);
            s.residual.copy_from_slice(&residual);
            let mut once = DenseSystem::new(n);
            if condense {
                once.set_private_groups(groups.clone());
            }
            once.jacobian.copy_from_slice(&jac);
            once.residual.copy_from_slice(&residual);
            assert!(once.solve_neg_rhs(1.0));
            let mut pivots = vec![0; n];
            assert!(s.factor_neg_rhs(&mut pivots, 1.0));
            let mut again = second.clone();
            assert!(s.solve_with_factors(&pivots, &mut again));
            // Both right-hand sides as one block (row-major n x 2).
            let mut block: Vec<f64> = residual
                .iter()
                .zip(&second)
                .flat_map(|(a, b)| [*a, *b])
                .collect();
            assert!(s.solve_columns_with_factors(&pivots, &mut block, 2));
            for i in 0..n {
                assert!((block[2 * i + 1] - again[i]).abs() <= 1e-12 * again[i].abs().max(1.0));
            }
            (once.residual.clone(), s.residual.clone(), again)
        };
        let (a1, b1, c1) = run(true);
        let (a0, b0, c0) = run(false);
        for (x, y) in a1
            .iter()
            .chain(&b1)
            .chain(&c1)
            .zip(a0.iter().chain(&b0).chain(&c0))
        {
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{x} vs {y}");
        }
    }

    fn solved(reference: usize) -> Term {
        Term {
            kind: 0,
            reference,
            value: 0.0,
        }
    }

    fn rail(value: f64) -> Term {
        Term {
            kind: 2,
            reference: 0,
            value,
        }
    }

    #[test]
    fn terminal_resolution_covers_all_kinds() {
        let state = [3.0, 4.0];
        let inputs = [5.0];
        assert_eq!(solved(1).resolve(&state, &inputs), Some(4.0));
        assert_eq!(
            Term {
                kind: 1,
                reference: 0,
                value: 0.0
            }
            .resolve(&state, &inputs),
            Some(5.0)
        );
        assert_eq!(rail(6.0).resolve(&state, &inputs), Some(6.0));
    }

    /// Rewriting one unknown and its defining equation in other units (row
    /// times `k`, column over `k`) leaves the dense solve's answer unchanged:
    /// it pivots on the equilibrated matrix. Unscaled, `k = 1e12` would win the
    /// first pivot and the `k = 1e-12` row would never be chosen.
    #[test]
    fn dense_solve_does_not_depend_on_an_unknowns_units() {
        let base = [4.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 5.0];
        let rhs = [1.0, -2.0, 0.5];
        let solve = |k: f64| {
            let mut system = DenseSystem::new(3);
            for row in 0..3 {
                for col in 0..3 {
                    let row_unit = if row == 2 { k } else { 1.0 };
                    let col_unit = if col == 2 { 1.0 / k } else { 1.0 };
                    system.add_jacobian(row, col, base[row * 3 + col] * row_unit * col_unit);
                }
                system.residual[row] = rhs[row] * if row == 2 { k } else { 1.0 };
            }
            let mut pivots = [0; 3];
            assert!(system.factor_neg_rhs(&mut pivots, 1.0));
            let mut x = system.residual.clone();
            x[2] /= k;
            // A second right-hand side through the retained factors.
            let mut again = rhs.to_vec();
            again[2] *= k;
            assert!(system.solve_with_factors(&pivots, &mut again));
            again[2] /= k;
            (x, again)
        };
        let (reference, _) = solve(1.0);
        for k in [1e12, 1e-12, 3.0e7] {
            let (x, again) = solve(k);
            for i in 0..3 {
                let tol = 1e-14 * reference[i].abs().max(1.0);
                assert!((x[i] - reference[i]).abs() < tol, "k={k:e} x{i}");
                assert!((again[i] - reference[i]).abs() < tol, "k={k:e} again x{i}");
            }
        }
    }

    #[test]
    fn gepp_matches_known_solution_and_pivots() {
        let mut matrix = vec![0.0, 2.0, 1.0, 1.0];
        let mut rhs = vec![-4.0, -3.0];
        assert!(solve_dense_neg_rhs_in_place(&mut matrix, &mut rhs));
        assert_eq!(rhs, vec![1.0, 2.0]);
    }

    #[test]
    fn retained_lu_reuses_the_factorization_for_a_second_rhs() {
        let matrix = vec![0.0, 2.0, 1.0, 1.0];
        let mut lu = matrix.clone();
        let mut first_rhs = vec![-4.0, -3.0];
        let mut pivots = vec![0; 2];
        assert!(factor_dense_neg_rhs_in_place(
            &mut lu,
            &mut first_rhs,
            &mut pivots,
        ));
        assert_eq!(first_rhs, vec![1.0, 2.0]);

        let mut expected_matrix = matrix;
        let mut expected = vec![-8.0, -5.0];
        assert!(solve_dense_neg_rhs_in_place(
            &mut expected_matrix,
            &mut expected,
        ));
        let mut reused = vec![-8.0, -5.0];
        assert!(solve_dense_lu_neg_rhs_in_place(&lu, &pivots, &mut reused,));
        assert_eq!(reused, expected);
    }

    /// A retained factorisation whose later steps pivot (a row interchange
    /// after the first column moves rows that already carry multipliers):
    /// every right-hand side solved against it must match a fresh solve.
    #[test]
    fn retained_lu_survives_later_row_interchanges() {
        let n = 5;
        let matrix: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) as f64 * 0.37).sin() + if i % (n + 1) == 0 { 0.1 } else { 0.0 })
            .collect();
        let mut lu = matrix.clone();
        let mut first = vec![0.0; n];
        first[0] = -1.0;
        let mut pivots = vec![0; n];
        assert!(factor_dense_neg_rhs_in_place(
            &mut lu,
            &mut first,
            &mut pivots
        ));
        assert!(pivots.iter().enumerate().skip(1).any(|(k, &p)| p != k));
        for column in 0..n {
            let mut rhs = vec![0.0; n];
            rhs[column] = -1.0;
            assert!(solve_dense_lu_neg_rhs_in_place(&lu, &pivots, &mut rhs));
            for row in 0..n {
                let value: f64 = (0..n).map(|c| matrix[row * n + c] * rhs[c]).sum();
                let want = if row == column { 1.0 } else { 0.0 };
                assert!(
                    (value - want).abs() < 1e-12,
                    "column {column} row {row}: {value}"
                );
            }
        }
    }

    #[test]
    fn private_groups_from_a_pattern_are_its_internal_components() {
        // outer {0, 1, 2}; internal {3, 4} couple to each other and to 0, 1;
        // internal 5 couples to 2 only.
        let entries = [
            (3, 4),
            (4, 3),
            (3, 0),
            (1, 4),
            (5, 2),
            (2, 5),
            (0, 1),
            (5, 5),
        ];
        let groups = PrivateGroup::from_pattern(6, &entries, 3..6);
        assert_eq!(
            groups,
            vec![
                PrivateGroup {
                    private: vec![3, 4],
                    ports: vec![0, 1],
                },
                PrivateGroup {
                    private: vec![5],
                    ports: vec![2],
                },
            ]
        );
        assert!(PrivateGroup::from_pattern(6, &entries, 3..3).is_empty());
    }

    #[test]
    fn passive_stamp_uses_historical_residual_signs() {
        let state = [2.0];
        let mut system = DenseSystem::new(1);
        assert!(system.stamp_resistor(&state, &[], solved(0), rail(0.0), Some(0), None, 0.5));
        system.stamp_current_source(None, Some(0), 0.25);
        assert_eq!(system.residual, vec![-0.75]);
        assert_eq!(system.jacobian, vec![-0.5]);
    }

    #[test]
    fn voltage_source_stamp_builds_augmented_rows() {
        let state = [1.5, -0.2];
        let mut system = DenseSystem::new(2);
        assert!(system.stamp_voltage_source(
            &state,
            &[],
            solved(0),
            rail(0.0),
            Some(0),
            None,
            1,
            1.0,
        ));
        assert_eq!(system.residual, vec![0.2, 0.5]);
        assert_eq!(system.jacobian, vec![0.0, -1.0, 1.0, 0.0]);
    }
}
