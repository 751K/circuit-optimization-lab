//! Linear time-invariant MNA assembly and complex frequency solves.

use crate::{CoreError, mna::Term};
use rayon::prelude::*;
use std::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};

// Rayon task dispatch costs more than the tiny LU for the common 61-point,
// ~10-state sweeps. Use cubic matrix work as a conservative crossover proxy.
const PARALLEL_LTI_WORK_MIN: usize = 1_000_000;

fn use_parallel_frequency_solve(size: usize, frequency_count: usize) -> bool {
    frequency_count > 1
        && frequency_count
            .saturating_mul(size)
            .saturating_mul(size)
            .saturating_mul(size)
            >= PARALLEL_LTI_WORK_MIN
}

#[derive(Clone, Debug)]
pub struct DenseDevice {
    pub terms: Vec<Term>,
    pub conductance: Vec<f64>,
    pub capacitance: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct MosDevice {
    pub drain: Term,
    pub gate: Term,
    pub source: Term,
    pub gm: f64,
    pub gds: f64,
    pub cgs: f64,
    pub cgd: f64,
}

#[derive(Clone, Debug)]
pub struct Branch {
    pub a: Term,
    pub b: Term,
    pub value: f64,
}

#[derive(Clone, Debug)]
pub struct Vccs {
    pub p: Term,
    pub q: Term,
    pub cp: Term,
    pub cn: Term,
    pub gm: f64,
}

#[derive(Clone, Debug)]
pub struct VoltageSource {
    pub p: Term,
    pub q: Term,
    pub branch: usize,
    pub emf_re: f64,
    pub emf_im: f64,
}

#[derive(Clone, Debug)]
pub struct Vcvs {
    pub p: Term,
    pub q: Term,
    pub cp: Term,
    pub cn: Term,
    pub branch: usize,
    pub mu: f64,
}

#[derive(Clone, Debug)]
pub struct Cccs {
    pub p: Term,
    pub q: Term,
    pub control_branch: usize,
    pub beta: f64,
}

#[derive(Clone, Debug)]
pub struct Ccvs {
    pub p: Term,
    pub q: Term,
    pub control_branch: usize,
    pub branch: usize,
    pub gamma: f64,
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub size: usize,
    pub dense_devices: Vec<DenseDevice>,
    pub mos_devices: Vec<MosDevice>,
    pub capacitors: Vec<Branch>,
    pub resistors: Vec<Branch>,
    pub vccs: Vec<Vccs>,
    pub voltage_sources: Vec<VoltageSource>,
    pub vcvs: Vec<Vcvs>,
    pub cccs: Vec<Cccs>,
    pub ccvs: Vec<Ccvs>,
}

#[derive(Clone, Debug)]
pub struct System {
    pub size: usize,
    pub conductance: Vec<f64>,
    pub capacitance: Vec<f64>,
    pub rhs_g: Vec<f64>,
    pub rhs_g_im: Vec<f64>,
    pub rhs_c: Vec<f64>,
    /// Device-private unknowns eliminated block-by-block before the dense
    /// solve (see [`Elimination`]); `None` when no unknown qualifies.
    elimination: Option<Elimination>,
}

/// Unknowns whose rows and columns the assembled matrices touch only inside one
/// dense device's own terms (a compact model's internal nodes). Each such group
/// is eliminated per frequency by its own small LU -- the Schur complement onto
/// the device's remaining terms -- so the dense solve runs on the outer
/// unknowns only, and the private ones are recovered by back-substitution. The
/// transform is exact; it is the elimination order a sparse solver would pick.
#[derive(Clone, Debug)]
struct Elimination {
    /// Kept unknowns, ascending.
    outer: Vec<usize>,
    /// Full index -> position in `outer` (`usize::MAX` for a private unknown).
    position: Vec<usize>,
    groups: Vec<PrivateGroup>,
}

#[derive(Clone, Debug)]
struct PrivateGroup {
    /// Eliminated unknowns (full indices).
    private: Vec<usize>,
    /// The device's kept unknowns the private block couples to (full indices).
    ports: Vec<usize>,
}

impl Elimination {
    fn detect(problem: &Problem, system: &System) -> Option<Self> {
        let size = system.size;
        // How many dense devices list each unknown.
        let mut owners = vec![0usize; size];
        for device in &problem.dense_devices {
            let mut seen: Vec<usize> = device.terms.iter().filter_map(|t| solved(*t)).collect();
            seen.sort_unstable();
            seen.dedup();
            for index in seen {
                owners[index] += 1;
            }
        }
        let nonzero = |row: usize, col: usize| {
            let k = row * size + col;
            system.conductance[k] != 0.0 || system.capacitance[k] != 0.0
        };
        let mut position = vec![0usize; size];
        let mut groups = Vec::new();
        let mut is_private = vec![false; size];
        for device in &problem.dense_devices {
            let mut terms: Vec<usize> = device.terms.iter().filter_map(|t| solved(*t)).collect();
            terms.sort_unstable();
            terms.dedup();
            let mut member = vec![false; size];
            for &index in &terms {
                member[index] = true;
            }
            let private: Vec<usize> = terms
                .iter()
                .copied()
                .filter(|&i| {
                    owners[i] == 1
                        && (0..size).all(|j| member[j] || (!nonzero(i, j) && !nonzero(j, i)))
                })
                .collect();
            if private.is_empty() {
                continue;
            }
            for &i in &private {
                is_private[i] = true;
            }
            let ports = terms
                .iter()
                .copied()
                .filter(|i| !private.contains(i))
                .collect();
            groups.push(PrivateGroup { private, ports });
        }
        if groups.is_empty() {
            return None;
        }
        let mut outer = Vec::with_capacity(size);
        for index in 0..size {
            if is_private[index] {
                position[index] = usize::MAX;
            } else {
                position[index] = outer.len();
                outer.push(index);
            }
        }
        if outer.is_empty() {
            return None;
        }
        Some(Self {
            outer,
            position,
            groups,
        })
    }
}

fn solved(term: Term) -> Option<usize> {
    (term.kind == 0).then_some(term.reference)
}

fn known(term: Term) -> f64 {
    term.value
}

fn add_matrix(matrix: &mut [f64], size: usize, row: usize, col: usize, value: f64) {
    matrix[row * size + col] += value;
}

fn stamp_admittance(
    matrix: &mut [f64],
    rhs: &mut [f64],
    size: usize,
    a: Term,
    b: Term,
    value: f64,
) {
    if let Some(ai) = solved(a) {
        add_matrix(matrix, size, ai, ai, value);
        if let Some(bi) = solved(b) {
            add_matrix(matrix, size, ai, bi, -value);
        } else {
            rhs[ai] += value * known(b);
        }
    }
    if let Some(bi) = solved(b) {
        add_matrix(matrix, size, bi, bi, value);
        if let Some(ai) = solved(a) {
            add_matrix(matrix, size, bi, ai, -value);
        } else {
            rhs[bi] += value * known(a);
        }
    }
}

fn stamp_vccs(matrix: &mut [f64], rhs: &mut [f64], size: usize, source: &Vccs) {
    for (row_term, sign) in [(source.p, 1.0), (source.q, -1.0)] {
        let Some(row) = solved(row_term) else {
            continue;
        };
        for (control, coefficient) in [
            (source.cp, sign * source.gm),
            (source.cn, -sign * source.gm),
        ] {
            if let Some(column) = solved(control) {
                add_matrix(matrix, size, row, column, coefficient);
            } else {
                rhs[row] -= coefficient * known(control);
            }
        }
    }
}

fn stamp_voltage_incidence(
    matrix: &mut [f64],
    rhs: &mut [f64],
    size: usize,
    p: Term,
    q: Term,
    branch: usize,
    emf: f64,
) {
    let mut branch_rhs = emf;
    if let Some(pi) = solved(p) {
        add_matrix(matrix, size, pi, branch, 1.0);
        add_matrix(matrix, size, branch, pi, 1.0);
    } else {
        branch_rhs -= known(p);
    }
    if let Some(qi) = solved(q) {
        add_matrix(matrix, size, qi, branch, -1.0);
        add_matrix(matrix, size, branch, qi, -1.0);
    } else {
        branch_rhs += known(q);
    }
    rhs[branch] += branch_rhs;
}

impl Problem {
    fn validate(&self) -> bool {
        let term = |value: Term| value.is_valid(self.size, false);
        let branch = |index: usize| index < self.size;

        self.size > 0
            && self.dense_devices.iter().all(|device| {
                let width = device.terms.len();
                device.terms.iter().copied().all(term)
                    && device.conductance.len() == width * width
                    && device.capacitance.len() == width * width
            })
            && self
                .mos_devices
                .iter()
                .all(|device| term(device.drain) && term(device.gate) && term(device.source))
            && self
                .capacitors
                .iter()
                .chain(&self.resistors)
                .all(|item| term(item.a) && term(item.b))
            && self
                .vccs
                .iter()
                .all(|item| term(item.p) && term(item.q) && term(item.cp) && term(item.cn))
            && self
                .voltage_sources
                .iter()
                .all(|item| term(item.p) && term(item.q) && branch(item.branch))
            && self.vcvs.iter().all(|item| {
                term(item.p)
                    && term(item.q)
                    && term(item.cp)
                    && term(item.cn)
                    && branch(item.branch)
            })
            && self
                .cccs
                .iter()
                .all(|item| term(item.p) && term(item.q) && branch(item.control_branch))
            && self.ccvs.iter().all(|item| {
                term(item.p) && term(item.q) && branch(item.control_branch) && branch(item.branch)
            })
    }

    pub fn assemble(&self) -> Option<System> {
        if !self.validate() {
            return None;
        }
        let mut system = System {
            size: self.size,
            conductance: vec![0.0; self.size * self.size],
            capacitance: vec![0.0; self.size * self.size],
            rhs_g: vec![0.0; self.size],
            rhs_g_im: vec![0.0; self.size],
            rhs_c: vec![0.0; self.size],
            elimination: None,
        };
        for device in &self.dense_devices {
            let width = device.terms.len();
            for (source_row, row_term) in device.terms.iter().copied().enumerate() {
                let Some(row) = solved(row_term) else {
                    continue;
                };
                for (source_col, col_term) in device.terms.iter().copied().enumerate() {
                    let offset = source_row * width + source_col;
                    let g = device.conductance[offset];
                    let c = device.capacitance[offset];
                    if let Some(column) = solved(col_term) {
                        add_matrix(&mut system.conductance, self.size, row, column, g);
                        add_matrix(&mut system.capacitance, self.size, row, column, c);
                    } else {
                        system.rhs_g[row] -= g * known(col_term);
                        system.rhs_c[row] -= c * known(col_term);
                    }
                }
            }
        }
        for device in &self.mos_devices {
            stamp_admittance(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                device.drain,
                device.source,
                device.gds,
            );
            stamp_admittance(
                &mut system.capacitance,
                &mut system.rhs_c,
                self.size,
                device.gate,
                device.source,
                device.cgs,
            );
            stamp_admittance(
                &mut system.capacitance,
                &mut system.rhs_c,
                self.size,
                device.gate,
                device.drain,
                device.cgd,
            );
            stamp_vccs(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                &Vccs {
                    p: device.drain,
                    q: device.source,
                    cp: device.gate,
                    cn: device.source,
                    gm: device.gm,
                },
            );
        }
        for branch in &self.capacitors {
            stamp_admittance(
                &mut system.capacitance,
                &mut system.rhs_c,
                self.size,
                branch.a,
                branch.b,
                branch.value,
            );
        }
        for branch in &self.resistors {
            stamp_admittance(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                branch.a,
                branch.b,
                branch.value,
            );
        }
        for source in &self.vccs {
            stamp_vccs(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                source,
            );
        }
        for source in &self.voltage_sources {
            stamp_voltage_incidence(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                source.p,
                source.q,
                source.branch,
                source.emf_re,
            );
            system.rhs_g_im[source.branch] += source.emf_im;
        }
        for source in &self.vcvs {
            stamp_voltage_incidence(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                source.p,
                source.q,
                source.branch,
                0.0,
            );
            for (control, coefficient) in [(source.cp, -source.mu), (source.cn, source.mu)] {
                if let Some(column) = solved(control) {
                    add_matrix(
                        &mut system.conductance,
                        self.size,
                        source.branch,
                        column,
                        coefficient,
                    );
                } else {
                    system.rhs_g[source.branch] -= coefficient * known(control);
                }
            }
        }
        for source in &self.cccs {
            for (output, coefficient) in [(source.p, source.beta), (source.q, -source.beta)] {
                if let Some(row) = solved(output) {
                    add_matrix(
                        &mut system.conductance,
                        self.size,
                        row,
                        source.control_branch,
                        coefficient,
                    );
                }
            }
        }
        for source in &self.ccvs {
            stamp_voltage_incidence(
                &mut system.conductance,
                &mut system.rhs_g,
                self.size,
                source.p,
                source.q,
                source.branch,
                0.0,
            );
            add_matrix(
                &mut system.conductance,
                self.size,
                source.branch,
                source.control_branch,
                -source.gamma,
            );
        }
        system.elimination = Elimination::detect(self, &system);
        Some(system)
    }

    pub fn try_assemble(&self) -> Result<System, CoreError> {
        self.assemble().ok_or(CoreError::InvalidTopology {
            analysis: "LTI MNA problem",
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}
impl AddAssign for Complex {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}
impl SubAssign for Complex {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}
impl Div for Complex {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let denominator = rhs.norm_sqr();
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / denominator,
            im: (self.im * rhs.re - self.re * rhs.im) / denominator,
        }
    }
}

fn solve_complex(matrix: &mut [Complex], rhs: &mut [Complex], size: usize) -> bool {
    for pivot_col in 0..size {
        let mut pivot_row = pivot_col;
        let mut pivot_abs = matrix[pivot_col * size + pivot_col].norm_sqr();
        for row in pivot_col + 1..size {
            let candidate = matrix[row * size + pivot_col].norm_sqr();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if pivot_abs < 1e-60 || !pivot_abs.is_finite() {
            return false;
        }
        if pivot_row != pivot_col {
            for col in 0..size {
                matrix.swap(pivot_col * size + col, pivot_row * size + col);
            }
            rhs.swap(pivot_col, pivot_row);
        }
        let pivot = matrix[pivot_col * size + pivot_col];
        for row in pivot_col + 1..size {
            let factor = matrix[row * size + pivot_col] / pivot;
            matrix[row * size + pivot_col] = Complex::default();
            for col in pivot_col + 1..size {
                let pivot_value = matrix[pivot_col * size + col];
                matrix[row * size + col] -= factor * pivot_value;
            }
            let pivot_rhs = rhs[pivot_col];
            rhs[row] -= factor * pivot_rhs;
        }
    }
    for row in (0..size).rev() {
        let mut value = rhs[row];
        for col in row + 1..size {
            value -= matrix[row * size + col] * rhs[col];
        }
        rhs[row] = value / matrix[row * size + row];
    }
    rhs.iter()
        .all(|value| value.re.is_finite() && value.im.is_finite())
}

/// Solve `matrix · X = rhs` in place for `columns` right-hand sides
/// (`rhs` row-major, `size × columns`) by partial-pivot LU.
fn solve_complex_multi(
    matrix: &mut [Complex],
    rhs: &mut [Complex],
    size: usize,
    columns: usize,
) -> bool {
    for pivot_col in 0..size {
        let mut pivot_row = pivot_col;
        let mut pivot_abs = matrix[pivot_col * size + pivot_col].norm_sqr();
        for row in pivot_col + 1..size {
            let candidate = matrix[row * size + pivot_col].norm_sqr();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if pivot_abs < 1e-60 || !pivot_abs.is_finite() {
            return false;
        }
        if pivot_row != pivot_col {
            for col in 0..size {
                matrix.swap(pivot_col * size + col, pivot_row * size + col);
            }
            for col in 0..columns {
                rhs.swap(pivot_col * columns + col, pivot_row * columns + col);
            }
        }
        let pivot = matrix[pivot_col * size + pivot_col];
        for row in pivot_col + 1..size {
            let factor = matrix[row * size + pivot_col] / pivot;
            matrix[row * size + pivot_col] = Complex::default();
            for col in pivot_col + 1..size {
                let pivot_value = matrix[pivot_col * size + col];
                matrix[row * size + col] -= factor * pivot_value;
            }
            for col in 0..columns {
                let pivot_rhs = rhs[pivot_col * columns + col];
                rhs[row * columns + col] -= factor * pivot_rhs;
            }
        }
    }
    for row in (0..size).rev() {
        let diagonal = matrix[row * size + row];
        for col in 0..columns {
            let mut value = rhs[row * columns + col];
            for k in row + 1..size {
                value -= matrix[row * size + k] * rhs[k * columns + col];
            }
            rhs[row * columns + col] = value / diagonal;
        }
    }
    rhs.iter()
        .all(|value| value.re.is_finite() && value.im.is_finite())
}

impl System {
    /// Matrix entry `(row, col)` of `G + jωC`, or of its transpose.
    fn entry(&self, row: usize, col: usize, omega: f64, transpose: bool) -> Complex {
        let source = if transpose {
            col * self.size + row
        } else {
            row * self.size + col
        };
        Complex {
            re: self.conductance[source],
            im: omega * self.capacitance[source],
        }
    }

    /// Unknowns the dense LU actually factors (outer unknowns when device
    /// internals are eliminated).
    fn solve_size(&self) -> usize {
        self.elimination
            .as_ref()
            .map_or(self.size, |e| e.outer.len())
    }

    /// Solve `(G + jωC) x = rhs` (or its transpose): eliminating device-private
    /// unknowns when the system has them, otherwise -- or if a private block is
    /// singular at this frequency -- with one full dense LU.
    fn solve_at(&self, omega: f64, transpose: bool, rhs: Vec<Complex>) -> Option<Vec<Complex>> {
        if let Some(elimination) = &self.elimination
            && let Some(x) = self.solve_eliminated(elimination, omega, transpose, &rhs)
        {
            return Some(x);
        }
        let mut matrix = self.matrix_at(omega, transpose);
        let mut rhs = rhs;
        solve_complex(&mut matrix, &mut rhs, self.size).then_some(rhs)
    }

    fn solve_eliminated(
        &self,
        e: &Elimination,
        omega: f64,
        transpose: bool,
        rhs: &[Complex],
    ) -> Option<Vec<Complex>> {
        let m = e.outer.len();
        let mut reduced = vec![Complex::default(); m * m];
        for (r, &i) in e.outer.iter().enumerate() {
            for (c, &j) in e.outer.iter().enumerate() {
                reduced[r * m + c] = self.entry(i, j, omega, transpose);
            }
        }
        let mut reduced_rhs: Vec<Complex> = e.outer.iter().map(|&i| rhs[i]).collect();

        // Per group: X = Y_pp^-1 [Y_pq | b_p], then fold the Schur complement
        // Y_qq -= Y_qp X_q, b_q -= Y_qp x_b onto the kept unknowns.
        let mut solutions = Vec::with_capacity(e.groups.len());
        for group in &e.groups {
            let p = group.private.len();
            let q = group.ports.len();
            let columns = q + 1;
            let mut block = vec![Complex::default(); p * p];
            let mut x = vec![Complex::default(); p * columns];
            for (r, &i) in group.private.iter().enumerate() {
                for (c, &j) in group.private.iter().enumerate() {
                    block[r * p + c] = self.entry(i, j, omega, transpose);
                }
                for (c, &j) in group.ports.iter().enumerate() {
                    x[r * columns + c] = self.entry(i, j, omega, transpose);
                }
                x[r * columns + q] = rhs[i];
            }
            if !solve_complex_multi(&mut block, &mut x, p, columns) {
                return None;
            }
            for &port_row in &group.ports {
                let row = e.position[port_row];
                let coupling: Vec<Complex> = group
                    .private
                    .iter()
                    .map(|&k| self.entry(port_row, k, omega, transpose))
                    .collect();
                for (c, &port_col) in group.ports.iter().enumerate() {
                    let mut sum = Complex::default();
                    for (k, y) in coupling.iter().enumerate() {
                        sum += *y * x[k * columns + c];
                    }
                    reduced[row * m + e.position[port_col]] -= sum;
                }
                let mut sum = Complex::default();
                for (k, y) in coupling.iter().enumerate() {
                    sum += *y * x[k * columns + q];
                }
                reduced_rhs[row] -= sum;
            }
            solutions.push(x);
        }
        if !solve_complex(&mut reduced, &mut reduced_rhs, m) {
            return None;
        }

        let mut full = vec![Complex::default(); self.size];
        for (r, &i) in e.outer.iter().enumerate() {
            full[i] = reduced_rhs[r];
        }
        for (group, x) in e.groups.iter().zip(&solutions) {
            let columns = group.ports.len() + 1;
            for (k, &i) in group.private.iter().enumerate() {
                let mut value = x[k * columns + group.ports.len()];
                for (c, &port) in group.ports.iter().enumerate() {
                    value -= x[k * columns + c] * full[port];
                }
                full[i] = value;
            }
        }
        full.iter()
            .all(|value| value.re.is_finite() && value.im.is_finite())
            .then_some(full)
    }

    fn matrix_at(&self, omega: f64, transpose: bool) -> Vec<Complex> {
        let mut matrix = vec![Complex::default(); self.size * self.size];
        for row in 0..self.size {
            for col in 0..self.size {
                let source = if transpose {
                    col * self.size + row
                } else {
                    row * self.size + col
                };
                matrix[row * self.size + col] = Complex {
                    re: self.conductance[source],
                    im: omega * self.capacitance[source],
                };
            }
        }
        matrix
    }

    fn solve_frequency(&self, frequency: f64) -> Option<Vec<Complex>> {
        let omega = std::f64::consts::TAU * frequency;
        let rhs = self
            .rhs_g
            .iter()
            .zip(&self.rhs_g_im)
            .zip(&self.rhs_c)
            .map(|((g, g_im), c)| Complex {
                re: *g,
                im: g_im + omega * c,
            })
            .collect::<Vec<_>>();
        self.solve_at(omega, false, rhs)
    }

    pub fn solve_frequencies_serial(&self, frequencies: &[f64]) -> Option<Vec<Vec<Complex>>> {
        frequencies
            .iter()
            .map(|frequency| self.solve_frequency(*frequency))
            .collect()
    }

    pub fn solve_frequencies_parallel(&self, frequencies: &[f64]) -> Option<Vec<Vec<Complex>>> {
        frequencies
            .par_iter()
            .map(|frequency| self.solve_frequency(*frequency))
            .collect()
    }

    pub fn solve_frequencies(&self, frequencies: &[f64]) -> Option<Vec<Vec<Complex>>> {
        if use_parallel_frequency_solve(self.solve_size(), frequencies.len()) {
            self.solve_frequencies_parallel(frequencies)
        } else {
            self.solve_frequencies_serial(frequencies)
        }
    }

    pub fn try_solve_frequencies(
        &self,
        frequencies: &[f64],
    ) -> Result<Vec<Vec<Complex>>, CoreError> {
        if frequencies.iter().any(|value| !value.is_finite()) {
            return Err(CoreError::InvalidInput {
                analysis: "LTI frequency",
                detail: "frequencies must be finite",
            });
        }
        self.solve_frequencies(frequencies)
            .ok_or(CoreError::Singular {
                analysis: "LTI frequency",
            })
    }

    fn solve_transpose_frequency(&self, frequency: f64, sense: &[f64]) -> Option<Vec<Complex>> {
        let omega = std::f64::consts::TAU * frequency;
        let rhs = sense
            .iter()
            .map(|value| Complex {
                re: *value,
                im: 0.0,
            })
            .collect::<Vec<_>>();
        self.solve_at(omega, true, rhs)
    }

    pub fn solve_transpose_serial(
        &self,
        frequencies: &[f64],
        sense: &[f64],
    ) -> Option<Vec<Vec<Complex>>> {
        frequencies
            .iter()
            .map(|frequency| self.solve_transpose_frequency(*frequency, sense))
            .collect()
    }

    pub fn solve_transpose_parallel(
        &self,
        frequencies: &[f64],
        sense: &[f64],
    ) -> Option<Vec<Vec<Complex>>> {
        frequencies
            .par_iter()
            .map(|frequency| self.solve_transpose_frequency(*frequency, sense))
            .collect()
    }

    pub fn solve_transpose(&self, frequencies: &[f64], sense: &[f64]) -> Option<Vec<Vec<Complex>>> {
        if sense.len() != self.size {
            return None;
        }
        if use_parallel_frequency_solve(self.solve_size(), frequencies.len()) {
            self.solve_transpose_parallel(frequencies, sense)
        } else {
            self.solve_transpose_serial(frequencies, sense)
        }
    }

    pub fn try_solve_transpose(
        &self,
        frequencies: &[f64],
        sense: &[f64],
    ) -> Result<Vec<Vec<Complex>>, CoreError> {
        if sense.len() != self.size {
            return Err(CoreError::InvalidInput {
                analysis: "transposed LTI",
                detail: "sense length must match system size",
            });
        }
        if frequencies.iter().any(|value| !value.is_finite())
            || sense.iter().any(|value| !value.is_finite())
        {
            return Err(CoreError::InvalidInput {
                analysis: "transposed LTI",
                detail: "frequencies and sense must be finite",
            });
        }
        self.solve_transpose(frequencies, sense)
            .ok_or(CoreError::Singular {
                analysis: "transposed LTI",
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(index: usize) -> Term {
        Term {
            kind: 0,
            reference: index,
            value: 0.0,
        }
    }
    fn known(value: f64) -> Term {
        Term {
            kind: 2,
            reference: 0,
            value,
        }
    }

    #[test]
    fn rc_lowpass_matches_closed_form() {
        let problem = Problem {
            size: 1,
            dense_devices: Vec::new(),
            mos_devices: Vec::new(),
            capacitors: vec![Branch {
                a: node(0),
                b: known(0.0),
                value: 1e-6,
            }],
            resistors: vec![Branch {
                a: node(0),
                b: known(1.0),
                value: 1e-3,
            }],
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        };
        let system = problem.assemble().unwrap();
        let value = system.solve_frequencies(&[1e3]).unwrap()[0][0];
        let expected = Complex { re: 1e-3, im: 0.0 }
            / Complex {
                re: 1e-3,
                im: std::f64::consts::TAU * 1e3 * 1e-6,
            };
        assert!((value.re - expected.re).abs() < 1e-15);
        assert!((value.im - expected.im).abs() < 1e-15);
    }

    #[test]
    fn private_unknown_elimination_matches_the_full_solve() {
        // A 6-term dense device: three circuit nodes, one known rail and two
        // internal unknowns (4, 5) that nothing else touches, plus a second
        // device sharing node 1 and its own internal unknown (6).
        let width = 6;
        let mut g = vec![0.0; width * width];
        let mut c = vec![0.0; width * width];
        for r in 0..width {
            for k in 0..width {
                let x = (r * 7 + k * 3) as f64;
                g[r * width + k] = 1e-4 * ((x * 0.37).sin() + if r == k { 3.0 } else { 0.0 });
                c[r * width + k] = 1e-9 * ((x * 0.11).cos() + if r == k { 2.0 } else { 0.0 });
            }
        }
        let small_g = vec![2e-4, -1e-4, -1e-4, 3e-4];
        let small_c = vec![1e-9, 0.0, 0.0, 2e-9];
        let problem = Problem {
            size: 7,
            dense_devices: vec![
                DenseDevice {
                    terms: vec![node(0), node(1), node(2), known(1.5), node(4), node(5)],
                    conductance: g,
                    capacitance: c,
                },
                DenseDevice {
                    terms: vec![node(1), node(6)],
                    conductance: small_g,
                    capacitance: small_c,
                },
            ],
            mos_devices: Vec::new(),
            capacitors: vec![Branch {
                a: node(2),
                b: known(0.0),
                value: 1e-8,
            }],
            resistors: vec![
                Branch {
                    a: node(0),
                    b: node(3),
                    value: 1e-3,
                },
                Branch {
                    a: node(3),
                    b: known(0.3),
                    value: 2e-3,
                },
            ],
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        };
        let system = problem.assemble().unwrap();
        let e = system.elimination.as_ref().expect("internals detected");
        // Node 2 is only the device and a grounded cap (diagonal): eliminable too.
        assert_eq!(e.outer, vec![0, 1, 3]);
        let mut full = system.clone();
        full.elimination = None;
        let frequencies = [0.1, 10.0, 1e3, 1e5];
        let sense = [1.0, -0.5, 0.0, 0.25, 0.0, 0.0, 0.0];
        let pairs = [
            (
                system.solve_frequencies_serial(&frequencies).unwrap(),
                full.solve_frequencies_serial(&frequencies).unwrap(),
            ),
            (
                system.solve_transpose_serial(&frequencies, &sense).unwrap(),
                full.solve_transpose_serial(&frequencies, &sense).unwrap(),
            ),
        ];
        for (fast, reference) in pairs {
            for (a_row, b_row) in fast.iter().zip(&reference) {
                for (a, b) in a_row.iter().zip(b_row) {
                    let scale = b.norm_sqr().sqrt().max(1e-12);
                    assert!(
                        ((*a - *b).norm_sqr()).sqrt() <= 1e-10 * scale,
                        "{a:?} vs {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn frequency_parallelism_is_gated_and_bitwise_deterministic() {
        assert!(!use_parallel_frequency_solve(10, 61));
        assert!(use_parallel_frequency_solve(64, 4));

        let problem = Problem {
            size: 1,
            dense_devices: Vec::new(),
            mos_devices: Vec::new(),
            capacitors: vec![Branch {
                a: node(0),
                b: known(0.0),
                value: 1e-9,
            }],
            resistors: vec![Branch {
                a: node(0),
                b: known(1.0),
                value: 1e-3,
            }],
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        };
        let system = problem.assemble().unwrap();
        let frequencies = (0..257)
            .map(|index| 10_f64.powf(index as f64 / 32.0))
            .collect::<Vec<_>>();
        let serial = system.solve_frequencies_serial(&frequencies).unwrap();
        let parallel = system.solve_frequencies_parallel(&frequencies).unwrap();
        for (serial_row, parallel_row) in serial.iter().zip(parallel) {
            for (serial_value, parallel_value) in serial_row.iter().zip(parallel_row) {
                assert_eq!(serial_value.re.to_bits(), parallel_value.re.to_bits());
                assert_eq!(serial_value.im.to_bits(), parallel_value.im.to_bits());
            }
        }
    }
}
