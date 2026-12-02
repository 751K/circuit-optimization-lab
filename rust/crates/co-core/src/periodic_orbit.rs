//! Periodic small-signal analyses on the engine's own discretization.
//!
//! PAC, PNoise and the PSS shooting Jacobian all linearize one period of a
//! periodic orbit. They are solved here on exactly the discrete operator the
//! transient integrated: the engine's small-signal record of the period (its
//! per-step `G_k`, `C_k`, input couplings, and the integrator's scaled
//! `[a0, a1, a2]`) gives every accepted step `k` its own row
//!
//! ```text
//! (G_k + a0_k C_k) dx_k + a1_k C_{k-1} dx_{k-1} + a2_k C_{k-2} dx_{k-2} = b_k
//! ```
//!
//! with no resampling and no cell averaging. The periodic boundary is the
//! shooting one: the node perturbation at the period end equals `exp(j w T)`
//! times the one at the start, and a device's internal unknowns at the start
//! are settled from its terminals.
//!
//! Structure:
//!
//! * Every step's matrix is factored once, frequency-independently, through
//!   the engine's own [`DenseSystem`] -- device-private unknowns condensed
//!   (groups found from the record's pattern, so any device family), the
//!   componentwise backward-error check, the equilibrated full-LU fallback.
//!   Steps are independent, so they factor in parallel.
//! * Only charge carries one step into the next, so the recurrences run on
//!   the `r` rows where some `C_k` (or a drive's charge coupling) is nonzero.
//! * Per frequency only the scalar phases `exp(j w t_k)` and the `n x n`
//!   boundary change; frequencies are independent and run in parallel.
//! * The PNoise adjoint is the exact transpose of the same operator; its
//!   boundary-dependent part is frequency-independent and built once.

use num_complex::Complex64;
use rayon::prelude::*;

use crate::CoreError;
use crate::ltv_noise::Stack;
use crate::mna::{
    DenseSystem, PrivateGroup, factor_dense_neg_rhs_in_place, solve_dense_lu_neg_rhs_in_place,
};

const ANALYSIS: &str = "periodic orbit";

/// One period of the engine's small-signal record.
#[derive(Clone, Copy, Debug)]
pub struct OrbitRecord<'a> {
    /// Sample times measured from the period start (`M` samples; sample 0 is
    /// the start, sample `M-1` the end of the period).
    pub tau: &'a [f64],
    pub period: f64,
    /// The integrator's scaled `[a0, a1, a2]` per sample, row-major `M x 3`.
    pub coefficients: &'a [f64],
    /// `G_k` and `C_k`, `M` matrices of `S x S`.
    pub g: Stack<'a>,
    pub c: Stack<'a>,
    /// Node unknowns (the shooting state) come first ...
    pub nodes: usize,
    /// ... then the devices' internal unknowns, then the branch currents.
    pub internal: usize,
}

/// A PAC drive: the record's input couplings (`M` matrices of
/// `S x inputs`) and one complex amplitude per input.
#[derive(Clone, Copy, Debug)]
pub struct Drive<'a> {
    pub g: Stack<'a>,
    pub c: Stack<'a>,
    pub amplitudes: &'a [Complex64],
}

fn invalid(detail: &'static str) -> CoreError {
    CoreError::InvalidInput {
        analysis: ANALYSIS,
        detail,
    }
}

fn singular() -> CoreError {
    CoreError::Singular { analysis: ANALYSIS }
}

/// The flat positions and per-step values of a stack.
struct Entries<'a> {
    positions: Vec<usize>,
    values: &'a [f64],
}

impl<'a> Entries<'a> {
    fn new(stack: &Stack<'a>) -> Self {
        let positions = match stack.index {
            Some(index) => index.to_vec(),
            None => (0..stack.rows * stack.cols).collect(),
        };
        Self {
            positions,
            values: stack.values,
        }
    }

    fn step(&self, k: usize) -> &'a [f64] {
        let per = self.positions.len();
        &self.values[k * per..(k + 1) * per]
    }
}

/// Periodic trapezoid weights of samples `1..M-1` (sample 0 is sample `M-1`
/// one period earlier); they sum to `period`.
fn quadrature_weights(tau: &[f64], period: f64) -> Vec<f64> {
    let h: Vec<f64> = tau.windows(2).map(|w| w[1] - w[0]).collect();
    let count = h.len();
    let mut w = vec![0.0; count];
    for i in 0..count - 1 {
        w[i] = 0.5 * (h[i] + h[i + 1]);
    }
    w[count - 1] = 0.5 * (h[count - 1] + h[0]);
    let sum: f64 = w.iter().sum();
    let scale = period / sum;
    for value in &mut w {
        *value *= scale;
    }
    w
}

/// Solve the dense complex `a x = b` in place by partial-pivot LU.
fn solve_complex(a: &mut [Complex64], b: &mut [Complex64], n: usize) -> bool {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].norm();
        for row in col + 1..n {
            let candidate = a[row * n + col].norm();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if pivot_abs == 0.0 || !pivot_abs.is_finite() {
            return false;
        }
        if pivot_row != col {
            for j in 0..n {
                a.swap(col * n + j, pivot_row * n + j);
            }
            b.swap(col, pivot_row);
        }
        let pivot = a[col * n + col];
        for row in col + 1..n {
            let factor = a[row * n + col] / pivot;
            if factor == Complex64::new(0.0, 0.0) {
                continue;
            }
            for j in col + 1..n {
                let value = a[col * n + j];
                a[row * n + j] -= factor * value;
            }
            let value = b[col];
            b[row] -= factor * value;
        }
    }
    for row in (0..n).rev() {
        let mut value = b[row];
        for j in row + 1..n {
            value -= a[row * n + j] * b[j];
        }
        b[row] = value / a[row * n + row];
    }
    b.iter().all(|v| v.re.is_finite() && v.im.is_finite())
}

/// Per-step layout of the rows the recurrences read, packed into one stride
/// so the parallel factorisation writes each step's block in place.
#[derive(Clone, Copy, Debug)]
struct Layout {
    r: usize,
    n: usize,
    drive: bool,
}

impl Layout {
    /// `H_k = C_k[R,:] J_k^-1 E_R` (`r x r`).
    fn h(&self) -> std::ops::Range<usize> {
        0..self.r * self.r
    }
    /// `o_k = w^T J_k^-1 E_R` (`r`).
    fn o(&self) -> std::ops::Range<usize> {
        let s = self.r * self.r;
        s..s + self.r
    }
    /// `C_k[R,:] J_k^-1 E_N` (`r x n`).
    fn gn(&self) -> std::ops::Range<usize> {
        let s = self.r * self.r + self.r;
        s..s + self.r * self.n
    }
    /// `w^T J_k^-1 E_N` (`n`).
    fn wn(&self) -> std::ops::Range<usize> {
        let s = self.r * self.r + self.r + self.r * self.n;
        s..s + self.n
    }
    /// Drive forcing of the charge rows (`r` complex, as re/im pairs).
    fn fq(&self) -> std::ops::Range<usize> {
        let s = self.wn().end;
        s..s + if self.drive { 2 * self.r } else { 0 }
    }
    /// Drive forcing of the output (one complex, re/im).
    fn fy(&self) -> std::ops::Range<usize> {
        let s = self.fq().end;
        s..s + if self.drive { 2 } else { 0 }
    }
    fn stride(&self) -> usize {
        self.fy().end
    }
}

/// What the per-step factorisation needs, shared by every worker.
struct StepContext<'a> {
    size: usize,
    g: Entries<'a>,
    c: Entries<'a>,
    coefficients: &'a [f64],
    groups: Vec<PrivateGroup>,
    /// Sorted union of the charge rows and the nodes: the unit columns solved.
    rn: Vec<usize>,
    pos_r: Vec<usize>,
    pos_n: Vec<usize>,
    /// `(charge-row position, column, entry)` of every `C` entry on a charge row.
    c_rows: Vec<(usize, usize, usize)>,
    weights: Vec<f64>,
    /// Drive forcing `b_k = gin_k + a0_k cin_k` per step (`M x S`), and
    /// `cin_k` on the charge rows (`M x r`).
    forcing: Option<(Vec<Complex64>, Vec<Complex64>)>,
    layout: Layout,
}

struct Workspace {
    /// The engine's system with the private groups condensed ...
    system: DenseSystem,
    /// ... and without, for a step whose condensed answer misses the
    /// backward-error check (a private block pivots only inside itself).
    full: DenseSystem,
    pivots: Vec<usize>,
    /// Solutions row-major `S x width`: column `j` of row `i` at `i * width + j`.
    x: Vec<f64>,
}

impl StepContext<'_> {
    fn width(&self) -> usize {
        self.rn.len() + if self.forcing.is_some() { 2 } else { 0 }
    }

    fn workspace(&self) -> Workspace {
        let mut system = DenseSystem::new_auto(self.size);
        system.set_private_groups(self.groups.clone());
        Workspace {
            system,
            full: DenseSystem::new_auto(self.size),
            pivots: vec![0; self.size],
            x: vec![0.0; self.size * self.width()],
        }
    }

    /// The step's right-hand sides, negated (the system solves
    /// `J X = -rhs`): unit columns on `rn`, then the drive's re/im forcing.
    fn neg_rhs(&self, k: usize, out: &mut [f64]) {
        let width = self.width();
        out.fill(0.0);
        for (j, &row) in self.rn.iter().enumerate() {
            out[row * width + j] = -1.0;
        }
        if let Some((b, _)) = &self.forcing {
            let re = self.rn.len();
            for (i, v) in b[k * self.size..(k + 1) * self.size].iter().enumerate() {
                out[i * width + re] = -v.re;
                out[i * width + re + 1] = -v.im;
            }
        }
    }

    fn stamp(&self, k: usize, system: &mut DenseSystem) {
        let s = self.size;
        let a0 = self.coefficients[3 * k];
        system.clear();
        for (&pos, &v) in self.g.positions.iter().zip(self.g.step(k)) {
            system.add_jacobian(pos / s, pos % s, v);
        }
        for (&pos, &v) in self.c.positions.iter().zip(self.c.step(k)) {
            system.add_jacobian(pos / s, pos % s, a0 * v);
        }
    }

    /// Factor `J_k = G_k + a0_k C_k` once and solve every column.
    fn solve(&self, k: usize, ws: &mut Workspace) -> Result<(), CoreError> {
        let width = self.width();
        self.stamp(k, &mut ws.system);
        if ws.system.factor_neg_rhs(&mut ws.pivots, 1.0) {
            self.neg_rhs(k, &mut ws.x);
            if ws
                .system
                .solve_columns_with_factors(&ws.pivots, &mut ws.x, width)
            {
                return Ok(());
            }
        }
        self.stamp(k, &mut ws.full);
        self.neg_rhs(k, &mut ws.x);
        if ws.full.factor_neg_rhs(&mut ws.pivots, 1.0)
            && ws
                .full
                .solve_columns_with_factors(&ws.pivots, &mut ws.x, width)
        {
            return Ok(());
        }
        Err(singular())
    }

    /// The recurrence rows of step `k` from its solutions.
    fn reduce(&self, k: usize, ws: &Workspace, out: &mut [f64]) {
        let width = self.width();
        let l = self.layout;
        let (r, n) = (l.r, l.n);
        out.fill(0.0);
        let x = |j: usize, row: usize| ws.x[row * width + j];
        let cv = self.c.step(k);
        {
            let (head, tail) = out.split_at_mut(l.gn().start);
            let h = &mut head[l.h()];
            let gn = &mut tail[..r * n];
            for &(ri, col, e) in &self.c_rows {
                let c = cv[e];
                let h_row = &mut h[ri * r..(ri + 1) * r];
                for (hv, &j) in h_row.iter_mut().zip(&self.pos_r) {
                    *hv += c * x(j, col);
                }
                let gn_row = &mut gn[ri * n..(ri + 1) * n];
                for (gv, &j) in gn_row.iter_mut().zip(&self.pos_n) {
                    *gv += c * x(j, col);
                }
            }
        }
        for (row, &w) in self.weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            for (ov, &j) in out[l.o()].iter_mut().zip(&self.pos_r) {
                *ov += w * x(j, row);
            }
            for (ov, &j) in out[l.wn()].iter_mut().zip(&self.pos_n) {
                *ov += w * x(j, row);
            }
        }
        if let Some((_, cin_r)) = &self.forcing {
            let re = self.rn.len();
            let im = re + 1;
            let v = |row: usize| Complex64::new(x(re, row), x(im, row));
            let mut fq = vec![Complex64::new(0.0, 0.0); r];
            for &(ri, col, e) in &self.c_rows {
                fq[ri] -= cv[e] * v(col);
            }
            let mut fy = Complex64::new(0.0, 0.0);
            for (row, &w) in self.weights.iter().enumerate() {
                if w != 0.0 {
                    fy += v(row) * w;
                }
            }
            let fq_out = &mut out[l.fq()];
            for (i, value) in fq.iter().enumerate() {
                let total = value + cin_r[k * r + i];
                fq_out[2 * i] = total.re;
                fq_out[2 * i + 1] = total.im;
            }
            let fy_out = &mut out[l.fy()];
            fy_out[0] = -fy.re;
            fy_out[1] = -fy.im;
        }
    }
}

/// What a build computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The monodromy only (the PSS shooting Jacobian).
    Monodromy,
    /// Everything PAC and the PNoise adjoint need.
    Full,
}

/// The discrete periodic small-signal operator of one orbit record.
#[derive(Debug)]
pub struct DiscreteOrbitOperator {
    nodes: usize,
    size: usize,
    steps: usize,
    internal: usize,
    period: f64,
    tau: Vec<f64>,
    coefficients: Vec<f64>,
    /// Quadrature weights of samples `1..M-1`.
    wq: Vec<f64>,
    charge_rows: Vec<usize>,
    layout: Layout,
    /// Per-step rows (see [`Layout`]), `M x stride` (step 0 unused).
    rows: Vec<f64>,
    /// `J_{M-1}^-1` restricted to node rows: charge columns (`n x r`).
    xnr_last: Vec<f64>,
    /// Drive response of the last step's nodes (`n`), negated.
    fx_last: Vec<Complex64>,
    /// Charge of the settled start state per node (`r x n`).
    c0p: Vec<f64>,
    /// Drive charge at the start (`r`).
    q0: Vec<Complex64>,
    /// Node monodromy (`n x n`).
    phi: Vec<f64>,
    /// Output samples of the homogeneous node response (`M x n`).
    yh: Vec<f64>,
    /// Boundary-driven adjoint part (`M x n x n`) and its closure (`n x n`).
    lam_l: Vec<f64>,
    b0: Vec<f64>,
}

impl DiscreteOrbitOperator {
    /// Build the operator of `record` for the output sense vector `weights`
    /// (over the record's state; shorter is zero-padded) and an optional PAC
    /// `drive`. One factorisation per step (in parallel); every frequency
    /// afterwards runs on the `r` charge-carrying rows.
    pub fn build(
        record: &OrbitRecord<'_>,
        weights: &[f64],
        drive: Option<&Drive<'_>>,
    ) -> Result<Self, CoreError> {
        Self::assemble(record, weights, drive, Mode::Full)
    }

    fn assemble(
        record: &OrbitRecord<'_>,
        weights: &[f64],
        drive: Option<&Drive<'_>>,
        mode: Mode,
    ) -> Result<Self, CoreError> {
        let m = record.tau.len();
        if m < 3 {
            return Err(invalid("orbit record needs at least two steps"));
        }
        let s = record.g.rows;
        let n = record.nodes;
        if s == 0
            || n == 0
            || n + record.internal > s
            || !record.g.fits(m, s, s)
            || !record.c.fits(m, s, s)
            || record.coefficients.len() != 3 * m
            || weights.len() > s
        {
            return Err(invalid("record shapes do not match"));
        }
        if !(record.period.is_finite() && record.period > 0.0)
            || record.tau.windows(2).any(|w| w[1] <= w[0] || w[1].is_nan())
        {
            return Err(invalid("sample times must increase over a positive period"));
        }
        let g = Entries::new(&record.g);
        let c = Entries::new(&record.c);
        let mut w = vec![0.0; s];
        w[..weights.len()].copy_from_slice(weights);

        // Drive forcing b_k = gin_k + a0_k cin_k and cin_k per step.
        let mut gin_cin: Option<(Vec<Complex64>, Vec<Complex64>)> = None;
        if let Some(drive) = drive {
            let inputs = drive.amplitudes.len();
            if !drive.g.fits(m, s, inputs) || !drive.c.fits(m, s, inputs) {
                return Err(invalid("drive couplings do not match the record"));
            }
            let fold = |stack: &Stack<'_>| {
                let entries = Entries::new(stack);
                let mut out = vec![Complex64::new(0.0, 0.0); m * s];
                for k in 0..m {
                    let row = &mut out[k * s..(k + 1) * s];
                    for (&pos, &v) in entries.positions.iter().zip(entries.step(k)) {
                        row[pos / inputs] += drive.amplitudes[pos % inputs] * v;
                    }
                }
                out
            };
            gin_cin = Some((fold(&drive.g), fold(&drive.c)));
        }

        // Charge-carrying rows: the only ones that couple a step to the next
        // (values, not the structural pattern: a declared entry can stay 0).
        let per = c.positions.len();
        let mut charged = vec![false; s];
        for (e, &pos) in c.positions.iter().enumerate() {
            if (0..m).any(|k| c.values[k * per + e].abs() > 0.0) {
                charged[pos / s] = true;
            }
        }
        if let Some((_, cin)) = &gin_cin {
            for (row, flag) in charged.iter_mut().enumerate() {
                if (0..m).any(|k| cin[k * s + row] != Complex64::new(0.0, 0.0)) {
                    *flag = true;
                }
            }
        }
        let mut charge_rows: Vec<usize> = (0..s).filter(|&i| charged[i]).collect();
        if charge_rows.is_empty() {
            charge_rows.push(0);
        }
        let r = charge_rows.len();
        let mut rn: Vec<usize> = charge_rows.iter().copied().chain(0..n).collect();
        rn.sort_unstable();
        rn.dedup();
        let pos_r: Vec<usize> = charge_rows
            .iter()
            .map(|i| rn.binary_search(i).unwrap())
            .collect();
        let pos_n: Vec<usize> = (0..n).map(|i| rn.binary_search(&i).unwrap()).collect();
        let mut row_slot = vec![usize::MAX; s];
        for (ri, &row) in charge_rows.iter().enumerate() {
            row_slot[row] = ri;
        }
        let c_rows: Vec<(usize, usize, usize)> = c
            .positions
            .iter()
            .enumerate()
            .filter(|&(_, &pos)| row_slot[pos / s] != usize::MAX)
            .map(|(e, &pos)| (row_slot[pos / s], pos % s, e))
            .collect();

        let entries: Vec<(usize, usize)> = g
            .positions
            .iter()
            .chain(&c.positions)
            .map(|&pos| (pos / s, pos % s))
            .collect();
        let groups = PrivateGroup::from_pattern(s, &entries, n..n + record.internal);

        let layout = Layout {
            r,
            n,
            drive: gin_cin.is_some(),
        };
        let forcing = gin_cin.as_ref().map(|(gin, cin)| {
            let mut b = vec![Complex64::new(0.0, 0.0); m * s];
            let mut cin_r = vec![Complex64::new(0.0, 0.0); m * r];
            for k in 0..m {
                let a0 = record.coefficients[3 * k];
                for i in 0..s {
                    b[k * s + i] = gin[k * s + i] + cin[k * s + i] * a0;
                }
                for (ri, &row) in charge_rows.iter().enumerate() {
                    cin_r[k * r + ri] = cin[k * s + row];
                }
            }
            (b, cin_r)
        });
        let ctx = StepContext {
            size: s,
            g,
            c,
            coefficients: record.coefficients,
            groups,
            rn,
            pos_r,
            pos_n,
            c_rows,
            weights: w,
            forcing,
            layout,
        };

        // Factor every step once, in parallel.
        let stride = layout.stride();
        let mut rows = vec![0.0; m * stride];
        rows.par_chunks_mut(stride)
            .enumerate()
            .skip(1)
            .with_min_len(32)
            .try_for_each_init(
                || ctx.workspace(),
                |ws, (k, out)| {
                    ctx.solve(k, ws)?;
                    ctx.reduce(k, ws, out);
                    Ok::<(), CoreError>(())
                },
            )?;

        // The last step's node rows (the boundary).
        let mut ws = ctx.workspace();
        ctx.solve(m - 1, &mut ws)?;
        let width = ctx.width();
        let x = |j: usize, row: usize| ws.x[row * width + j];
        let mut xnr_last = vec![0.0; n * r];
        let mut jnn_last = vec![0.0; n * n];
        for p in 0..n {
            for (j, &col) in ctx.pos_r.iter().enumerate() {
                xnr_last[p * r + j] = x(col, p);
            }
            for (q, &col) in ctx.pos_n.iter().enumerate() {
                jnn_last[p * n + q] = x(col, p);
            }
        }
        let fx_last: Vec<Complex64> = if layout.drive {
            let re = ctx.rn.len();
            (0..n)
                .map(|p| -Complex64::new(x(re, p), x(re + 1, p)))
                .collect()
        } else {
            Vec::new()
        };

        // Start of the period: nodes free, internal unknowns settled from them.
        let mut g0 = vec![0.0; s * s];
        let mut c0 = vec![0.0; s * s];
        record.g.fill(0, &mut g0);
        record.c.fill(0, &mut c0);
        let ni = record.internal;
        // P (S x n): identity on the nodes, -G_ii^-1 G_in on the internals.
        let mut p_int = vec![0.0; ni * n];
        let mut r0 = vec![Complex64::new(0.0, 0.0); ni];
        if ni > 0 {
            let mut lu = vec![0.0; ni * ni];
            for a in 0..ni {
                for b in 0..ni {
                    lu[a * ni + b] = g0[(n + a) * s + n + b];
                }
            }
            let mut pivots = vec![0; ni];
            let mut column = vec![0.0; ni];
            for q in 0..n {
                for a in 0..ni {
                    column[a] = g0[(n + a) * s + q];
                }
                let ok = if q == 0 {
                    factor_dense_neg_rhs_in_place(&mut lu, &mut column, &mut pivots)
                } else {
                    solve_dense_lu_neg_rhs_in_place(&lu, &pivots, &mut column)
                };
                if !ok {
                    return Err(singular());
                }
                for a in 0..ni {
                    p_int[a * n + q] = column[a];
                }
            }
            if let Some((gin, _)) = &gin_cin {
                let mut re: Vec<f64> = (0..ni).map(|a| gin[n + a].re).collect();
                let mut im: Vec<f64> = (0..ni).map(|a| gin[n + a].im).collect();
                if !solve_dense_lu_neg_rhs_in_place(&lu, &pivots, &mut re)
                    || !solve_dense_lu_neg_rhs_in_place(&lu, &pivots, &mut im)
                {
                    return Err(singular());
                }
                for a in 0..ni {
                    r0[a] = Complex64::new(re[a], im[a]);
                }
            }
        }
        let mut c0p = vec![0.0; r * n];
        let mut q0 = vec![Complex64::new(0.0, 0.0); if layout.drive { r } else { 0 }];
        for (i, &row) in charge_rows.iter().enumerate() {
            let line = &c0[row * s..(row + 1) * s];
            for q in 0..n {
                let mut sum = line[q];
                for a in 0..ni {
                    sum += line[n + a] * p_int[a * n + q];
                }
                c0p[i * n + q] = sum;
            }
            if let Some((_, cin)) = &gin_cin {
                let mut sum = Complex64::new(0.0, 0.0);
                for a in 0..ni {
                    sum += r0[a] * line[n + a];
                }
                q0[i] = sum + cin[row];
            }
        }

        let mut op = Self {
            nodes: n,
            size: s,
            steps: m,
            internal: ni,
            period: record.period,
            tau: record.tau.to_vec(),
            coefficients: record.coefficients.to_vec(),
            wq: quadrature_weights(record.tau, record.period),
            charge_rows,
            layout,
            rows,
            xnr_last,
            fx_last,
            c0p,
            q0,
            phi: vec![0.0; n * n],
            yh: vec![0.0; m * n],
            lam_l: Vec::new(),
            b0: Vec::new(),
        };
        op.forward_monodromy()?;
        if mode == Mode::Full {
            op.boundary_adjoint(&jnn_last)?;
        } else {
            op.rows = Vec::new();
            op.yh = Vec::new();
        }
        Ok(op)
    }

    fn row(&self, k: usize) -> &[f64] {
        let stride = self.layout.stride();
        &self.rows[k * stride..(k + 1) * stride]
    }

    fn a(&self, k: usize, i: usize) -> f64 {
        self.coefficients[3 * k + i]
    }

    /// Monodromy of the node perturbation and its output samples.
    fn forward_monodromy(&mut self) -> Result<(), CoreError> {
        let (m, n, r) = (self.steps, self.nodes, self.layout.r);
        let mut yh = std::mem::take(&mut self.yh);
        let mut phi = std::mem::take(&mut self.phi);
        let mut qm1 = self.c0p.clone();
        let mut qm2 = vec![0.0; r * n];
        let mut tmp = vec![0.0; r * n];
        let mut next = vec![0.0; r * n];
        for k in 1..m {
            let (a1, a2) = (self.a(k, 1), self.a(k, 2));
            for i in 0..r * n {
                tmp[i] = a1 * qm1[i] + if a2 != 0.0 { a2 * qm2[i] } else { 0.0 };
            }
            let row = self.row(k);
            let o = &row[self.layout.o()];
            for q in 0..n {
                let mut sum = 0.0;
                for i in 0..r {
                    sum += o[i] * tmp[i * n + q];
                }
                yh[k * n + q] = -sum;
            }
            if k == m - 1 {
                for p in 0..n {
                    for q in 0..n {
                        let mut sum = 0.0;
                        for i in 0..r {
                            sum += self.xnr_last[p * r + i] * tmp[i * n + q];
                        }
                        phi[p * n + q] = -sum;
                    }
                }
            }
            let h = &row[self.layout.h()];
            next.fill(0.0);
            for i in 0..r {
                let out = &mut next[i * n..(i + 1) * n];
                for j in 0..r {
                    let hij = h[i * r + j];
                    if hij != 0.0 {
                        for (o, t) in out.iter_mut().zip(&tmp[j * n..(j + 1) * n]) {
                            *o -= hij * t;
                        }
                    }
                }
            }
            std::mem::swap(&mut qm2, &mut qm1);
            std::mem::swap(&mut qm1, &mut next);
        }
        let finite = phi.iter().chain(&yh).all(|v| v.is_finite());
        self.yh = yh;
        self.phi = phi;
        if !finite {
            return Err(CoreError::InvalidInput {
                analysis: ANALYSIS,
                detail: "monodromy overflow",
            });
        }
        Ok(())
    }

    /// Adjoint part driven by the boundary multiplier (frequency-independent).
    fn boundary_adjoint(&mut self, jnn_last: &[f64]) -> Result<(), CoreError> {
        let (m, n, r) = (self.steps, self.nodes, self.layout.r);
        let mut lam_l = vec![0.0; m * n * n];
        // rho_{k+1}, rho_{k+2} (r x n)
        let mut rho1 = vec![0.0; r * n];
        for i in 0..r {
            for p in 0..n {
                rho1[i * n + p] = -self.xnr_last[p * r + i];
            }
        }
        let mut rho2 = vec![0.0; r * n];
        for p in 0..n {
            for q in 0..n {
                lam_l[(m - 1) * n * n + p * n + q] = -jnn_last[q * n + p];
            }
        }
        let mut pi = vec![0.0; r * n];
        let mut next = vec![0.0; r * n];
        for k in (1..m - 1).rev() {
            let a1 = self.a(k + 1, 1);
            let a2 = if k + 2 < m { self.a(k + 2, 2) } else { 0.0 };
            for i in 0..r * n {
                pi[i] = -(a1 * rho1[i] + if k + 2 < m { a2 * rho2[i] } else { 0.0 });
            }
            let row = self.row(k);
            let gn = &row[self.layout.gn()];
            let block = &mut lam_l[k * n * n..(k + 1) * n * n];
            for i in 0..r {
                let pi_row = &pi[i * n..(i + 1) * n];
                for p in 0..n {
                    let gip = gn[i * n + p];
                    if gip != 0.0 {
                        for (o, v) in block[p * n..(p + 1) * n].iter_mut().zip(pi_row) {
                            *o += gip * v;
                        }
                    }
                }
            }
            let h = &row[self.layout.h()];
            next.fill(0.0);
            for i in 0..r {
                let pi_row = &pi[i * n..(i + 1) * n];
                for j in 0..r {
                    let hij = h[i * r + j];
                    if hij != 0.0 {
                        for (o, v) in next[j * n..(j + 1) * n].iter_mut().zip(pi_row) {
                            *o += hij * v;
                        }
                    }
                }
            }
            std::mem::swap(&mut rho2, &mut rho1);
            std::mem::swap(&mut rho1, &mut next);
        }
        let (a1, a2) = (self.a(1, 1), self.a(2, 2));
        let pi0: Vec<f64> = (0..r * n).map(|i| -(a1 * rho1[i] + a2 * rho2[i])).collect();
        let mut b0 = vec![0.0; n * n];
        for i in 0..r {
            for p in 0..n {
                let c = self.c0p[i * n + p];
                for q in 0..n {
                    b0[p * n + q] += c * pi0[i * n + q];
                }
            }
        }
        if !lam_l.iter().chain(&b0).all(|v| v.is_finite()) {
            return Err(CoreError::InvalidInput {
                analysis: ANALYSIS,
                detail: "adjoint overflow",
            });
        }
        self.lam_l = lam_l;
        self.b0 = b0;
        Ok(())
    }

    /// Shooting state (node) count.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Size of the record's state.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Samples in the record (one more than its steps).
    pub fn samples(&self) -> usize {
        self.steps
    }

    /// Device-internal unknowns.
    pub fn internal(&self) -> usize {
        self.internal
    }

    /// The charge-carrying rows the recurrences run on.
    pub fn charge_rows(&self) -> &[usize] {
        &self.charge_rows
    }

    /// Node monodromy `d x(T) / d x(0)`, row-major `n x n`.
    pub fn monodromy(&self) -> &[f64] {
        &self.phi
    }

    /// Bytes held by the operator's per-step arrays.
    pub fn nbytes(&self) -> usize {
        8 * (self.rows.len() + self.yh.len() + self.lam_l.len() + self.tau.len() * 5)
    }

    fn quadrature(&self, k: usize) -> f64 {
        self.wq[k - 1] / self.period
    }

    /// Sideband-0 response of the output to the drive `exp(j w t)`, one per
    /// frequency (Hz). Non-finite entries mark an overflowing frequency.
    pub fn pac(&self, freqs: &[f64]) -> Result<Vec<Complex64>, CoreError> {
        if !self.layout.drive {
            return Err(invalid("operator was built without a drive"));
        }
        if self.rows.is_empty() {
            return Err(invalid("operator holds the monodromy only"));
        }
        let (m, n, r) = (self.steps, self.nodes, self.layout.r);
        let zero = Complex64::new(0.0, 0.0);
        let out = freqs
            .par_iter()
            .map(|&f| {
                let om = 2.0 * std::f64::consts::PI * f;
                let u: Vec<Complex64> = self
                    .tau
                    .iter()
                    .map(|&t| Complex64::from_polar(1.0, t * om))
                    .collect();
                let mut qm1: Vec<Complex64> = self.q0.iter().map(|q| q * u[0]).collect();
                let mut qm2 = vec![zero; r];
                let mut tmp = vec![zero; r];
                let mut next = vec![zero; r];
                let mut yf = vec![zero; m];
                let mut g = vec![zero; n];
                for k in 1..m {
                    let (a1, a2) = (self.a(k, 1), self.a(k, 2));
                    for i in 0..r {
                        tmp[i] = qm1[i] * a1 + if a2 != 0.0 { qm2[i] * a2 } else { zero };
                    }
                    let row = self.row(k);
                    let o = &row[self.layout.o()];
                    let fy = Complex64::new(row[self.layout.fy()][0], row[self.layout.fy()][1]);
                    let mut dot = zero;
                    for i in 0..r {
                        dot += tmp[i] * o[i];
                    }
                    yf[k] = fy * u[k] - dot;
                    if k == m - 1 {
                        for (p, (gp, fx)) in g.iter_mut().zip(&self.fx_last).enumerate() {
                            let line = &self.xnr_last[p * r..(p + 1) * r];
                            let sum: Complex64 = tmp.iter().zip(line).map(|(t, x)| t * x).sum();
                            *gp = fx * u[k] - sum;
                        }
                    }
                    let h = &row[self.layout.h()];
                    let fq = &row[self.layout.fq()];
                    for i in 0..r {
                        let line = &h[i * r..(i + 1) * r];
                        let (mut re, mut im) = (0.0, 0.0);
                        for (hv, t) in line.iter().zip(&tmp) {
                            re += hv * t.re;
                            im += hv * t.im;
                        }
                        next[i] = Complex64::new(fq[2 * i], fq[2 * i + 1]) * u[k]
                            - Complex64::new(re, im);
                    }
                    std::mem::swap(&mut qm2, &mut qm1);
                    std::mem::swap(&mut qm1, &mut next);
                }
                let gamma = Complex64::from_polar(1.0, om * self.period);
                let mut a: Vec<Complex64> =
                    self.phi.iter().map(|&v| Complex64::new(-v, 0.0)).collect();
                for p in 0..n {
                    a[p * n + p] += gamma;
                }
                let mut xi = g;
                if !solve_complex(&mut a, &mut xi, n) {
                    return Complex64::new(f64::NAN, f64::NAN);
                }
                let mut total = zero;
                for k in 1..m {
                    let mut y = yf[k];
                    for (x, h) in xi.iter().zip(&self.yh[k * n..(k + 1) * n]) {
                        y += x * h;
                    }
                    total += u[k].conj() * y * self.quadrature(k);
                }
                total
            })
            .collect();
        Ok(out)
    }

    /// Per-sideband node adjoints `Z_r` for `r = -K..K`, row-major
    /// `(freqs, 2K+1, n)`: `Z_r[p]` is the sideband-0 output response to a
    /// unit current `exp(j (w + r w0) t)` injected into node `p` -- the
    /// transfer the cyclostationary fold contracts with each source's
    /// harmonics.
    pub fn adjoint(
        &self,
        freqs: &[f64],
        max_sideband: usize,
        fundamental: f64,
    ) -> Result<Vec<Complex64>, CoreError> {
        if self.rows.is_empty() {
            return Err(invalid("operator holds the monodromy only"));
        }
        let (m, n, r) = (self.steps, self.nodes, self.layout.r);
        let zero = Complex64::new(0.0, 0.0);
        let bands = 2 * max_sideband + 1;
        let w0 = 2.0 * std::f64::consts::PI * fundamental;
        // exp(j r w0 tau_k), samples 1..M-1 (M-1 x bands).
        let shifts: Vec<Complex64> = (1..m)
            .flat_map(|k| {
                let t = self.tau[k];
                (0..bands).map(move |b| {
                    let rr = b as f64 - max_sideband as f64;
                    Complex64::from_polar(1.0, w0 * (t * rr))
                })
            })
            .collect();
        let per_freq: Vec<Result<Vec<Complex64>, CoreError>> = freqs
            .par_iter()
            .map(|&f| {
                let om = 2.0 * std::f64::consts::PI * f;
                let phase = |k: usize| Complex64::from_polar(1.0, -(self.tau[k] * om));
                let weight = |k: usize| phase(k) * self.quadrature(k);
                let mut lam = vec![zero; m * n];
                let row = self.row(m - 1);
                let phi_last = weight(m - 1);
                let mut rho1: Vec<Complex64> =
                    row[self.layout.o()].iter().map(|&o| phi_last * o).collect();
                let mut rho2 = vec![zero; r];
                for (p, &wn) in row[self.layout.wn()].iter().enumerate() {
                    lam[(m - 1) * n + p] = phi_last * wn;
                }
                let mut pi = vec![zero; r];
                let mut next = vec![zero; r];
                for k in (1..m - 1).rev() {
                    let a1 = self.a(k + 1, 1);
                    let two = k + 2 < m;
                    let a2 = if two { self.a(k + 2, 2) } else { 0.0 };
                    for i in 0..r {
                        pi[i] = -(rho1[i] * a1 + if two { rho2[i] * a2 } else { zero });
                    }
                    let row = self.row(k);
                    let phik = weight(k);
                    let gn = &row[self.layout.gn()];
                    let wn = &row[self.layout.wn()];
                    for p in 0..n {
                        let (mut re, mut im) = (0.0, 0.0);
                        for i in 0..r {
                            let g = gn[i * n + p];
                            re += g * pi[i].re;
                            im += g * pi[i].im;
                        }
                        lam[k * n + p] = phik * wn[p] + Complex64::new(re, im);
                    }
                    let h = &row[self.layout.h()];
                    let o = &row[self.layout.o()];
                    for (j, value) in next.iter_mut().enumerate() {
                        *value = phik * o[j];
                    }
                    for i in 0..r {
                        let line = &h[i * r..(i + 1) * r];
                        let p_i = pi[i];
                        for (value, &hv) in next.iter_mut().zip(line) {
                            *value += p_i * hv;
                        }
                    }
                    std::mem::swap(&mut rho2, &mut rho1);
                    std::mem::swap(&mut rho1, &mut next);
                }
                let (a1, a2) = (self.a(1, 1), self.a(2, 2));
                let pi0: Vec<Complex64> = (0..r).map(|i| -(rho1[i] * a1 + rho2[i] * a2)).collect();
                let mut mu: Vec<Complex64> = (0..n)
                    .map(|p| {
                        let sum: Complex64 = pi0
                            .iter()
                            .enumerate()
                            .map(|(i, v)| v * self.c0p[i * n + p])
                            .sum();
                        -sum
                    })
                    .collect();
                let gamma = Complex64::from_polar(1.0, om * self.period);
                let mut a: Vec<Complex64> =
                    self.b0.iter().map(|&v| Complex64::new(v, 0.0)).collect();
                for p in 0..n {
                    a[p * n + p] += gamma;
                }
                if !solve_complex(&mut a, &mut mu, n) {
                    return Err(singular());
                }
                let mut z = vec![zero; bands * n];
                for k in 1..m {
                    let block = &self.lam_l[k * n * n..(k + 1) * n * n];
                    let e = phase(k).conj();
                    let shift = &shifts[(k - 1) * bands..k * bands];
                    for p in 0..n {
                        let mut value = lam[k * n + p];
                        for q in 0..n {
                            value += mu[q] * block[p * n + q];
                        }
                        if !(value.re.is_finite() && value.im.is_finite()) {
                            return Err(CoreError::InvalidInput {
                                analysis: ANALYSIS,
                                detail: "adjoint overflow",
                            });
                        }
                        let base = value * e;
                        for (b, s) in shift.iter().enumerate() {
                            z[b * n + p] += base * s;
                        }
                    }
                }
                Ok(z)
            })
            .collect();
        let mut out = Vec::with_capacity(freqs.len() * bands * n);
        for z in per_freq {
            out.extend(z?);
        }
        Ok(out)
    }

    /// Fourier coefficients `(1/T) int v(t) exp(-j d w0 t) dt` of per-step
    /// samples (`values`: samples `1..M-1`, row-major `(M-1) x columns`) for
    /// `|d| < count/2`, laid out like an FFT of length `count` (row
    /// `d mod count`), row-major `count x columns`.
    pub fn harmonics(
        &self,
        values: &[Complex64],
        columns: usize,
        count: usize,
        fundamental: f64,
    ) -> Result<Vec<Complex64>, CoreError> {
        let samples = self.steps - 1;
        if count == 0 || values.len() != samples * columns {
            return Err(invalid("harmonic samples do not match the record"));
        }
        let w0 = 2.0 * std::f64::consts::PI * fundamental;
        let half = (count - 1) / 2;
        let mut out = vec![Complex64::new(0.0, 0.0); count * columns];
        out.par_chunks_mut(columns.max(1))
            .enumerate()
            .for_each(|(slot, line)| {
                // slot = d mod count, |d| <= half
                let d = if slot <= half {
                    slot as f64
                } else if count - slot <= half {
                    -((count - slot) as f64)
                } else {
                    return;
                };
                for k in 0..samples {
                    let t = self.tau[k + 1];
                    let e = Complex64::from_polar(1.0, -(w0 * (d * t))) * self.quadrature(k + 1);
                    let row = &values[k * columns..(k + 1) * columns];
                    for (o, v) in line.iter_mut().zip(row) {
                        *o += e * v;
                    }
                }
            });
        Ok(out)
    }
}

/// The exact one-period node monodromy `d x(T) / d x(0)` of the engine's own
/// orbit record (the PSS shooting Jacobian is this minus the identity),
/// row-major `n x n`. Same factorisation and charge-row recurrence as the
/// PAC operator; no device is re-evaluated, for any device family.
pub fn shooting_monodromy(record: &OrbitRecord<'_>) -> Result<Vec<f64>, CoreError> {
    let op = DiscreteOrbitOperator::assemble(record, &[], None, Mode::Monodromy)?;
    Ok(op.phi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(steps: usize, period: f64) -> Vec<f64> {
        (0..=steps)
            .map(|k| period * k as f64 / steps as f64)
            .collect()
    }

    fn backward_euler(tau: &[f64]) -> Vec<f64> {
        let mut coef = vec![0.0; 3 * tau.len()];
        for k in 1..tau.len() {
            let h = tau[k] - tau[k - 1];
            coef[3 * k] = 1.0 / h;
            coef[3 * k + 1] = -1.0 / h;
        }
        coef
    }

    /// A driven RC node on a uniform backward-Euler grid. An input coupling is
    /// the residual's derivative (`J dx + Gin du = 0`), so a unit `Gin` is a
    /// unit current drawn from the node: the periodic discrete response is
    /// `-1 / (G + C (1 - e^{-j w h}) / h)` at every sample, and PAC returns
    /// exactly that; the monodromy is `(C/h / (G + C/h))^steps`.
    #[test]
    fn rc_pac_and_monodromy_match_the_closed_form() {
        let (steps, period, g, c) = (64, 1e-3, 2e-3, 1e-6);
        let tau = uniform(steps, period);
        let m = tau.len();
        let coef = backward_euler(&tau);
        let gv = vec![g; m];
        let cv = vec![c; m];
        let index = [0usize];
        let record = OrbitRecord {
            tau: &tau,
            period,
            coefficients: &coef,
            g: Stack::packed(1, 1, &index, &gv),
            c: Stack::packed(1, 1, &index, &cv),
            nodes: 1,
            internal: 0,
        };
        let ones = vec![1.0; m];
        let zeros = vec![0.0; m];
        let amps = [Complex64::new(1.0, 0.0)];
        let drive = Drive {
            g: Stack::packed(1, 1, &index, &ones),
            c: Stack::packed(1, 1, &index, &zeros),
            amplitudes: &amps,
        };
        let op = DiscreteOrbitOperator::build(&record, &[1.0], Some(&drive)).unwrap();
        let h = period / steps as f64;
        let freqs = [10.0, 159.0, 777.7, 4000.0];
        let got = op.pac(&freqs).unwrap();
        for (&f, y) in freqs.iter().zip(&got) {
            let om = 2.0 * std::f64::consts::PI * f;
            let want = Complex64::new(-1.0, 0.0)
                / (Complex64::new(g, 0.0)
                    + (Complex64::new(1.0, 0.0) - Complex64::from_polar(1.0, -om * h)) * (c / h));
            assert!(
                (y - want).norm() <= 1e-10 * want.norm(),
                "{f}: {y} vs {want}"
            );
        }
        let rho: f64 = (c / h) / (g + c / h);
        let want = rho.powi(steps as i32);
        let phi = shooting_monodromy(&record).unwrap();
        assert!(
            (phi[0] - want).abs() <= 1e-12 * want,
            "{} vs {want}",
            phi[0]
        );
        assert!((op.monodromy()[0] - want).abs() <= 1e-12 * want);
    }

    /// A two-node time-varying circuit with one device-private unknown: the
    /// sideband-0 node adjoint equals the PAC response to a unit current
    /// injected into that node -- a residual coupling of `-1` (the adjoint is
    /// the forward operator's exact transpose) -- and the harmonics of a
    /// constant are its mean.
    #[test]
    fn adjoint_matches_forward_node_injection() {
        let (steps, period) = (96, 2e-3);
        let tau = uniform(steps, period);
        let m = tau.len();
        // gear2 after a backward-Euler first step.
        let mut coef = backward_euler(&tau);
        let h = period / steps as f64;
        for k in 2..m {
            coef[3 * k] = 1.5 / h;
            coef[3 * k + 1] = -2.0 / h;
            coef[3 * k + 2] = 0.5 / h;
        }
        let s = 3; // nodes 0, 1; internal 2
        let mut gv = Vec::new();
        let mut cv = Vec::new();
        for &t in &tau {
            let phase = 2.0 * std::f64::consts::PI * t / period;
            let gsw = 1e-3 * (1.5 + phase.sin()); // a switched conductance
            let mut gd = vec![0.0; s * s];
            gd[0] = 1e-4 + gsw;
            gd[1] = -gsw;
            gd[s] = -gsw;
            gd[s + 1] = gsw + 2e-4;
            // node 1 <-> internal 2 through a private resistor
            gd[s + 2] = -5e-4;
            gd[2 * s + 1] = -5e-4;
            gd[2 * s + 2] = 5e-4 + 1e-5;
            gd[s + 1] += 5e-4;
            gv.extend(gd);
            let mut cd = vec![0.0; s * s];
            cd[0] = 1e-7;
            cd[s + 1] = 2e-7 * (1.0 + 0.3 * phase.cos());
            cd[2 * s + 2] = 5e-8;
            cd[s + 2] = -1e-8;
            cd[2 * s + 1] = -1e-8;
            cv.extend(cd);
        }
        let record = OrbitRecord {
            tau: &tau,
            period,
            coefficients: &coef,
            g: Stack::dense(s, s, &gv),
            c: Stack::dense(s, s, &cv),
            nodes: 2,
            internal: 1,
        };
        let weights = [0.0, 1.0];
        let adj = DiscreteOrbitOperator::build(&record, &weights, None).unwrap();
        let freqs = [3.0, 120.0, 900.0];
        let k = 2;
        let z = adj.adjoint(&freqs, k, 1.0 / period).unwrap();
        let bands = 2 * k + 1;
        for node in 0..2 {
            let mut gin = vec![0.0; m * s];
            for step in 0..m {
                gin[step * s + node] = 1.0;
            }
            let cin = vec![0.0; m * s];
            let amps = [Complex64::new(1.0, 0.0)];
            let drive = Drive {
                g: Stack::dense(s, 1, &gin),
                c: Stack::dense(s, 1, &cin),
                amplitudes: &amps,
            };
            let fwd = DiscreteOrbitOperator::build(&record, &weights, Some(&drive)).unwrap();
            let pac = fwd.pac(&freqs).unwrap();
            for (fi, y) in pac.iter().enumerate() {
                let zr = z[fi * bands * 2 + k * 2 + node];
                assert!(
                    (zr + y).norm() <= 1e-9 * y.norm(),
                    "node {node} f{fi}: {zr} vs {y}"
                );
            }
        }
        let values = vec![Complex64::new(2.5, -1.0); m - 1];
        let harm = adj.harmonics(&values, 1, 6, 1.0 / period).unwrap();
        assert!((harm[0] - values[0]).norm() < 1e-12);
        assert!(harm[1].norm() < 1e-12 && harm[3].norm() == 0.0);
    }

    #[test]
    fn rejects_mismatched_records() {
        let tau = [0.0, 1.0];
        let coef = [0.0; 6];
        let v = [1.0, 1.0];
        let index = [0usize];
        let record = OrbitRecord {
            tau: &tau,
            period: 1.0,
            coefficients: &coef,
            g: Stack::packed(1, 1, &index, &v),
            c: Stack::packed(1, 1, &index, &v),
            nodes: 1,
            internal: 0,
        };
        assert!(DiscreteOrbitOperator::build(&record, &[1.0], None).is_err());
    }
}
