//! Linear time-varying (LTV) transient noise along a large-signal trajectory.
//!
//! The caller linearizes the circuit at every time point of a noiseless
//! transient, giving `G_k`, `C_k` (n x n), the white-noise injection matrix
//! `B` (n x ns) with per-step one-sided PSDs `S_w` (ns x steps), and the
//! flicker injection `B_f` (n x nf) with per-step coefficients `K` (nf x steps,
//! `S_fl = K / f`). The noise voltage obeys
//! `d/dt[C dv] + G dv = i_n(t)`, discretized with backward Euler:
//!
//! ```text
//! A_k v_k = C_{k-1}/h v_{k-1} + B u_k + B_f diag(sqrt K_k) sum_i x_k(i)
//! A_k     = C_k/h + G_k
//! u_k     ~ N(0, S_w / (2 h))                       (white)
//! x_k(i)  = f_i x_{k-1}(i) + w,  f_i = exp(-h/tau_i), w ~ N(0, dln (1 - f_i^2))
//! ```
//!
//! Flicker noise is a sum of Ornstein-Uhlenbeck processes with time constants
//! `tau_i` spaced `dln` apart in ln(tau); their sum has a 1/f spectrum between
//! 1/(2 pi tau_max) and 1/(2 pi tau_min), and its amplitude follows the bias
//! through `sqrt K_k` (a device that switches off stops contributing).
//!
//! Three outputs, all from the same discrete system:
//!
//! * [`LtvSystem::functional_cov`] -- the exact covariance of linear functionals
//!   `F_a = sum_k c_a(k) e^T v_k` (a CDS difference, a sum of integrator
//!   samples). The OU states start stationary (Cov = dln I) and stay so, so only
//!   the node block, the node/OU cross block and the functional accumulators are
//!   propagated: O(n^2 m + n^3) per step with m = nf * ntau, not O((n+m)^3).
//! * [`LtvSystem::probe_variance`] -- the exact variance of probe combinations
//!   `e_p^T v_k` at every step (a kT/C check, a noise-vs-time trace).
//! * [`LtvSystem::monte_carlo`] -- sampled trajectories, read at chosen steps.

// Dense kernels written as explicit index loops (row-major offsets are the
// point); `!(x > y)` checks are deliberate so NaN inputs are rejected.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::neg_cmp_op_on_partial_ord
)]

use rayon::prelude::*;

use crate::error::CoreError;

/// A stack of row-major `rows x cols` matrices, one per time step, stored
/// either dense (`values` is steps x rows x cols) or packed: every matrix has
/// the same structural nonzeros at the flat row-major positions `index`, and
/// `values` is steps x index.len(). A transient's linearization is packed
/// (its sparsity is fixed by the topology), which keeps a long record small;
/// kernels expand one step at a time into a dense scratch matrix.
#[derive(Clone, Copy, Debug)]
pub struct Stack<'a> {
    pub rows: usize,
    pub cols: usize,
    pub index: Option<&'a [usize]>,
    pub values: &'a [f64],
}

impl<'a> Stack<'a> {
    pub fn dense(rows: usize, cols: usize, values: &'a [f64]) -> Self {
        Self {
            rows,
            cols,
            index: None,
            values,
        }
    }

    pub fn packed(rows: usize, cols: usize, index: &'a [usize], values: &'a [f64]) -> Self {
        Self {
            rows,
            cols,
            index: Some(index),
            values,
        }
    }

    fn per_step(&self) -> usize {
        self.index.map_or(self.rows * self.cols, <[usize]>::len)
    }

    /// Whether this holds `steps` matrices of `rows x cols`.
    pub fn fits(&self, steps: usize, rows: usize, cols: usize) -> bool {
        self.rows == rows
            && self.cols == cols
            && self.values.len() == steps * self.per_step()
            && self
                .index
                .is_none_or(|index| index.iter().all(|&i| i < rows * cols))
    }

    /// Matrix `k` written densely into `out` (rows * cols).
    pub fn fill(&self, k: usize, out: &mut [f64]) {
        let per = self.per_step();
        let values = &self.values[k * per..(k + 1) * per];
        match self.index {
            None => out.copy_from_slice(values),
            Some(index) => {
                out.iter_mut().for_each(|x| *x = 0.0);
                for (&i, &v) in index.iter().zip(values) {
                    out[i] = v;
                }
            }
        }
    }
}

/// Borrowed LTV system. All matrices are row-major and contiguous.
pub struct LtvSystem<'a> {
    pub n: usize,
    pub steps: usize,
    pub t: &'a [f64],
    /// steps of n x n
    pub g: Stack<'a>,
    /// steps of n x n
    pub c: Stack<'a>,
    pub ns: usize,
    /// n * ns
    pub b: &'a [f64],
    /// ns * steps, one-sided white PSD (A^2/Hz) of each source
    pub sw: &'a [f64],
    pub nf: usize,
    /// n * nf
    pub bf: &'a [f64],
    /// nf * steps, flicker coefficient K (S = K / f)
    pub kf: &'a [f64],
    pub taus: &'a [f64],
    pub dln: f64,
}

/// Per-step discrete matrices, reused across steps.
struct StepWork {
    gk: Vec<f64>,
    ck: Vec<f64>,
    lu: Vec<f64>,
    piv: Vec<usize>,
    mv: Vec<f64>,
    qw: Vec<f64>,
    d: Vec<f64>,
    ab: Vec<f64>,
}

impl StepWork {
    fn new(n: usize, ns: usize, nf: usize) -> Self {
        Self {
            gk: vec![0.0; n * n],
            ck: vec![0.0; n * n],
            lu: vec![0.0; n * n],
            piv: vec![0; n],
            mv: vec![0.0; n * n],
            qw: vec![0.0; n * n],
            d: vec![0.0; n * nf],
            ab: vec![0.0; n * ns],
        }
    }
}

/// In-place LU with partial pivoting of a row-major n x n matrix.
fn lu_factor(a: &mut [f64], piv: &mut [usize], n: usize) -> bool {
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].abs();
        for r in k + 1..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                p = r;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return false;
        }
        piv[k] = p;
        if p != k {
            for col in 0..n {
                a.swap(k * n + col, p * n + col);
            }
        }
        let pivot = a[k * n + k];
        for r in k + 1..n {
            let l = a[r * n + k] / pivot;
            a[r * n + k] = l;
            if l != 0.0 {
                for col in k + 1..n {
                    a[r * n + col] -= l * a[k * n + col];
                }
            }
        }
    }
    true
}

/// Solve A X = R in place for a row-major n x r right-hand side.
fn lu_solve(lu: &[f64], piv: &[usize], n: usize, x: &mut [f64], r: usize) {
    if r == 0 {
        return;
    }
    for k in 0..n {
        let p = piv[k];
        if p != k {
            for col in 0..r {
                x.swap(k * r + col, p * r + col);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let l = lu[i * n + k];
            if l != 0.0 {
                for col in 0..r {
                    x[i * r + col] -= l * x[k * r + col];
                }
            }
        }
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            let u = lu[i * n + k];
            if u != 0.0 {
                for col in 0..r {
                    x[i * r + col] -= u * x[k * r + col];
                }
            }
        }
        let d = lu[i * n + i];
        for col in 0..r {
            x[i * r + col] /= d;
        }
    }
}

impl<'a> LtvSystem<'a> {
    pub fn validate(&self) -> Result<(), CoreError> {
        let (n, s) = (self.n, self.steps);
        let bad = |what: &str| Err(CoreError::LtvInput(what.to_string()));
        if s < 2 || n == 0 {
            return bad("need at least two time points and one node");
        }
        if self.t.len() != s {
            return bad("t length != steps");
        }
        if !self.g.fits(s, n, n) || !self.c.fits(s, n, n) {
            return bad("G/C must be steps x n x n (dense, or packed with in-range indices)");
        }
        if self.b.len() != n * self.ns || self.sw.len() != self.ns * s {
            return bad("B must be n x ns and S_w ns x steps");
        }
        if self.bf.len() != n * self.nf || self.kf.len() != self.nf * s {
            return bad("B_f must be n x nf and K nf x steps");
        }
        if self.nf > 0 && (self.taus.is_empty() || !(self.dln > 0.0)) {
            return bad("flicker needs taus and dln > 0");
        }
        for k in 1..s {
            if !(self.t[k] > self.t[k - 1]) {
                return bad("t must be strictly increasing");
            }
        }
        Ok(())
    }

    /// LU of A_k and, as requested, Mv = A^-1 C_{k-1}/h, Qw, D.
    fn step(
        &self,
        k: usize,
        w: &mut StepWork,
        white: bool,
        flicker: bool,
        cov: bool,
    ) -> Result<f64, CoreError> {
        let n = self.n;
        let h = self.t[k] - self.t[k - 1];
        let nn = n * n;
        self.g.fill(k, &mut w.gk);
        self.c.fill(k, &mut w.ck);
        for i in 0..nn {
            w.lu[i] = w.ck[i] / h + w.gk[i];
        }
        if !lu_factor(&mut w.lu, &mut w.piv, n) {
            return Err(CoreError::LtvSingular(format!(
                "singular C/h + G at step {k} (t = {:.6e})",
                self.t[k]
            )));
        }
        if !cov {
            return Ok(h);
        }
        self.c.fill(k - 1, &mut w.mv);
        for i in 0..nn {
            w.mv[i] /= h;
        }
        lu_solve(&w.lu, &w.piv, n, &mut w.mv, n);
        w.qw.iter_mut().for_each(|x| *x = 0.0);
        if white && self.ns > 0 {
            let ns = self.ns;
            w.ab.copy_from_slice(self.b);
            lu_solve(&w.lu, &w.piv, n, &mut w.ab, ns);
            for j in 0..ns {
                let s = self.sw[j * self.steps + k] / (2.0 * h);
                if s == 0.0 {
                    continue;
                }
                for r in 0..n {
                    let ar = w.ab[r * ns + j] * s;
                    if ar == 0.0 {
                        continue;
                    }
                    for c in 0..n {
                        w.qw[r * n + c] += ar * w.ab[c * ns + j];
                    }
                }
            }
        }
        if flicker && self.nf > 0 {
            let nf = self.nf;
            w.d.copy_from_slice(self.bf);
            lu_solve(&w.lu, &w.piv, n, &mut w.d, nf);
            for j in 0..nf {
                let a = self.kf[j * self.steps + k].max(0.0).sqrt();
                for r in 0..n {
                    w.d[r * nf + j] *= a;
                }
            }
        }
        Ok(h)
    }

    /// Covariance propagation. `coef` is steps x na (row k weights e^T v_k),
    /// `probes` is np x n; returns (Paa as na x na, probe variances steps x np).
    fn propagate(
        &self,
        coef: &[f64],
        na: usize,
        e: &[f64],
        probes: &[f64],
        np: usize,
        white: bool,
        flicker: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
        self.validate()?;
        let (n, s) = (self.n, self.steps);
        if coef.len() != s * na || (na > 0 && e.len() != n) || probes.len() != np * n {
            return Err(CoreError::LtvInput("coef/e/probe shapes".into()));
        }
        let nf = if flicker { self.nf } else { 0 };
        let nt = self.taus.len();
        let m = nf * nt;
        let dln = self.dln;
        let mut w = StepWork::new(n, self.ns, self.nf);
        let mut pvv = vec![0.0; n * n];
        let mut pvx = vec![0.0; n * m];
        let mut pva = vec![0.0; n * na];
        let mut pxa = vec![0.0; m * na];
        let mut paa = vec![0.0; na * na];
        let mut tm = vec![0.0; n * m];
        let mut y = vec![0.0; n * nf];
        let mut z = vec![0.0; nf * na];
        let mut tmp = vec![0.0; n * n];
        let mut nvv = vec![0.0; n * n];
        let mut nva = vec![0.0; n * na];
        let mut f = vec![0.0; nt];
        let mut sv = vec![0.0; n];
        let mut xe = vec![0.0; m];
        let mut pe = vec![0.0; na];
        let mut trace = vec![0.0; s * np];
        let mut h_prev = f64::NAN;
        for k in 1..s {
            let h = self.step(k, &mut w, white, flicker, true)?;
            let (mv, d) = (&w.mv, &w.d);
            if m > 0 {
                if h != h_prev {
                    for i in 0..nt {
                        f[i] = (-h / self.taus[i]).exp();
                    }
                    h_prev = h;
                }
                // T = Mv Pvx
                tm.iter_mut().for_each(|x| *x = 0.0);
                for r in 0..n {
                    for q in 0..n {
                        let a = mv[r * n + q];
                        if a != 0.0 {
                            let (tr, pq) = (r * m, q * m);
                            for col in 0..m {
                                tm[tr + col] += a * pvx[pq + col];
                            }
                        }
                    }
                }
                for r in 0..n {
                    for j in 0..nf {
                        let mut acc = 0.0;
                        for i in 0..nt {
                            acc += f[i] * tm[r * m + j * nt + i];
                        }
                        y[r * nf + j] = acc;
                    }
                }
                for j in 0..nf {
                    for a in 0..na {
                        let mut acc = 0.0;
                        for i in 0..nt {
                            acc += f[i] * pxa[(j * nt + i) * na + a];
                        }
                        z[j * na + a] = acc;
                    }
                }
            }
            // Pvv <- Mv Pvv Mv^T + Qw
            for r in 0..n {
                for col in 0..n {
                    let mut acc = 0.0;
                    for q in 0..n {
                        acc += mv[r * n + q] * pvv[q * n + col];
                    }
                    tmp[r * n + col] = acc;
                }
            }
            for r in 0..n {
                for col in 0..n {
                    let mut acc = w.qw[r * n + col];
                    for q in 0..n {
                        acc += tmp[r * n + q] * mv[col * n + q];
                    }
                    nvv[r * n + col] = acc;
                }
            }
            for r in 0..n {
                for a in 0..na {
                    let mut acc = 0.0;
                    for q in 0..n {
                        acc += mv[r * n + q] * pva[q * na + a];
                    }
                    nva[r * na + a] = acc;
                }
            }
            if m > 0 {
                let g = dln * nt as f64;
                for r in 0..n {
                    for col in 0..n {
                        let mut acc = 0.0;
                        for j in 0..nf {
                            let (drj, dcj) = (d[r * nf + j], d[col * nf + j]);
                            acc += y[r * nf + j] * dcj + drj * y[col * nf + j] + g * drj * dcj;
                        }
                        nvv[r * n + col] += acc;
                    }
                    for a in 0..na {
                        let mut acc = 0.0;
                        for j in 0..nf {
                            acc += d[r * nf + j] * z[j * na + a];
                        }
                        nva[r * na + a] += acc;
                    }
                }
                for r in 0..n {
                    for j in 0..nf {
                        let dd = dln * d[r * nf + j];
                        for i in 0..nt {
                            let col = j * nt + i;
                            pvx[r * m + col] = f[i] * tm[r * m + col] + dd;
                        }
                    }
                }
                for j in 0..nf {
                    for i in 0..nt {
                        let row = (j * nt + i) * na;
                        for a in 0..na {
                            pxa[row + a] *= f[i];
                        }
                    }
                }
            }
            std::mem::swap(&mut pvv, &mut nvv);
            std::mem::swap(&mut pva, &mut nva);
            for p in 0..np {
                let ep = &probes[p * n..(p + 1) * n];
                let mut acc = 0.0;
                for r in 0..n {
                    if ep[r] != 0.0 {
                        for q in 0..n {
                            acc += ep[r] * pvv[r * n + q] * ep[q];
                        }
                    }
                }
                trace[k * np + p] = acc;
            }
            let ck = &coef[k * na..(k + 1) * na];
            if ck.iter().any(|&c| c != 0.0) {
                for r in 0..n {
                    let mut acc = 0.0;
                    for q in 0..n {
                        acc += pvv[r * n + q] * e[q];
                    }
                    sv[r] = acc;
                }
                let ev: f64 = (0..n).map(|r| e[r] * sv[r]).sum();
                for a in 0..na {
                    pe[a] = (0..n).map(|r| e[r] * pva[r * na + a]).sum();
                }
                xe.iter_mut().for_each(|x| *x = 0.0);
                for r in 0..n {
                    if e[r] != 0.0 {
                        for col in 0..m {
                            xe[col] += e[r] * pvx[r * m + col];
                        }
                    }
                }
                for a in 0..na {
                    for b in 0..na {
                        paa[a * na + b] += ck[a] * pe[b] + ck[b] * pe[a] + ck[a] * ck[b] * ev;
                    }
                }
                for a in 0..na {
                    if ck[a] != 0.0 {
                        for r in 0..n {
                            pva[r * na + a] += ck[a] * sv[r];
                        }
                        for col in 0..m {
                            pxa[col * na + a] += ck[a] * xe[col];
                        }
                    }
                }
            }
        }
        Ok((paa, trace))
    }

    /// Exact covariance (na x na) of `F_a = sum_k coef[k, a] e^T v_k`.
    pub fn functional_cov(
        &self,
        coef: &[f64],
        na: usize,
        e: &[f64],
        white: bool,
        flicker: bool,
    ) -> Result<Vec<f64>, CoreError> {
        Ok(self.propagate(coef, na, e, &[], 0, white, flicker)?.0)
    }

    /// Exact variance of each probe `e_p^T v_k` at every step (steps x np).
    pub fn probe_variance(
        &self,
        probes: &[f64],
        np: usize,
        white: bool,
        flicker: bool,
    ) -> Result<Vec<f64>, CoreError> {
        let coef = vec![0.0; 0];
        Ok(self.propagate(&coef, 0, &[], probes, np, white, flicker)?.1)
    }

    /// Monte-Carlo noise trajectories read at `sample_steps` for each probe:
    /// returns samples x np x n_mc. Runs in parallel chunks with independent
    /// seeded streams, so the result depends only on `seed` and `n_mc`.
    #[allow(clippy::too_many_arguments)]
    pub fn monte_carlo(
        &self,
        sample_steps: &[usize],
        probes: &[f64],
        np: usize,
        n_mc: usize,
        seed: u64,
        white: bool,
        flicker: bool,
    ) -> Result<Vec<f64>, CoreError> {
        self.validate()?;
        let (n, s) = (self.n, self.steps);
        if probes.len() != np * n || sample_steps.iter().any(|&k| k >= s) {
            return Err(CoreError::LtvInput("probe/sample shapes".into()));
        }
        const CHUNK: usize = 32;
        let nchunks = n_mc.div_ceil(CHUNK);
        let ns_out = sample_steps.len();
        let parts: Result<Vec<Vec<f64>>, CoreError> = (0..nchunks)
            .into_par_iter()
            .map(|ci| {
                let width = CHUNK.min(n_mc - ci * CHUNK);
                self.mc_chunk(
                    sample_steps,
                    probes,
                    np,
                    width,
                    seed,
                    ci as u64,
                    white,
                    flicker,
                )
            })
            .collect();
        let parts = parts?;
        let mut out = vec![0.0; ns_out * np * n_mc];
        for (ci, part) in parts.iter().enumerate() {
            let width = CHUNK.min(n_mc - ci * CHUNK);
            for si in 0..ns_out {
                for p in 0..np {
                    for j in 0..width {
                        out[(si * np + p) * n_mc + ci * CHUNK + j] =
                            part[(si * np + p) * width + j];
                    }
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_chunk(
        &self,
        sample_steps: &[usize],
        probes: &[f64],
        np: usize,
        r: usize,
        seed: u64,
        chunk: u64,
        white: bool,
        flicker: bool,
    ) -> Result<Vec<f64>, CoreError> {
        let (n, s) = (self.n, self.steps);
        let ns = self.ns;
        let nf = if flicker { self.nf } else { 0 };
        let nt = self.taus.len();
        let mut rng = Rng::new(seed, chunk);
        let mut w = StepWork::new(n, ns, self.nf);
        let mut v = vec![0.0; n * r];
        let mut rhs = vec![0.0; n * r];
        let mut x = vec![0.0; nf * nt * r];
        let sd0 = self.dln.max(0.0).sqrt();
        for xi in x.iter_mut() {
            *xi = sd0 * rng.normal();
        }
        let mut xsum = vec![0.0; r];
        let mut u = vec![0.0; r];
        let mut f = vec![0.0; nt];
        let mut q = vec![0.0; nt];
        let mut h_prev = f64::NAN;
        let mut want: Vec<(usize, usize)> = sample_steps
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        want.sort_unstable();
        let mut wi = 0;
        let mut out = vec![0.0; sample_steps.len() * np * r];
        let record = |k: usize, v: &[f64], wi: &mut usize, out: &mut [f64]| {
            while *wi < want.len() && want[*wi].0 == k {
                let si = want[*wi].1;
                for p in 0..np {
                    let ep = &probes[p * n..(p + 1) * n];
                    for j in 0..r {
                        let mut acc = 0.0;
                        for i in 0..n {
                            acc += ep[i] * v[i * r + j];
                        }
                        out[(si * np + p) * r + j] = acc;
                    }
                }
                *wi += 1;
            }
        };
        record(0, &v, &mut wi, &mut out);
        for k in 1..s {
            let h = self.step(k, &mut w, white, flicker, false)?;
            // rhs = C_{k-1}/h v
            self.c.fill(k - 1, &mut w.ck);
            let cp = &w.ck;
            for i in 0..n {
                for j in 0..r {
                    rhs[i * r + j] = 0.0;
                }
                for q2 in 0..n {
                    let a = cp[i * n + q2] / h;
                    if a != 0.0 {
                        for j in 0..r {
                            rhs[i * r + j] += a * v[q2 * r + j];
                        }
                    }
                }
            }
            if white {
                for src in 0..ns {
                    let sd = (self.sw[src * s + k] / (2.0 * h)).max(0.0).sqrt();
                    if sd == 0.0 {
                        continue;
                    }
                    for uj in u.iter_mut() {
                        *uj = sd * rng.normal();
                    }
                    for i in 0..n {
                        let bij = self.b[i * ns + src];
                        if bij != 0.0 {
                            for j in 0..r {
                                rhs[i * r + j] += bij * u[j];
                            }
                        }
                    }
                }
            }
            if nf > 0 {
                if h != h_prev {
                    for i in 0..nt {
                        f[i] = (-h / self.taus[i]).exp();
                        q[i] = (self.dln * (1.0 - f[i] * f[i])).max(0.0).sqrt();
                    }
                    h_prev = h;
                }
                for src in 0..nf {
                    xsum.iter_mut().for_each(|z| *z = 0.0);
                    for i in 0..nt {
                        let base = (src * nt + i) * r;
                        for j in 0..r {
                            let xv = f[i] * x[base + j] + q[i] * rng.normal();
                            x[base + j] = xv;
                            xsum[j] += xv;
                        }
                    }
                    let a = self.kf[src * s + k].max(0.0).sqrt();
                    if a == 0.0 {
                        continue;
                    }
                    for i in 0..n {
                        let bij = self.bf[i * self.nf + src] * a;
                        if bij != 0.0 {
                            for j in 0..r {
                                rhs[i * r + j] += bij * xsum[j];
                            }
                        }
                    }
                }
            }
            lu_solve(&w.lu, &w.piv, n, &mut rhs, r);
            std::mem::swap(&mut v, &mut rhs);
            record(k, &v, &mut wi, &mut out);
        }
        Ok(out)
    }
}

/// Deterministic small-signal response to input perturbations along a
/// linearized trajectory, with the transient's own integration rule.
///
/// Per sample `k >= 1`, with `dq_j = C_j dx_j + Cin_j du_j` and the
/// integrator's scaled coefficients `[a0, a1, a2]` (row `k`; `dq_{-1} = dq_0`):
///
/// ```text
/// G_k dx_k + Gin_k du_k + a0 dq_k + a1 dq_{k-1} + a2 dq_{k-2} = 0
/// ```
///
/// which is the first-order change of the transient's own residual, so it
/// reproduces the difference of two transients (perturbed minus nominal) to
/// second order in `du`. `dx_0` is the DC response `G_0 dx_0 = -Gin_0 du_0`
/// when `dc_start`, else zero. `du` holds `nr` independent perturbations
/// (nr x steps x ni); every step factors `G_k + a0 C_k` once for all of them.
/// Returns nr x steps x n.
#[allow(clippy::too_many_arguments)]
pub fn linear_response(
    n: usize,
    steps: usize,
    ni: usize,
    g: Stack<'_>,
    c: Stack<'_>,
    gin: Stack<'_>,
    cin: Stack<'_>,
    coef: &[f64],
    du: &[f64],
    nr: usize,
    dc_start: bool,
) -> Result<Vec<f64>, CoreError> {
    let nn = n * n;
    if steps == 0
        || n == 0
        || !g.fits(steps, n, n)
        || !c.fits(steps, n, n)
        || !gin.fits(steps, n, ni)
        || !cin.fits(steps, n, ni)
        || coef.len() != steps * 3
        || du.len() != nr * steps * ni
    {
        return Err(CoreError::LtvInput("linear_response: array shapes".into()));
    }
    // dense scratch for the current step's matrices
    let (mut gk, mut ck) = (vec![0.0; nn], vec![0.0; nn]);
    let (mut gik, mut cik) = (vec![0.0; n * ni], vec![0.0; n * ni]);
    let mut out = vec![0.0; nr * steps * n];
    let mut lu = vec![0.0; nn];
    let mut piv = vec![0usize; n];
    let mut rhs = vec![0.0; n * nr];
    // dq history per perturbation: [k-1], [k-2]
    let mut dq1 = vec![0.0; nr * n];
    let mut dq2 = vec![0.0; nr * n];
    let mut dq0 = vec![0.0; nr * n];
    // u-coupling helper: y = M u for M (n x ni, step k's), u = du[r, k, :]
    let couple = |m: &[f64], k: usize, r: usize, row: usize| -> f64 {
        // m is already step k's matrix; k picks the perturbation sample
        let mrow = &m[row * ni..(row + 1) * ni];
        let u = &du[(r * steps + k) * ni..(r * steps + k + 1) * ni];
        mrow.iter().zip(u).map(|(a, b)| a * b).sum()
    };
    // sample 0
    g.fill(0, &mut gk);
    c.fill(0, &mut ck);
    gin.fill(0, &mut gik);
    cin.fill(0, &mut cik);
    if dc_start && ni > 0 {
        lu.copy_from_slice(&gk);
        if !lu_factor(&mut lu, &mut piv, n) {
            return Err(CoreError::LtvSingular(
                "singular G at sample 0 (DC start)".into(),
            ));
        }
        for i in 0..n {
            for r in 0..nr {
                rhs[i * nr + r] = -couple(&gik, 0, r, i);
            }
        }
        lu_solve(&lu, &piv, n, &mut rhs, nr);
        for i in 0..n {
            for r in 0..nr {
                out[(r * steps) * n + i] = rhs[i * nr + r];
            }
        }
    }
    for r in 0..nr {
        let x0 = &out[(r * steps) * n..(r * steps + 1) * n];
        for i in 0..n {
            let mut q = couple(&cik, 0, r, i);
            for j in 0..n {
                q += ck[i * n + j] * x0[j];
            }
            dq1[r * n + i] = q;
        }
    }
    dq2.copy_from_slice(&dq1);
    for k in 1..steps {
        let (a0, a1, a2) = (coef[k * 3], coef[k * 3 + 1], coef[k * 3 + 2]);
        g.fill(k, &mut gk);
        c.fill(k, &mut ck);
        gin.fill(k, &mut gik);
        cin.fill(k, &mut cik);
        for i in 0..nn {
            lu[i] = gk[i] + a0 * ck[i];
        }
        if !lu_factor(&mut lu, &mut piv, n) {
            return Err(CoreError::LtvSingular(format!(
                "singular G + a0 C at sample {k}"
            )));
        }
        for i in 0..n {
            for r in 0..nr {
                let uin = couple(&gik, k, r, i) + a0 * couple(&cik, k, r, i);
                rhs[i * nr + r] = -(uin + a1 * dq1[r * n + i] + a2 * dq2[r * n + i]);
            }
        }
        lu_solve(&lu, &piv, n, &mut rhs, nr);
        for r in 0..nr {
            let base = (r * steps + k) * n;
            for i in 0..n {
                out[base + i] = rhs[i * nr + r];
            }
            for i in 0..n {
                let mut q = couple(&cik, k, r, i);
                for j in 0..n {
                    q += ck[i * n + j] * out[base + j];
                }
                dq0[r * n + i] = q;
            }
        }
        std::mem::swap(&mut dq2, &mut dq1); // dq2 <- old dq1
        std::mem::swap(&mut dq1, &mut dq0); // dq1 <- new
    }
    Ok(out)
}

/// xoshiro256++ seeded through splitmix64; normals by the polar method.
struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64, stream: u64) -> Self {
        let mut z = seed ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let (a, b) = (self.uniform(), self.uniform());
            let r2 = a * a + b * b;
            if r2 > 0.0 && r2 < 1.0 {
                let m = (-2.0 * r2.ln() / r2).sqrt();
                self.spare = Some(b * m);
                return a * m;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One RC node driven by a resistor's thermal noise: the stationary
    /// backward-Euler variance is kT/C * 2/(2 + h/RC).
    #[test]
    fn rc_ktc_variance() {
        let (r, cap, kt) = (1e5, 2e-15, 1.380649e-23 * 300.0);
        let steps = 400;
        let h = 0.02e-9;
        let t: Vec<f64> = (0..steps).map(|k| k as f64 * h).collect();
        let g = vec![1.0 / r; steps];
        let c = vec![cap; steps];
        let sw = vec![4.0 * kt / r; steps];
        let sys = LtvSystem {
            n: 1,
            steps,
            t: &t,
            g: Stack::dense(1, 1, &g),
            c: Stack::dense(1, 1, &c),
            ns: 1,
            b: &[1.0],
            sw: &sw,
            nf: 0,
            bf: &[],
            kf: &[],
            taus: &[],
            dln: 0.0,
        };
        let var = sys.probe_variance(&[1.0], 1, true, false).unwrap();
        let expect = kt / cap * 2.0 / (2.0 + h / (r * cap));
        assert!(
            (var[steps - 1] / expect - 1.0).abs() < 1e-6,
            "{} vs {}",
            var[steps - 1],
            expect
        );
        let mc = sys
            .monte_carlo(&[steps - 1], &[1.0], 1, 4000, 7, true, false)
            .unwrap();
        let mean_sq = mc.iter().map(|x| x * x).sum::<f64>() / mc.len() as f64;
        assert!((mean_sq / expect - 1.0).abs() < 0.08);
        // functional = v at the last step
        let mut coef = vec![0.0; steps];
        coef[steps - 1] = 1.0;
        let cov = sys.functional_cov(&coef, 1, &[1.0], true, false).unwrap();
        assert!((cov[0] / var[steps - 1] - 1.0).abs() < 1e-12);
    }

    /// RC low-pass driven from an input through R: a unit input step gives
    /// the backward-Euler discrete response 1 - (1 + h/RC)^-k from a DC start.
    #[test]
    fn linear_response_rc_step() {
        let (r, cap, h, steps) = (1e3, 1e-12, 1e-10, 50);
        let g = vec![1.0 / r; steps];
        let c = vec![cap; steps];
        let gin = vec![-1.0 / r; steps]; // residual (v - u)/R: d/du = -1/R
        let cin = vec![0.0; steps];
        let mut coef = vec![0.0; steps * 3];
        for k in 1..steps {
            coef[k * 3] = 1.0 / h;
            coef[k * 3 + 1] = -1.0 / h;
        }
        let du: Vec<f64> = (0..steps).map(|k| if k >= 1 { 1.0 } else { 0.0 }).collect();
        let out = linear_response(
            1,
            steps,
            1,
            Stack::dense(1, 1, &g),
            Stack::dense(1, 1, &c),
            Stack::dense(1, 1, &gin),
            Stack::dense(1, 1, &cin),
            &coef,
            &du,
            1,
            true,
        )
        .unwrap();
        for k in 0..steps {
            let expect = 1.0 - (1.0 + h / (r * cap)).powi(-(k as i32));
            assert!(
                (out[k] - expect).abs() < 1e-12,
                "k={k}: {} vs {expect}",
                out[k]
            );
        }
    }

    #[test]
    fn lu_roundtrip() {
        let a0 = vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let mut a = a0.clone();
        let mut piv = vec![0; 3];
        assert!(lu_factor(&mut a, &mut piv, 3));
        let mut x = vec![1.0, 2.0, 3.0];
        lu_solve(&a, &piv, 3, &mut x, 1);
        for i in 0..3 {
            let s: f64 = (0..3).map(|j| a0[i * 3 + j] * x[j]).sum();
            assert!((s - [1.0, 2.0, 3.0][i]).abs() < 1e-12);
        }
    }
}
