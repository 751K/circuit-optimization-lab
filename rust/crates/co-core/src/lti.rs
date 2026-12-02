//! Linear time-invariant MNA assembly and complex frequency solves.

use crate::{
    CoreError,
    linalg::{LinearSystem, PrivateGroup, SPARSE_THRESHOLD},
    mna::Term,
};
use rayon::prelude::*;
use std::sync::OnceLock;

/// The frequency-domain scalar.
pub type Complex = num_complex::Complex64;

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
    /// The structural nonzeros `(row, column, g, c)` of `G + jωC`, row by
    /// row: what every frequency stamps.
    entries: Vec<(usize, usize, f64, f64)>,
    /// Device-private unknowns (see [`private_groups`]); the dense solve
    /// condenses them out, the sparse ordering eliminates them on its own.
    private_groups: Vec<PrivateGroup>,
    /// The [`LinearSystem`] each sweep copies, stamps and solves. Built on
    /// first use, so the storage choice, the sparse pattern and its ordering
    /// are found once per assembly rather than per frequency. The adjoint
    /// solves the transposed system from this same matrix's factors.
    template: OnceLock<LinearSystem<Complex>>,
}

/// Diagonal-preference threshold for a sparse factorisation, as for the
/// Newton Jacobians: accepting a diagonal within a tenth of the best
/// candidate keeps the factorisation close to its fill-reducing ordering.
const SPARSE_PIVOT_TOLERANCE: f64 = 0.1;

/// Unknowns whose rows and columns the assembled matrices touch only inside
/// one dense device's own terms (a compact model's internal nodes), grouped
/// per device with the device's other unknowns they couple to.
fn private_groups(problem: &Problem, system: &System) -> Vec<PrivateGroup> {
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
    // Every unknown a row or column couples to, from the structural entries.
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); size];
    for &(row, col, _, _) in &system.entries {
        if row != col {
            neighbours[row].push(col);
            neighbours[col].push(row);
        }
    }
    let mut groups = Vec::new();
    let mut member = vec![false; size];
    for device in &problem.dense_devices {
        let mut terms: Vec<usize> = device.terms.iter().filter_map(|t| solved(*t)).collect();
        terms.sort_unstable();
        terms.dedup();
        for &index in &terms {
            member[index] = true;
        }
        let private: Vec<usize> = terms
            .iter()
            .copied()
            .filter(|&i| owners[i] == 1 && neighbours[i].iter().all(|&j| member[j]))
            .collect();
        for &index in &terms {
            member[index] = false;
        }
        if private.is_empty() {
            continue;
        }
        let ports = terms
            .iter()
            .copied()
            .filter(|i| !private.contains(i))
            .collect();
        groups.push(PrivateGroup { private, ports });
    }
    groups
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
            entries: Vec::new(),
            private_groups: Vec::new(),
            template: OnceLock::new(),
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
        system.refresh_entries();
        system.private_groups = private_groups(self, &system);
        Some(system)
    }

    pub fn try_assemble(&self) -> Result<System, CoreError> {
        self.assemble().ok_or(CoreError::InvalidTopology {
            analysis: "LTI MNA problem",
        })
    }
}

impl System {
    /// Re-derive the structural entries from the dense matrices and drop the
    /// solve templates built from the old ones.
    fn refresh_entries(&mut self) {
        let size = self.size;
        self.entries.clear();
        for row in 0..size {
            let base = row * size;
            for col in 0..size {
                let (g, c) = (self.conductance[base + col], self.capacitance[base + col]);
                if g != 0.0 || c != 0.0 {
                    self.entries.push((row, col, g, c));
                }
            }
        }
        self.template = OnceLock::new();
    }

    /// This system with a grounded capacitance added at each unknown
    /// (`extra[i]` farads on unknown `i`): what a parasitic what-if solves.
    /// A capacitor to ground touches only its own diagonal, so the
    /// device-private groups are unchanged.
    pub fn with_grounded_capacitance(&self, extra: &[f64]) -> Option<System> {
        if extra.len() != self.size || extra.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut system = self.clone();
        for (index, value) in extra.iter().enumerate() {
            system.capacitance[index * self.size + index] += value;
        }
        system.refresh_entries();
        Some(system)
    }

    /// Whether frequency solves go through the sparse factorisation.
    pub fn is_sparse(&self) -> bool {
        self.size >= SPARSE_THRESHOLD
    }

    /// Unknowns the factorisation works on: all of them when sparse, the
    /// ones left after condensing device internals when dense.
    fn solve_size(&self) -> usize {
        if self.is_sparse() {
            return self.size;
        }
        let private: usize = self.private_groups.iter().map(|g| g.private.len()).sum();
        self.size - private
    }

    /// The system every frequency starts from: storage picked by size, the
    /// pattern declared (so a sparse system is ordered once, here), and the
    /// device-private groups set for the dense condensation.
    fn template(&self) -> &LinearSystem<Complex> {
        self.template.get_or_init(|| {
            let mut system = LinearSystem::new_auto(self.size);
            let pattern: Vec<(usize, usize)> = self
                .entries
                .iter()
                .map(|&(row, col, _, _)| (row, col))
                .collect();
            system.declare_pattern(&pattern);
            system.set_private_groups(self.private_groups.clone());
            system
        })
    }

    /// Solve `(G + jωC) x = rhs`, or with `transpose` the adjoint system
    /// `(G + jωC)^T x = rhs`, in `work` -- a copy of [`System::template`]
    /// that a sweep reuses across its frequencies. Sparse for a large
    /// system, dense with the device internals condensed out for a small
    /// one; the adjoint is solved from the same matrix's factors. `rhs`
    /// yields the right-hand side per unknown.
    fn solve_at(
        &self,
        work: &mut LinearSystem<Complex>,
        omega: f64,
        transpose: bool,
        rhs: impl Fn(usize) -> Complex,
    ) -> Option<Vec<Complex>> {
        work.clear();
        for &(row, col, g, c) in &self.entries {
            work.add_jacobian(row, col, Complex::new(g, omega * c));
        }
        // The system solves for `-residual`, the Newton convention.
        for (index, target) in work.residual.iter_mut().enumerate() {
            *target = -rhs(index);
        }
        let solve = |work: &mut LinearSystem<Complex>, tolerance: f64| {
            if transpose {
                work.solve_neg_rhs_transposed(tolerance)
            } else {
                work.solve_neg_rhs(tolerance)
            }
        };
        // Diagonal-preferring pivoting first; strict partial pivoting if a
        // sparse factorisation meets a zero pivot (a frequency where a
        // preferred diagonal cancels). The dense path always pivots strictly.
        let solved = solve(work, SPARSE_PIVOT_TOLERANCE) || (work.is_sparse() && solve(work, 1.0));
        solved.then(|| work.residual.clone())
    }

    fn solve_frequency(
        &self,
        work: &mut LinearSystem<Complex>,
        frequency: f64,
    ) -> Option<Vec<Complex>> {
        let omega = std::f64::consts::TAU * frequency;
        self.solve_at(work, omega, false, |index| {
            Complex::new(
                self.rhs_g[index],
                self.rhs_g_im[index] + omega * self.rhs_c[index],
            )
        })
    }

    pub fn solve_frequencies_serial(&self, frequencies: &[f64]) -> Option<Vec<Vec<Complex>>> {
        let mut work = self.template().clone();
        frequencies
            .iter()
            .map(|frequency| self.solve_frequency(&mut work, *frequency))
            .collect()
    }

    pub fn solve_frequencies_parallel(&self, frequencies: &[f64]) -> Option<Vec<Vec<Complex>>> {
        let template = self.template();
        frequencies
            .par_iter()
            .map_init(
                || template.clone(),
                |work, frequency| self.solve_frequency(work, *frequency),
            )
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

    fn solve_transpose_frequency(
        &self,
        work: &mut LinearSystem<Complex>,
        frequency: f64,
        sense: &[f64],
    ) -> Option<Vec<Complex>> {
        let omega = std::f64::consts::TAU * frequency;
        self.solve_at(work, omega, true, |index| Complex::new(sense[index], 0.0))
    }

    pub fn solve_transpose_serial(
        &self,
        frequencies: &[f64],
        sense: &[f64],
    ) -> Option<Vec<Vec<Complex>>> {
        if sense.len() != self.size {
            return None;
        }
        let mut work = self.template().clone();
        frequencies
            .iter()
            .map(|frequency| self.solve_transpose_frequency(&mut work, *frequency, sense))
            .collect()
    }

    pub fn solve_transpose_parallel(
        &self,
        frequencies: &[f64],
        sense: &[f64],
    ) -> Option<Vec<Vec<Complex>>> {
        if sense.len() != self.size {
            return None;
        }
        let template = self.template();
        frequencies
            .par_iter()
            .map_init(
                || template.clone(),
                |work, frequency| self.solve_transpose_frequency(work, *frequency, sense),
            )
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
        // Node 2 is only the device and a grounded cap (diagonal): private too.
        let mut private: Vec<usize> = system
            .private_groups
            .iter()
            .flat_map(|group| group.private.iter().copied())
            .collect();
        private.sort_unstable();
        assert_eq!(private, vec![2, 4, 5, 6]);
        assert_eq!(system.solve_size(), 3);
        let frequencies = [0.1, 10.0, 1e3, 1e5];
        let sense = [1.0, -0.5, 0.0, 0.25, 0.0, 0.0, 0.0];
        let pairs = [
            (
                system.solve_frequencies_serial(&frequencies).unwrap(),
                full_dense_solves(&system, &frequencies, None),
            ),
            (
                system.solve_transpose_serial(&frequencies, &sense).unwrap(),
                full_dense_solves(&system, &frequencies, Some(&sense)),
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

    /// An RC grid of `side x side` nodes with the things that make an MNA
    /// matrix unsymmetric and indefinite: VCCS couplings, a voltage-source
    /// branch row, and dense devices carrying two internal unknowns each.
    fn grid_problem(side: usize) -> Problem {
        let nodes = side * side;
        let at = |row: usize, col: usize| node(row * side + col);
        let mut resistors = Vec::new();
        let mut capacitors = Vec::new();
        let mut vccs = Vec::new();
        for row in 0..side {
            for col in 0..side {
                let k = (row * side + col) as f64;
                if col + 1 < side {
                    resistors.push(Branch {
                        a: at(row, col),
                        b: at(row, col + 1),
                        value: 1e-3 * (1.0 + 0.3 * (k * 0.7).sin()),
                    });
                }
                if row + 1 < side {
                    resistors.push(Branch {
                        a: at(row, col),
                        b: at(row + 1, col),
                        value: 2e-3 * (1.0 + 0.3 * (k * 1.3).cos()),
                    });
                }
                capacitors.push(Branch {
                    a: at(row, col),
                    b: known(0.0),
                    value: 1e-9 * (1.0 + 0.5 * (k * 0.4).sin()),
                });
                if (row * side + col) % 5 == 2 && col + 2 < side {
                    vccs.push(Vccs {
                        p: at(row, col + 2),
                        q: known(0.0),
                        cp: at(row, col),
                        cn: at(row, col + 1),
                        gm: 4e-3,
                    });
                }
            }
        }
        // Dense devices: two grid nodes plus two internal unknowns of their own.
        let mut dense_devices = Vec::new();
        let mut next = nodes;
        for index in (0..nodes.saturating_sub(side)).step_by(7) {
            let width = 4;
            let mut g = vec![0.0; width * width];
            let mut c = vec![0.0; width * width];
            for r in 0..width {
                for k in 0..width {
                    let x = (index + r * 5 + k * 3) as f64;
                    g[r * width + k] = 1e-4 * ((x * 0.37).sin() + if r == k { 3.0 } else { 0.0 });
                    c[r * width + k] = 1e-10 * ((x * 0.11).cos() + if r == k { 2.0 } else { 0.0 });
                }
            }
            dense_devices.push(DenseDevice {
                terms: vec![node(index), node(index + side), node(next), node(next + 1)],
                conductance: g,
                capacitance: c,
            });
            next += 2;
        }
        let branch = next;
        Problem {
            size: branch + 1,
            dense_devices,
            mos_devices: Vec::new(),
            capacitors,
            resistors,
            vccs,
            voltage_sources: vec![VoltageSource {
                p: node(0),
                q: known(0.0),
                branch,
                emf_re: 1.0,
                emf_im: 0.0,
            }],
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        }
    }

    fn worst_relative_gap(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> f64 {
        let mut worst = 0.0f64;
        for (a_row, b_row) in a.iter().zip(b) {
            let scale = b_row
                .iter()
                .map(|value| value.norm_sqr().sqrt())
                .fold(0.0f64, f64::max)
                .max(1e-300);
            for (x, y) in a_row.iter().zip(b_row) {
                worst = worst.max((*x - *y).norm_sqr().sqrt() / scale);
            }
        }
        worst
    }

    /// The same systems by a plain full dense LU -- no condensation, no
    /// sparse storage: the forward solves, or with `sense` the transposed
    /// ones.
    fn full_dense_solves(
        system: &System,
        frequencies: &[f64],
        sense: Option<&[f64]>,
    ) -> Vec<Vec<Complex>> {
        frequencies
            .iter()
            .map(|frequency| {
                let omega = std::f64::consts::TAU * frequency;
                let mut full = LinearSystem::<Complex>::new_dense(system.size);
                for &(row, col, g, c) in &system.entries {
                    let value = Complex::new(g, omega * c);
                    if sense.is_some() {
                        full.add_jacobian(col, row, value);
                    } else {
                        full.add_jacobian(row, col, value);
                    }
                }
                for index in 0..system.size {
                    full.residual[index] = -match sense {
                        Some(sense) => Complex::new(sense[index], 0.0),
                        None => Complex::new(
                            system.rhs_g[index],
                            system.rhs_g_im[index] + omega * system.rhs_c[index],
                        ),
                    };
                }
                assert!(full.solve_neg_rhs(1.0));
                full.residual
            })
            .collect()
    }

    #[test]
    fn small_systems_stay_dense() {
        let system = grid_problem(6).assemble().unwrap();
        assert!(system.size < SPARSE_THRESHOLD);
        assert!(!system.is_sparse());
        assert!(!system.template().is_sparse());
        assert!(!system.private_groups.is_empty());
        assert!(system.solve_size() < system.size);
    }

    #[test]
    fn sparse_frequency_solve_matches_the_dense_solve() {
        let system = grid_problem(20).assemble().unwrap();
        assert!(system.size >= SPARSE_THRESHOLD);
        assert!(system.is_sparse());
        assert!(system.template().is_sparse());
        let density = system.entries.len() as f64 / (system.size * system.size) as f64;
        assert!(
            density < 0.02,
            "grid matrix should be sparse, got {density}"
        );

        let frequencies = [1e-2, 1.0, 1e3, 1e6, 1e9];
        let sense: Vec<f64> = (0..system.size)
            .map(|index| ((index as f64) * 0.61).sin())
            .collect();

        let forward = worst_relative_gap(
            &system.solve_frequencies_serial(&frequencies).unwrap(),
            &full_dense_solves(&system, &frequencies, None),
        );
        assert!(forward < 1e-9, "forward solve differs by {forward}");
        // The adjoint (noise) solve uses the same factors, transposed.
        let adjoint = worst_relative_gap(
            &system.solve_transpose_serial(&frequencies, &sense).unwrap(),
            &full_dense_solves(&system, &frequencies, Some(&sense)),
        );
        assert!(adjoint < 1e-9, "transposed solve differs by {adjoint}");
        // Parallel and serial sweeps are the same arithmetic per frequency.
        let serial = system.solve_frequencies_serial(&frequencies).unwrap();
        let parallel = system.solve_frequencies_parallel(&frequencies).unwrap();
        assert_eq!(worst_relative_gap(&serial, &parallel), 0.0);
    }

    #[test]
    fn sparse_solve_reports_a_singular_system() {
        // A grid node left floating at DC: no resistor, only its capacitor.
        let mut problem = grid_problem(20);
        let floating = problem.size;
        problem.size += 1;
        problem.capacitors.push(Branch {
            a: node(floating),
            b: known(0.0),
            value: 1e-9,
        });
        let system = problem.assemble().unwrap();
        assert!(system.is_sparse());
        assert!(system.solve_frequencies_serial(&[0.0]).is_none());
        assert!(system.solve_frequencies_serial(&[1.0]).is_some());
    }

    /// Timing, not a correctness test: `cargo test --release -- --ignored
    /// --nocapture sparse_frequency_solve_timing`.
    #[test]
    #[ignore]
    fn sparse_frequency_solve_timing() {
        for side in [16, 32, 48] {
            let problem = grid_problem(side);
            let t0 = std::time::Instant::now();
            let system = problem.assemble().unwrap();
            let assemble = t0.elapsed();
            let frequencies: Vec<f64> = (0..21).map(|i| 10f64.powf(i as f64 * 0.3)).collect();
            let t0 = std::time::Instant::now();
            let sparse = system.solve_frequencies_serial(&frequencies).unwrap();
            let sparse_time = t0.elapsed() / frequencies.len() as u32;
            let t0 = std::time::Instant::now();
            let reference = full_dense_solves(&system, &frequencies[..3], None);
            let dense_time = t0.elapsed() / 3;
            println!(
                "n={:5} nnz={:6} assemble={:?} sparse/freq={:?} dense/freq={:?} gap={:.1e}",
                system.size,
                system.entries.len(),
                assemble,
                sparse_time,
                dense_time,
                worst_relative_gap(&sparse[..3], &reference),
            );
        }
    }

    /// AFE-sized system: 10 circuit nodes, 10 devices of 3 terminals + 5
    /// internal unknowns each. Timing only.
    #[test]
    #[ignore]
    fn afe_sized_sweep_timing() {
        let outer = 10usize;
        let mut dense_devices = Vec::new();
        let mut next = outer;
        for d in 0..10usize {
            let width = 8;
            let mut g = vec![0.0; width * width];
            let mut c = vec![0.0; width * width];
            for r in 0..width {
                for k in 0..width {
                    let x = (d * 11 + r * 5 + k * 3) as f64;
                    g[r * width + k] = 1e-4 * ((x * 0.37).sin() + if r == k { 3.0 } else { 0.0 });
                    c[r * width + k] = 1e-10 * ((x * 0.11).cos() + if r == k { 2.0 } else { 0.0 });
                }
            }
            let mut terms = vec![
                node(d % outer),
                node((d + 1) % outer),
                node((d + 3) % outer),
            ];
            for i in 0..5 {
                terms.push(node(next + i));
            }
            next += 5;
            dense_devices.push(DenseDevice {
                terms,
                conductance: g,
                capacitance: c,
            });
        }
        let problem = Problem {
            size: next,
            dense_devices,
            mos_devices: Vec::new(),
            capacitors: (0..outer)
                .map(|i| Branch {
                    a: node(i),
                    b: known(0.0),
                    value: 1e-9,
                })
                .collect(),
            resistors: (0..outer)
                .map(|i| Branch {
                    a: node(i),
                    b: known(0.5),
                    value: 1e-3,
                })
                .collect(),
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        };
        let system = problem.assemble().unwrap();
        let frequencies: Vec<f64> = (0..121).map(|i| 10f64.powf(i as f64 / 20.0)).collect();
        let sense: Vec<f64> = (0..system.size)
            .map(|i| if i == 3 { 1.0 } else { 0.0 })
            .collect();
        let mut best = (f64::MAX, f64::MAX);
        let iterations = std::env::var("TIMING_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200);
        for _ in 0..iterations {
            let t = std::time::Instant::now();
            let a = system.solve_frequencies_serial(&frequencies).unwrap();
            let fwd = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let b = system.solve_transpose_serial(&frequencies, &sense).unwrap();
            let adj = t.elapsed().as_secs_f64();
            std::hint::black_box((a, b));
            best = (best.0.min(fwd), best.1.min(adj));
        }
        println!(
            "TIMING n={} forward121={:.1}us adjoint121={:.1}us",
            system.size,
            best.0 * 1e6,
            best.1 * 1e6
        );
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
