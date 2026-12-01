//! AFE OTFT campaign evaluator (rewrite step R5-C).
//!
//! Composes the Verilog-A OTFT (`otft_va`), the shared engine's DC solve
//! (`transient_engine::solve_dc`, internal nodes included), and the complex `lti`
//! MNA into a single per-candidate device-build -> DC -> AC -> noise pipeline,
//! driven by the device-agnostic [`crate::campaign`] engine. Every metric
//! mirrors the Python scalar path (`ac_solver.ac_solve` /
//! `noise_solver.noise_analysis` / `corners.metrics`), which solves the same
//! equations through the same engine, so a shared DC operating point yields
//! the same AC/noise metrics.
//!
//! Only the AFE topology is required here (no external C dependency), which
//! makes it the reference vertical for parity. Silicon PDK families plug the
//! same engine in from `co-py` where the BSIM4 host is available.

use crate::campaign::{
    CandidateEvaluator, CandidateOutcome, band_rms, bw_from_gain, unity_gain_freq,
};
use crate::transient_engine::{
    DcOptions, Device, Homotopy, SettleOptions, settle_internal_unknowns, solve_dc_homotopy,
};
use crate::{lti, mna, otft, otft_va, transient};

/// AT4000TG fixed model constants (the `PMOS_TFT` construction defaults). Only
/// geometry, `nf`, and the corner/mismatch shifts vary per candidate.
#[derive(Clone, Copy, Debug)]
pub struct OtftConstants {
    pub vt: f64,
    pub ci: f64,
    pub roff: f64,
    pub reg: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
    pub c4: f64,
    pub kv: f64,
    pub kh: f64,
    pub temperature: f64,
}

impl Default for OtftConstants {
    fn default() -> Self {
        // Mirrors `PMOS_TFT.__init__` defaults.
        Self {
            vt: -3.03,
            ci: 2.4,
            roff: 1.0,
            reg: 1.0,
            c1: 37.5,
            c2: 50.0,
            c3: 35.0,
            c4: 35.0,
            kv: 1.0,
            kh: 1.0,
            temperature: 300.15,
        }
    }
}

/// A compiled DC/bias terminal token: `Solved(index)` reads a node voltage,
/// `Rail(value)` is a fixed literal, and `Candidate(index)` reads a candidate
/// bias slot. Mirrors `compiled_topology` TERM_SOLVED / TERM_RAIL / TERM_INPUT.
#[derive(Clone, Copy, Debug)]
pub enum BiasTerm {
    Solved(usize),
    Rail(f64),
    Candidate(usize),
}

/// Immutable per-device topology template (candidate-invariant).
#[derive(Clone, Debug)]
pub struct DeviceTemplate {
    // DC bias tokens (Vs, Vd, Vg) and the KCL rows this device stamps.
    pub dc_d: BiasTerm,
    pub dc_g: BiasTerm,
    pub dc_s: BiasTerm,
    pub di: Option<usize>,
    pub gi: Option<usize>,
    pub si: Option<usize>,
    // AC small-signal terminals (kind 0 node / kind 2 fixed).
    pub ac_d: mna::Term,
    pub ac_g: mna::Term,
    pub ac_s: mna::Term,
    // Noise injection node indices (drain, source) — derived from the AC terms.
    pub noise_d: Option<usize>,
    pub noise_s: Option<usize>,
}

/// Immutable campaign template: topology arrays + analysis plan. Built once from
/// `CompiledTopology(AFE_TOPO, bias)` on the Python side and shared read-only
/// across the whole batch.
#[derive(Clone, Debug)]
pub struct OtftTemplate {
    pub n_aug: usize,
    pub n_nodes: usize,
    pub consts: OtftConstants,
    pub bias_names: Vec<String>,
    pub bias_defaults: Vec<f64>,
    pub devices: Vec<DeviceTemplate>,
    /// AC load capacitors `(a_term, b_term, value)`.
    pub ac_caps: Vec<(mna::Term, mna::Term, f64)>,
    /// Output combination `(node_index, weight)` — e.g. VOP:+1, VON:-1.
    pub output_weights: Vec<(usize, f64)>,
    /// Transposed-noise sense vector (length `n_aug`).
    pub sense: Vec<f64>,
    pub vin_norm: f64,
    pub freqs: Vec<f64>,
    pub band_lo: f64,
    pub band_hi: f64,
    pub gmin: f64,
    /// DC convergence `[reltol, vabstol, iabstol]` (see `DcOptions`).
    pub dc_tolerances: [f64; 3],
    /// Cold-solve DC guess vectors (from `topo.dc_guess_vectors(bias)`).
    pub dc_guesses: Vec<Vec<f64>>,
    /// Output node pair for the latch metric `|V0 - V1|`, if two outputs.
    pub latch_nodes: Option<(usize, usize)>,
}

/// Per-device geometry + corner/mismatch shift for one candidate.
#[derive(Clone, Copy, Debug)]
pub struct DeviceGeom {
    pub w: f64,
    pub l: f64,
    pub nf: f64,
    pub pvt0: f64,
    pub mvt0: f64,
    pub pbeta0: f64,
    pub mbeta0: f64,
}

/// One candidate: per-device geometry, an optional DC seed, and whether to trust
/// that seed as the operating point directly (bit-exact AC/noise isolation) or
/// refine it with the Rust Newton (the production behaviour).
#[derive(Clone, Debug)]
pub struct OtftCandidate {
    pub devices: Vec<DeviceGeom>,
    pub bias: Vec<f64>,
    pub dc_guesses: Option<Vec<Vec<f64>>>,
    pub seed: Option<Vec<f64>>,
    pub trust_seed_as_op: bool,
}

/// The scalar metrics for one candidate — keys mirror `corners.metrics`.
#[derive(Clone, Debug)]
pub struct OtftMetrics {
    pub av_dc_db: f64,
    pub gain_peak_db: f64,
    pub bw_hz: f64,
    pub ugf_hz: f64,
    pub irn_uv: f64,
    pub orn_v: f64,
    pub latch_dv: f64,
    pub terminal_currents: Vec<[f64; 4]>,
    pub dc_op: Vec<f64>,
    pub dc_iterations: usize,
    pub dc_from_seed: bool,
}

/// A built device instance: the 16-scalar OTFT ABI plus the extra constants the
/// noise PSD needs.
#[derive(Clone, Copy, Debug)]
struct BuiltDevice {
    params: otft::Params,
    ci: f64,
    w_m: f64,
    l_m: f64,
    temperature: f64,
}

/// Order-preserving port of `PMOS_TFT._precompute_constants`: geometry + corner
/// shifts -> the 16-scalar `otft::Params` ABI (+ noise constants).
fn build_device(geom: &DeviceGeom, c: &OtftConstants) -> BuiltDevice {
    use std::f64::consts::PI;
    // Fixed physical constants (PMOS_TFT.__init__).
    let q: f64 = 1.6e-19;
    let kbe: f64 = 8.617343e-5;
    let e0: f64 = 8.85418781e-14;
    let ks: f64 = 3.0;
    let alfa: f64 = 4.5455e7;
    let ve: f64 = 3.6;
    let nt: f64 = 1.0000e21;
    let nss: f64 = 2.0006e11;
    let s0: f64 = 5.9658e6;
    let tt: f64 = 304.9889;
    let bc: f64 = 2.8;

    let (w, l, nf) = (geom.w, geom.l, geom.nf);
    let t = 295.0 - (c.temperature - 295.0) / 4.0;
    let w_m = w * 1e-6;
    let l_m = l * 1e-6;
    let two_over_pi = 2.0 / PI;
    let cpvt = 1.0 + geom.pvt0 + geom.mvt0 / (w * l * 1e-12).sqrt();
    let vfb = c.vt * (3.25 / c.ci) * cpvt;
    let beta0 = 1.0 + geom.mbeta0 + geom.pbeta0;
    let ceff = (c.ci / 3.25 * 5.000) * 1e-9;
    let ci_eff = c.ci / cpvt * 1e-9;
    let es = e0 * ks;
    let g0 = s0 * ((PI * (tt / t).powi(3) * nt) / (bc * (2.0 * alfa).powi(3))).powf(tt / t);
    let rleak = (2.0 * 1e12 / w) * l * c.roff;
    let inv_rleak = 1.0 / rleak;
    let term1 = es * g0 / ceff;
    let term2 = (kbe * t) * (t / (2.0 * tt - t));
    let term3 =
        ((ceff * ceff * (PI * t / tt).sin()) / (PI * nt * 2.0 * q * kbe * t * es)).powf(tt / t);
    let beta = beta0 * 0.8 * term1 * term2 * term3;
    let exponent = 2.0 * tt / t;
    let current_scale = (w / l) * beta;
    let vss = 2.0 * kbe * tt * (1.0 + q * nss / ceff) * 2.0 * tt / (2.0 * tt - t);
    let lambda = 1.0 / (l * ve * (c.ci / 3.25));
    let lc = 5.0;
    let k0 = 1.1e-8;
    let contact_scale = (w / lc) * k0;
    let fw = w / nf;
    let cl = 10.0;
    let osc_o1 = c.c2 - c.c3 + c.c4;
    // Python nests ceil(ceil(A)/2); reproduce exactly.
    let a_ox = ((cl + l) * nf + cl + 2.0 * osc_o1 + c.kv * c.c2) / c.c1;
    let edge_ox = 2.0 * c.c3 + 2.0 * c.c1 * (a_ox.ceil() / 2.0).ceil();
    let a_oy = (fw + 2.0 * osc_o1 + (c.kh - 1.0) * c.c2) / c.c1;
    let edge_oy = 2.0 * c.c3 + 2.0 * c.c1 * (a_oy.ceil() / 2.0).ceil();
    let aosc = edge_ox * edge_oy;
    let cap_cgs1 = ((nf / 2.0).floor() + 1.0) * (fw + 210.0) * cl * ci_eff;
    let cap_cgd1 = (nf / 2.0).ceil() * (fw + 210.0) * cl * ci_eff;
    let cap_wl_ci = w * l * ci_eff;
    let cap_half_wl_ci = 0.5 * w * l * ci_eff;
    let cap_cgs3_base = 0.5 * aosc * ci_eff - 1.43 * cap_wl_ci;
    let cap_cgd3_base = 0.5 * aosc * ci_eff - 0.33 * cap_wl_ci;
    let k1 = match c.reg as i64 {
        1 => 1.0,
        2 => 0.0,
        3 => 0.1,
        4 => 0.001,
        _ => 0.0,
    };
    let r_cap2 = 1e12 * cpvt;
    let gate_leak_g = 1.0 / r_cap2;

    let params = otft::Params {
        vfb,
        vss,
        lc,
        lambda,
        contact_scale,
        exponent,
        current_scale,
        inv_rleak,
        two_over_pi,
        cap_cgs1,
        cap_cgd1,
        cap_half_wl_ci,
        cap_cgs3_base,
        cap_cgd3_base,
        k1,
        gate_leak_g,
    };
    BuiltDevice {
        params,
        ci: ci_eff,
        w_m,
        l_m,
        temperature: c.temperature,
    }
}

/// Unknowns each Verilog-A OTFT adds after the circuit's nodes.
const INTERNAL: usize = otft_va::NODES - 3;

fn node(reference: usize) -> mna::Term {
    mna::Term {
        kind: 0,
        reference,
        value: 0.0,
    }
}

impl BiasTerm {
    /// The engine term: a solved node, a fixed rail, or the candidate's bias
    /// slot read as an input.
    fn engine_term(self) -> mna::Term {
        match self {
            BiasTerm::Solved(index) => node(index),
            BiasTerm::Rail(value) => mna::Term {
                kind: 2,
                reference: 0,
                value,
            },
            BiasTerm::Candidate(index) => mna::Term {
                kind: 1,
                reference: index,
                value: 0.0,
            },
        }
    }
}

impl OtftTemplate {
    /// The candidate-invariant engine problem: the circuit with every OTFT's
    /// internal unknowns inserted after its nodes, and the devices over them.
    fn engine_layout(&self) -> (transient::Problem, Vec<Device<{ otft_va::NODES }>>) {
        let outer = transient::Problem {
            node_count: self.n_nodes,
            size: self.n_aug,
            resistors: Vec::new(),
            capacitors: Vec::new(),
            current_sources: Vec::new(),
            dynamic_current_sources: Vec::new(),
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
            lte_excluded: Vec::new(),
        };
        let circuit = outer.with_internal_unknowns(INTERNAL * self.devices.len());
        let devices = self
            .devices
            .iter()
            .enumerate()
            .map(|(k, dev)| {
                let base = self.n_nodes + INTERNAL * k;
                let mut terms = [node(0); otft_va::NODES];
                let mut rows = [None; otft_va::NODES];
                terms[otft_va::D] = dev.dc_d.engine_term();
                terms[otft_va::G] = dev.dc_g.engine_term();
                terms[otft_va::S] = dev.dc_s.engine_term();
                rows[otft_va::D] = dev.di;
                rows[otft_va::G] = dev.gi;
                rows[otft_va::S] = dev.si;
                for slot in 3..otft_va::NODES {
                    terms[slot] = node(base + slot - 3);
                    rows[slot] = Some(base + slot - 3);
                }
                Device {
                    terms,
                    rows,
                    evaluator_index: k,
                }
            })
            .collect();
        (circuit, devices)
    }
}

/// The AFE OTFT batch evaluator: the shared engine's DC solve on the
/// Verilog-A device, then its small-signal blocks in the LTI system — the same
/// equations `ac_solve` / `noise_analysis` solve for this circuit.
pub struct OtftEvaluator<'a> {
    pub template: &'a OtftTemplate,
    pub candidates: &'a [OtftCandidate],
    /// When false, the noise (transpose) stage is skipped and `irn_uv` is NaN —
    /// the AC-only prefilter path.
    pub compute_noise: bool,
}

impl<'a> OtftEvaluator<'a> {
    /// A circuit-sized state from the circuit's own unknowns: internal nodes
    /// seeded from their terminals, then settled at DC with the terminals held.
    fn expand(
        &self,
        devices: &[Device<{ otft_va::NODES }>],
        evaluator: &mut otft_va::OtftEvaluator<'_>,
        outer: &[f64],
        bias: &[f64],
    ) -> Vec<f64> {
        let t = self.template;
        let extra = INTERNAL * devices.len();
        let mut state = Vec::with_capacity(t.n_aug + extra);
        state.extend_from_slice(&outer[..t.n_nodes]);
        state.resize(t.n_nodes + extra, 0.0);
        state.extend_from_slice(&outer[t.n_nodes..]);
        for device in devices {
            for (internal, terminal) in [
                (otft_va::D1, otft_va::D),
                (otft_va::S1, otft_va::S),
                (otft_va::G1, otft_va::G),
            ] {
                if let (Some(row), Some(value)) = (
                    device.rows[internal],
                    device.terms[terminal].resolve(&state, bias),
                ) {
                    state[row] = value;
                }
            }
        }
        let mut settled = state.clone();
        if settle_internal_unknowns(
            devices,
            evaluator,
            &mut settled,
            bias,
            t.n_nodes..t.n_nodes + extra,
            SettleOptions {
                gmin: t.gmin,
                ..SettleOptions::default()
            },
        ) {
            settled
        } else {
            state
        }
    }

    /// DC operating point (the full engine state) for one candidate.
    fn solve_dc(
        &self,
        cand: &OtftCandidate,
        circuit: &transient::Problem,
        devices: &[Device<{ otft_va::NODES }>],
        evaluator: &mut otft_va::OtftEvaluator<'_>,
    ) -> Result<(Vec<f64>, usize, bool), String> {
        let t = self.template;
        if let Some(seed) = &cand.seed
            && seed.len() != t.n_aug
        {
            return Err(format!("seed length {} != n_aug {}", seed.len(), t.n_aug));
        }
        if let (true, Some(seed)) = (cand.trust_seed_as_op, &cand.seed) {
            return Ok((self.expand(devices, evaluator, seed, &cand.bias), 0, true));
        }
        let rail_span = cand
            .bias
            .iter()
            .fold(1.0f64, |acc, value| acc.max(value.abs()));
        let [reltol, vabstol, iabstol] = t.dc_tolerances;
        let options = DcOptions {
            max_iterations: 200,
            reltol,
            vabstol,
            iabstol,
            step_limit: (rail_span / 4.0).max(0.25),
            gmin: t.gmin,
        };
        let default_guesses = cand.dc_guesses.as_ref().unwrap_or(&t.dc_guesses);
        let starts: Vec<Vec<f64>> = cand
            .seed
            .iter()
            .chain(default_guesses.iter())
            .map(|guess| self.expand(devices, evaluator, guess, &cand.bias))
            .collect();
        let homotopy = Homotopy {
            gmin_stepping: true,
            source_stepping: true,
        };
        match solve_dc_homotopy(
            circuit, devices, evaluator, &starts, &cand.bias, options, homotopy,
        ) {
            Some(found) => {
                let from_seed = found.start == Some(0) && cand.seed.is_some();
                Ok((found.result.state, found.result.iterations, from_seed))
            }
            None => Err("DC did not converge from any guess".to_string()),
        }
    }
}

impl CandidateEvaluator for OtftEvaluator<'_> {
    type Output = OtftMetrics;

    fn evaluate(&self, index: usize, inner_parallel: bool) -> CandidateOutcome<OtftMetrics> {
        let t = self.template;
        let cand = self
            .candidates
            .get(index)
            .ok_or_else(|| format!("candidate index {index} out of range"))?;
        if cand.devices.len() != t.devices.len() {
            return Err(format!(
                "candidate {index} has {} devices, template has {}",
                cand.devices.len(),
                t.devices.len()
            ));
        }
        if cand.bias.len() != t.bias_defaults.len()
            || cand.bias.iter().any(|value| !value.is_finite())
        {
            return Err(format!(
                "candidate {index} has invalid bias vector length {} (expected {})",
                cand.bias.len(),
                t.bias_defaults.len()
            ));
        }
        if cand.dc_guesses.as_ref().is_some_and(|guesses| {
            guesses
                .iter()
                .any(|guess| guess.len() != t.n_aug || guess.iter().any(|value| !value.is_finite()))
        }) {
            return Err(format!(
                "candidate {index} has an invalid DC guess; expected finite vectors of length {}",
                t.n_aug
            ));
        }
        // 1. Build device instances (geometry + corner/mismatch -> ABI params).
        let built: Vec<BuiltDevice> = cand
            .devices
            .iter()
            .map(|g| build_device(g, &t.consts))
            .collect();
        let params: Vec<otft::Params> = built.iter().map(|bd| bd.params).collect();
        let mut evaluator = otft_va::OtftEvaluator {
            params: &params,
            noise: &[],
        };
        let (circuit, devices) = t.engine_layout();

        // 2. DC operating point on the Verilog-A device (internal nodes solved
        // by the circuit Newton).
        let (state, dc_iterations, dc_from_seed) =
            self.solve_dc(cand, &circuit, &devices, &mut evaluator)?;
        let extra = INTERNAL * devices.len();
        let mut dc_op = Vec::with_capacity(t.n_aug);
        dc_op.extend_from_slice(&state[..t.n_nodes]);
        dc_op.extend_from_slice(&state[t.n_nodes + extra..]);

        // 3. Every device evaluated once at the operating point: its dense
        // small-signal block over its terminals and internal unknowns (which
        // follow the circuit's own in the LTI system).
        let size = t.n_aug + extra;
        let mut dense = Vec::with_capacity(devices.len());
        let mut device_values = Vec::with_capacity(devices.len());
        let mut terminal_currents = Vec::with_capacity(devices.len());
        for (k, (dev, device)) in t.devices.iter().zip(&devices).enumerate() {
            let mut values = [0.0; otft_va::NODES];
            for (slot, term) in device.terms.iter().enumerate() {
                values[slot] = term
                    .resolve(&state, &cand.bias)
                    .ok_or_else(|| format!("candidate {index}: device bias is missing"))?;
            }
            let evaluation = otft_va::evaluate(&params[k], values)
                .ok_or_else(|| format!("candidate {index}: small-signal evaluation failed"))?;
            let mut terms = vec![dev.ac_d, dev.ac_g, dev.ac_s];
            terms.extend((0..INTERNAL).map(|j| node(t.n_aug + INTERNAL * k + j)));
            dense.push(lti::DenseDevice {
                terms,
                conductance: evaluation.conductance.iter().flatten().copied().collect(),
                capacitance: evaluation.capacitance.iter().flatten().copied().collect(),
            });
            terminal_currents.push([
                evaluation.currents[otft_va::D],
                evaluation.currents[otft_va::G],
                evaluation.currents[otft_va::S],
                0.0,
            ]);
            device_values.push(values);
        }

        // 4. Assemble and solve the small-signal MNA (AC).
        let problem = lti::Problem {
            size,
            dense_devices: dense,
            mos_devices: Vec::new(),
            capacitors: t
                .ac_caps
                .iter()
                .map(|(a, b, v)| lti::Branch {
                    a: *a,
                    b: *b,
                    value: *v,
                })
                .collect(),
            resistors: Vec::new(),
            vccs: Vec::new(),
            voltage_sources: Vec::new(),
            vcvs: Vec::new(),
            cccs: Vec::new(),
            ccvs: Vec::new(),
        };
        let system = problem
            .try_assemble()
            .map_err(|e| format!("candidate {index}: AC assembly failed: {e}"))?;

        let v = if inner_parallel {
            system.solve_frequencies_parallel(&t.freqs)
        } else {
            system.solve_frequencies_serial(&t.freqs)
        }
        .ok_or_else(|| format!("candidate {index}: AC solve singular"))?;

        // Response -> gains.
        let mut gains = Vec::with_capacity(t.freqs.len());
        for row in &v {
            let mut re = 0.0;
            let mut im = 0.0;
            for &(idx, w) in &t.output_weights {
                re += w * row[idx].re;
                im += w * row[idx].im;
            }
            let (re, im) = (re / t.vin_norm, im / t.vin_norm);
            gains.push(re.hypot(im));
        }
        let peak = gains.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let gain_peak_db = 20.0 * peak.max(1e-9).log10();
        let av_dc_db = 20.0 * gains.first().copied().unwrap_or(0.0).max(1e-9).log10();
        let bw_hz = bw_from_gain(&t.freqs, &gains);
        let ugf_hz = unity_gain_freq(&t.freqs, &gains);

        // 5. Noise: transposed LTI solve reused from the same system, with the
        // device's own `I(s,d)` noise statements at its operating point.
        // Skipped on the AC-only prefilter path (irn_uV = NaN).
        let (irn_uv, orn_v) = if self.compute_noise {
            let mut sense = t.sense.clone();
            sense.resize(size, 0.0);
            let tvec = if inner_parallel {
                system.solve_transpose_parallel(&t.freqs, &sense)
            } else {
                system.solve_transpose_serial(&t.freqs, &sense)
            }
            .ok_or_else(|| format!("candidate {index}: noise transpose solve singular"))?;

            let nfreq = t.freqs.len();
            let mut out_psd = vec![0.0; nfreq];
            for ((dev, bd), values) in t.devices.iter().zip(&built).zip(&device_values) {
                // Drain-current noise PSD split at 1 Hz, then 1/f scaled.
                let (s_th, s_fl1) = otft::noise_psd(
                    &bd.params,
                    values[otft_va::S],
                    values[otft_va::D],
                    values[otft_va::G],
                    values[otft_va::S1],
                    values[otft_va::D1],
                    bd.temperature,
                    bd.ci,
                    bd.w_m,
                    bd.l_m,
                    1.0,
                );
                for (fi, &f) in t.freqs.iter().enumerate() {
                    let s = s_th + s_fl1 / f;
                    // Transimpedance Z = tvec[:,d] - tvec[:,s] (node terminals only).
                    let mut zre = 0.0;
                    let mut zim = 0.0;
                    if let Some(di) = dev.noise_d {
                        zre += tvec[fi][di].re;
                        zim += tvec[fi][di].im;
                    }
                    if let Some(si) = dev.noise_s {
                        zre -= tvec[fi][si].re;
                        zim -= tvec[fi][si].im;
                    }
                    let zabs = zre.hypot(zim);
                    out_psd[fi] += zabs * zabs * s;
                }
            }
            let mut irn_psd = vec![0.0; nfreq];
            for fi in 0..nfreq {
                let h2 = (gains[fi] * gains[fi]).max(1e-300);
                irn_psd[fi] = out_psd[fi] / h2;
            }
            (
                band_rms(&t.freqs, &irn_psd, t.band_lo, t.band_hi) * 1e6,
                band_rms(&t.freqs, &out_psd, t.band_lo, t.band_hi),
            )
        } else {
            (f64::NAN, f64::NAN)
        };

        // 6. Latch metric.
        let latch_dv = match t.latch_nodes {
            Some((a, b)) => (dc_op[a] - dc_op[b]).abs(),
            None => 0.0,
        };

        Ok(OtftMetrics {
            av_dc_db,
            gain_peak_db,
            bw_hz,
            ugf_hz,
            irn_uv,
            orn_v,
            latch_dv,
            terminal_currents,
            dc_op,
            dc_iterations,
            dc_from_seed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::{BatchConfig, BatchProgress, ParallelAxis, evaluate_batch};

    // A minimal single-node OTFT-ish template is not physically meaningful, so
    // these tests exercise device-build determinism and the batch plumbing on a
    // trivially-constructed template rather than full AFE numerics (which are
    // covered bit-for-bit by the Python parity tests).

    fn tiny_template() -> OtftTemplate {
        // One device between node 0 (drain) and rail, gate rail, source rail.
        OtftTemplate {
            n_aug: 1,
            n_nodes: 1,
            consts: OtftConstants::default(),
            bias_names: vec!["VG".to_string(), "VS".to_string()],
            bias_defaults: vec![20.0, 40.0],
            devices: vec![DeviceTemplate {
                dc_d: BiasTerm::Solved(0),
                dc_g: BiasTerm::Candidate(0),
                dc_s: BiasTerm::Candidate(1),
                di: Some(0),
                gi: None,
                si: None,
                ac_d: mna::Term {
                    kind: 0,
                    reference: 0,
                    value: 0.0,
                },
                ac_g: mna::Term {
                    kind: 2,
                    reference: 0,
                    value: 0.0,
                },
                ac_s: mna::Term {
                    kind: 2,
                    reference: 0,
                    value: 40.0,
                },
                noise_d: Some(0),
                noise_s: None,
            }],
            ac_caps: vec![(
                mna::Term {
                    kind: 0,
                    reference: 0,
                    value: 0.0,
                },
                mna::Term {
                    kind: 2,
                    reference: 0,
                    value: 0.0,
                },
                1e-12,
            )],
            output_weights: vec![(0, 1.0)],
            sense: vec![1.0],
            vin_norm: 1.0,
            freqs: vec![1.0, 10.0, 100.0, 1000.0],
            band_lo: 1.0,
            band_hi: 1000.0,
            gmin: 1e-12,
            dc_tolerances: [
                DcOptions::SPECTRE_RELTOL,
                DcOptions::SPECTRE_VABSTOL,
                DcOptions::SPECTRE_IABSTOL,
            ],
            dc_guesses: vec![vec![20.0], vec![30.0]],
            latch_nodes: None,
        }
    }

    fn geom() -> DeviceGeom {
        DeviceGeom {
            w: 1000.0,
            l: 20.0,
            nf: 1.0,
            pvt0: 0.0,
            mvt0: 0.0,
            pbeta0: 0.0,
            mbeta0: 0.0,
        }
    }

    #[test]
    fn device_build_is_finite_and_deterministic() {
        let c = OtftConstants::default();
        let a = build_device(&geom(), &c);
        let b = build_device(&geom(), &c);
        assert_eq!(a.params.vfb, b.params.vfb);
        assert_eq!(a.params.vss, b.params.vss);
        assert!(a.params.vfb.is_finite() && a.params.current_scale.is_finite());
        assert!(a.ci > 0.0 && a.w_m > 0.0 && a.l_m > 0.0);
    }

    #[test]
    fn trusted_seed_makes_batch_worker_invariant() {
        let template = tiny_template();
        // Trust-as-op with a fixed seed removes any DC solver dependence, so the
        // whole pipeline is a pure function of the candidate -> byte identical
        // across worker counts and axes.
        let candidates: Vec<OtftCandidate> = (0..12)
            .map(|k| OtftCandidate {
                devices: vec![DeviceGeom {
                    w: 1000.0 + k as f64,
                    ..geom()
                }],
                bias: vec![20.0, 40.0],
                dc_guesses: None,
                seed: Some(vec![30.0]),
                trust_seed_as_op: true,
            })
            .collect();
        let evaluator = OtftEvaluator {
            template: &template,
            candidates: &candidates,
            compute_noise: true,
        };
        let baseline = evaluate_batch(
            &evaluator,
            candidates.len(),
            BatchConfig {
                workers: 1,
                axis: ParallelAxis::Frequency,
            },
            &BatchProgress::new(),
        );
        let base_vals: Vec<(f64, f64, f64)> = baseline
            .iter()
            .map(|o| {
                let m = o.as_ref().unwrap().as_ref().unwrap();
                (m.gain_peak_db, m.bw_hz, m.irn_uv)
            })
            .collect();
        for workers in [1usize, 2, 8] {
            for axis in [
                ParallelAxis::Candidate,
                ParallelAxis::Frequency,
                ParallelAxis::Auto,
            ] {
                let got = evaluate_batch(
                    &evaluator,
                    candidates.len(),
                    BatchConfig { workers, axis },
                    &BatchProgress::new(),
                );
                let vals: Vec<(f64, f64, f64)> = got
                    .iter()
                    .map(|o| {
                        let m = o.as_ref().unwrap().as_ref().unwrap();
                        (m.gain_peak_db, m.bw_hz, m.irn_uv)
                    })
                    .collect();
                assert_eq!(vals, base_vals, "workers={workers} axis={axis:?}");
            }
        }
    }
}
