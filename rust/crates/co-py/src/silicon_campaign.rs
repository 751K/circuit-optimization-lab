//! Generic-topology silicon (BSIM4) campaign evaluator — rewrite step R5-C.
//!
//! Composes `co_pdk::CompiledPdk` numeric cards, `co_bsim4` device handles,
//! `co_core::transient_engine::solve_dc`, and the complex `lti` MNA into the
//! per-candidate device-build -> DC -> AC -> noise pipeline for the
//! freepdk45 / sky130 / tsmc28 families, driven by `co_core::campaign`.
//! `SiliconPrepared` splits that pipeline after forward AC so survivor-only
//! noise can reuse the DC operating point, linearized/assembled MNA system, and
//! gain response without retaining native C handles across worker calls.
//!
//! Every step mirrors the frozen Python scalar path exactly:
//!
//! * card -> BSIM ABI: `Bsim4ModelCard.__post_init__` semantics (lower-cased
//!   keys, `level`/`version` dropped) and, for TSMC28 only, the
//!   `to_bsim4_cards()` `mulu0 -> u0` mobility fold (pop `mulu0`; if != 1.0
//!   multiply the model's `u0`; error when `u0` is absent).
//! * handle build: `co_bsim4::create(polarity, temp_K)` + `set_model*` +
//!   `set_instance*` + `setup` (the `_NativeDevice.__init__` sequence).
//! * DC: `transient_engine::solve_dc` — the same kernel the Python rust-engine
//!   path calls through `DeviceTransientProblem.solve_dc`.
//! * small-signal: one `eval_vp` per device at the operating point; the raw
//!   4x4 conductance/capacitance are the `get_terminal_linearization` output
//!   and the eval leaves the handle biased at the op, which `co_bsim4::noise`
//!   requires (the evaluate-then-noise call order of `noise_solver`).
//! * noise: per-device 4x4 total spectral density at each frequency,
//!   `max(Re(z S z*), 0)` with the transposed-solve transimpedance vector,
//!   plus resistor thermal noise `4 k T / R` at the template's shared
//!   PVT-bound MOS temperature.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use co_bsim4::CoBsim4;
use co_core::campaign::{
    CandidateEvaluator, CandidateOutcome, band_rms, bw_from_gain, unity_gain_freq,
};
use co_core::{lti, mna, transient, transient_engine};
use co_pdk::CompiledPdk as PdkCompiled;

use crate::campaign::{campaign_bias_schema, parse_campaign_bias};
use crate::convert::{
    LtiBranchRecord, LtiCccsRecord, LtiCcvsRecord, LtiVccsRecord, LtiVcvsRecord, LtiVoltageRecord,
    TermRecord, optional_field, optional_index, required, term,
};
use crate::pdk::pdk_error_to_py;
use crate::transient::CircuitProblem;

/// Boltzmann constant — `noise_solver._KB`.
const KB: f64 = 1.380649e-23;
const DEFAULT_TEMP: f64 = 300.15;

/// Candidate-invariant static description of one device slot.
#[derive(Clone, Debug)]
pub struct DeviceStatic {
    /// "nmos" / "pmos" — the `CompiledPdk` polarity request.
    pub polarity: String,
    /// +1 NMOS / -1 PMOS — `Bsim4ModelCard.polarity`.
    pub polarity_sign: i32,
    /// Bulk rail voltage (`wrapper.vb`).
    pub vb: f64,
    /// Handle temperature in kelvin (`wrapper.temperature`).
    pub temperature_k: f64,
    /// Card-selection temperature in Celsius (TSMC28; ignored elsewhere).
    pub temp_c: f64,
    /// SKY130 `extract_w` card-bin width in µm (`None` = bin on the actual width).
    /// Candidate-invariant: it is the device's `extract_w` kwarg / class default,
    /// not a swept geometry. `None` for FreePDK45/TSMC28 (they bin on corner).
    pub reference_width_um: Option<f64>,
    /// TSMC28 explicit macro instance overrides (`instance`); empty elsewhere.
    pub macro_params: Vec<(String, co_spice::ParamValue)>,
    /// TSMC28 instance-geometry layout (`None` elsewhere). Regenerated per
    /// candidate geometry inside the card build, so size sweeps stay exact.
    pub layout: Option<String>,
    /// AC terminals (d, g, s) — bulk is a fixed `("v", 0.0)` fourth terminal.
    pub ac_d: mna::Term,
    pub ac_g: mna::Term,
    pub ac_s: mna::Term,
    /// Noise transimpedance node indices (solved-node terminals only).
    pub noise_nodes: [Option<usize>; 4],
}

/// Immutable silicon campaign template.
pub struct SiliconTemplate {
    pub pdk: Arc<PdkCompiled>,
    pub bias_names: Vec<String>,
    pub bias_defaults: Vec<f64>,
    /// True for TSMC28: apply the `mulu0 -> u0` fold when building cards.
    pub fold_mulu0: bool,
    pub circuit: transient::Problem,
    pub dc_devices: Vec<transient_engine::Device<4>>,
    pub devices: Vec<DeviceStatic>,
    /// LTI element base: everything except the per-candidate dense devices.
    pub lti_base: lti::Problem,
    /// Resistor thermal-noise injections `(a_term, b_term, 4kT/R)` at the
    /// template's shared device temperature.
    pub resistor_noise: Vec<(mna::Term, mna::Term, f64)>,
    pub output_weights: Vec<(usize, f64)>,
    pub sense: Vec<f64>,
    pub vin_norm: f64,
    pub freqs: Vec<f64>,
    pub band_lo: f64,
    pub band_hi: f64,
    pub dc_guesses: Vec<Vec<f64>>,
    pub dc_options: transient_engine::DcOptions,
    pub latch_nodes: Option<(usize, usize)>,
}

/// One candidate device geometry: `w`/`l` in µm, `nf`/`mult` counts, `delvto`
/// mismatch volts.
#[derive(Clone, Copy, Debug)]
pub struct SiliconGeom {
    pub w_um: f64,
    pub l_um: f64,
    pub nf: i64,
    pub mult: i64,
    pub delvto: f64,
}

#[derive(Clone, Debug)]
pub struct SiliconCandidate {
    pub devices: Vec<SiliconGeom>,
    pub corner: String,
    pub bias: Vec<f64>,
    pub dc_guesses: Option<Vec<Vec<f64>>>,
    pub seed: Option<Vec<f64>>,
    pub trust_seed_as_op: bool,
}

/// Metrics with the same key shape as the AFE family, plus two dataset labels
/// that are already computed in the pipeline (no extra math): the DC gain
/// (``av_dc_db`` = gain at the lowest analysis frequency, the `gain_dB` label) and
/// the per-device DC channel current (``ich`` = |drain terminal current|, the
/// input to the frozen ``explore._supply_power_uW`` `power_uW` reduction).
#[derive(Clone, Debug)]
pub struct SiliconMetrics {
    pub gain_peak_db: f64,
    pub bw_hz: f64,
    pub ugf_hz: f64,
    pub irn_uv: f64,
    pub orn_v: f64,
    pub latch_dv: f64,
    pub dc_op: Vec<f64>,
    pub dc_iterations: usize,
    pub dc_from_seed: bool,
    pub av_dc_db: f64,
    pub ich: Vec<f64>,
    pub terminal_currents: Vec<[f64; 4]>,
}

/// Owned native BSIM4 handle (freed on drop). Created, used, and destroyed on
/// one worker thread — it never crosses threads.
struct HandleGuard(*mut CoBsim4);

impl Drop for HandleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { co_bsim4::destroy(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// `Bsim4ModelCard.__post_init__` normalization: lower-case keys, drop
/// `level`/`version`, reject non-finite values.
fn normalize_model(params: &HashMap<String, f64>) -> Result<HashMap<String, f64>, String> {
    let mut out = HashMap::with_capacity(params.len());
    for (name, value) in params {
        let key = name.to_lowercase();
        if key == "level" || key == "version" {
            continue;
        }
        if !value.is_finite() {
            return Err(format!("model parameter {key:?} is non-finite: {value}"));
        }
        out.insert(key, *value);
    }
    Ok(out)
}

/// `Bsim4InstanceCard.__post_init__` normalization (lower-case + finite).
fn normalize_instance(params: &HashMap<String, f64>) -> Result<HashMap<String, f64>, String> {
    let mut out = HashMap::with_capacity(params.len());
    for (name, value) in params {
        if !value.is_finite() {
            return Err(format!(
                "instance parameter {name:?} is non-finite: {value}"
            ));
        }
        out.insert(name.to_lowercase(), *value);
    }
    Ok(out)
}

/// Build one native handle from a compiled numeric card, applying the TSMC28
/// `mulu0 -> u0` fold when requested. Mirrors `to_bsim4_cards()` +
/// `_NativeDevice.__init__`.
fn build_handle(
    template: &SiliconTemplate,
    stat: &DeviceStatic,
    geom: &SiliconGeom,
    corner: &str,
) -> Result<HandleGuard, String> {
    let card = template
        .pdk
        .numeric_card(
            &stat.polarity,
            corner,
            stat.temp_c,
            Some(geom.w_um),
            Some(geom.l_um),
            geom.nf,
            geom.mult,
            Some(geom.delvto),
            stat.reference_width_um,
            stat.layout.as_deref(),
            &stat.macro_params,
        )
        .map_err(|error| format!("numeric card failed: {}", error.message))?;
    let mut model = normalize_model(&card.model_parameters)?;
    let mut instance = normalize_instance(&card.instance_parameters)?;
    if template.fold_mulu0 {
        co_pdk::apply_mulu0_fold(&mut model, &mut instance).map_err(|error| error.message)?;
    }

    let handle = unsafe { co_bsim4::create(stat.polarity_sign, stat.temperature_k) };
    if handle.is_null() {
        return Err("BSIM4 native device allocation failed".to_string());
    }
    let guard = HandleGuard(handle);
    for (name, value) in &model {
        let cname = CString::new(name.as_str())
            .map_err(|_| format!("model parameter name {name:?} contains NUL"))?;
        let status = unsafe { co_bsim4::set_model(guard.0, cname.as_ptr(), *value) };
        if status != 0 {
            return Err(format!("model setup failed for {name:?} (status {status})"));
        }
    }
    for (name, value) in &instance {
        let cname = CString::new(name.as_str())
            .map_err(|_| format!("instance parameter name {name:?} contains NUL"))?;
        let status = unsafe { co_bsim4::set_instance(guard.0, cname.as_ptr(), *value) };
        if status != 0 {
            return Err(format!(
                "instance setup failed for {name:?} (status {status})"
            ));
        }
    }
    let status = unsafe { co_bsim4::setup(guard.0) };
    if status != 0 {
        return Err(format!("BSIM4 temperature/setup failed (status {status})"));
    }
    Ok(guard)
}

struct GuardEvaluator<'a> {
    handles: &'a [HandleGuard],
}

impl transient_engine::Evaluator<4> for GuardEvaluator<'_> {
    fn evaluate(
        &mut self,
        index: usize,
        terminals: [f64; 4],
    ) -> Option<transient_engine::Evaluation<4>> {
        let handle = self.handles.get(index)?.0;
        let mut evaluation = transient_engine::Evaluation::<4>::default();
        let status = unsafe {
            co_bsim4::eval_vp(
                handle,
                terminals.as_ptr(),
                evaluation.currents.as_mut_ptr(),
                evaluation.conductance.as_flattened_mut().as_mut_ptr(),
                evaluation.charges.as_mut_ptr(),
                evaluation.capacitance.as_flattened_mut().as_mut_ptr(),
            )
        };
        (status == 0).then_some(evaluation)
    }

    /// DC-Newton eval (D6 acLoad-skip): skip the small-signal capacitance/charge
    /// extraction unless `CIRCUIT_BSIM4_FULL_EVAL` forces the full path. `solve_dc`
    /// consumes only currents+conductance, which are bit-for-bit identical.
    fn evaluate_dc(
        &mut self,
        index: usize,
        terminals: [f64; 4],
    ) -> Option<transient_engine::Evaluation<4>> {
        let handle = self.handles.get(index)?.0;
        let mut evaluation = transient_engine::Evaluation::<4>::default();
        let status = unsafe {
            co_bsim4::eval_vp_dc(
                handle,
                terminals.as_ptr(),
                evaluation.currents.as_mut_ptr(),
                evaluation.conductance.as_flattened_mut().as_mut_ptr(),
                evaluation.charges.as_mut_ptr(),
                evaluation.capacitance.as_flattened_mut().as_mut_ptr(),
                co_bsim4::full_eval_forced(),
            )
        };
        (status == 0).then_some(evaluation)
    }
}

pub struct SiliconEvaluator<'a> {
    pub template: &'a SiliconTemplate,
    pub candidates: &'a [SiliconCandidate],
    pub compute_noise: bool,
    /// Whether the batch runs candidates concurrently, so a candidate should
    /// leave the shared device pool alone.
    pub outer_parallel: bool,
}

/// Candidate state retained between campaign stages.
///
/// Only owned numeric data is kept here. Native BSIM handles are intentionally
/// absent: a prepared batch may be resumed from a different Rayon worker in a
/// later Python call, while the C host's handles have worker-local lifetimes.
/// Noise continuation rebuilds and biases handles at `dc_op`, but reuses the
/// expensive DC solution, device linearization, assembled MNA system, and
/// forward AC gain sweep.
pub struct SiliconPrepared {
    pub candidate: SiliconCandidate,
    pub system: lti::System,
    pub gains: Vec<f64>,
    pub base_metrics: SiliconMetrics,
}

type LinearizedState = (lti::System, Vec<f64>, Vec<[f64; 4]>);

fn validate_candidate(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    index: usize,
) -> Result<(), String> {
    if cand.devices.len() != template.devices.len() {
        return Err(format!(
            "candidate {index} has {} devices, template has {}",
            cand.devices.len(),
            template.devices.len()
        ));
    }
    if cand.bias.len() != template.bias_defaults.len()
        || cand.bias.iter().any(|value| !value.is_finite())
    {
        return Err(format!(
            "candidate {index} has invalid bias vector length {} (expected {})",
            cand.bias.len(),
            template.bias_defaults.len()
        ));
    }
    if cand.dc_guesses.as_ref().is_some_and(|guesses| {
        guesses.iter().any(|guess| {
            guess.len() != template.circuit.size || guess.iter().any(|value| !value.is_finite())
        })
    }) {
        return Err(format!(
            "candidate {index} has an invalid DC guess; expected finite vectors of length {}",
            template.circuit.size
        ));
    }
    Ok(())
}

fn build_handles(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    index: usize,
) -> Result<Vec<HandleGuard>, String> {
    let mut handles = Vec::with_capacity(template.devices.len());
    for (stat, geom) in template.devices.iter().zip(&cand.devices) {
        handles.push(
            build_handle(template, stat, geom, &cand.corner)
                .map_err(|error| format!("candidate {index}: {error}"))?,
        );
    }
    Ok(handles)
}

fn solve_dc(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    handles: &[HandleGuard],
    index: usize,
) -> Result<(Vec<f64>, usize, bool), String> {
    if let (true, Some(seed)) = (cand.trust_seed_as_op, &cand.seed) {
        if seed.len() != template.circuit.size {
            return Err(format!(
                "candidate {index}: seed length {} != n_aug {}",
                seed.len(),
                template.circuit.size
            ));
        }
        return Ok((seed.clone(), 0, true));
    }
    let mut guesses: Vec<&[f64]> = Vec::new();
    if let Some(seed) = &cand.seed {
        if seed.len() != template.circuit.size {
            return Err(format!(
                "candidate {index}: seed length {} != n_aug {}",
                seed.len(),
                template.circuit.size
            ));
        }
        guesses.push(seed.as_slice());
    }
    let default_guesses = cand.dc_guesses.as_ref().unwrap_or(&template.dc_guesses);
    for guess in default_guesses {
        guesses.push(guess.as_slice());
    }
    let starts: Vec<Vec<f64>> = guesses.iter().map(|guess| guess.to_vec()).collect();
    let mut evaluator = GuardEvaluator { handles };
    let found = transient_engine::solve_dc_homotopy(
        &template.circuit,
        &template.dc_devices,
        &mut evaluator,
        &starts,
        &cand.bias,
        template.dc_options,
        transient_engine::Homotopy {
            gmin_stepping: true,
            source_stepping: true,
        },
    );
    match found {
        Some(found) => {
            let from_seed = found.start == Some(0) && cand.seed.is_some();
            Ok((found.result.state, found.result.iterations, from_seed))
        }
        None => Err(format!(
            "candidate {index}: DC did not converge from any guess"
        )),
    }
}

fn evaluate_devices_at_op(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    handles: &[HandleGuard],
    dc_op: &[f64],
    index: usize,
) -> Result<Vec<transient_engine::Evaluation<4>>, String> {
    let mut evaluations = Vec::with_capacity(template.devices.len());
    for (slot, (stat, handle)) in template.devices.iter().zip(handles).enumerate() {
        let dc_terms = &template.dc_devices[slot].terms;
        let resolve = |term: &mna::Term, terminal: &str| {
            term.resolve(dc_op, &cand.bias).ok_or_else(|| {
                format!("candidate {index}: device {slot} {terminal} bias is missing")
            })
        };
        let vd = resolve(&dc_terms[0], "drain")?;
        let vg = resolve(&dc_terms[1], "gate")?;
        let vs = resolve(&dc_terms[2], "source")?;
        let mut evaluation = transient_engine::Evaluation::<4>::default();
        let status = unsafe {
            co_bsim4::eval_vp(
                handle.0,
                [vd, vg, vs, stat.vb].as_ptr(),
                evaluation.currents.as_mut_ptr(),
                evaluation.conductance.as_flattened_mut().as_mut_ptr(),
                evaluation.charges.as_mut_ptr(),
                evaluation.capacitance.as_flattened_mut().as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(format!(
                "candidate {index}: BSIM4 evaluation failed at the operating point"
            ));
        }
        evaluations.push(evaluation);
    }
    Ok(evaluations)
}

fn bias_and_linearize(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    handles: &[HandleGuard],
    dc_op: &[f64],
    index: usize,
) -> Result<LinearizedState, String> {
    let evaluations = evaluate_devices_at_op(template, cand, handles, dc_op, index)?;
    let mut problem = template.lti_base.clone();
    let mut ich = Vec::with_capacity(template.devices.len());
    let mut terminal_currents = Vec::with_capacity(template.devices.len());
    for (stat, evaluation) in template.devices.iter().zip(evaluations) {
        ich.push(evaluation.currents[0].abs());
        terminal_currents.push(evaluation.currents);
        problem.dense_devices.push(lti::DenseDevice {
            terms: vec![
                stat.ac_d,
                stat.ac_g,
                stat.ac_s,
                mna::Term {
                    kind: 2,
                    reference: 0,
                    value: 0.0,
                },
            ],
            conductance: evaluation.conductance.as_flattened().to_vec(),
            capacitance: evaluation.capacitance.as_flattened().to_vec(),
        });
    }
    let system = problem
        .try_assemble()
        .map_err(|error| format!("candidate {index}: AC assembly failed: {error}"))?;
    Ok((system, ich, terminal_currents))
}

fn solve_gain(
    template: &SiliconTemplate,
    system: &lti::System,
    index: usize,
    inner_parallel: bool,
) -> Result<Vec<f64>, String> {
    let voltages = if inner_parallel {
        system.solve_frequencies_parallel(&template.freqs)
    } else {
        system.solve_frequencies_serial(&template.freqs)
    }
    .ok_or_else(|| format!("candidate {index}: AC solve singular"))?;
    let mut gains = Vec::with_capacity(template.freqs.len());
    for row in &voltages {
        let mut re = 0.0;
        let mut im = 0.0;
        for &(node, weight) in &template.output_weights {
            re += weight * row[node].re;
            im += weight * row[node].im;
        }
        gains.push((re / template.vin_norm).hypot(im / template.vin_norm));
    }
    Ok(gains)
}

fn prepare_with_handles(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    index: usize,
    inner_parallel: bool,
) -> Result<(SiliconPrepared, Vec<HandleGuard>), String> {
    validate_candidate(template, cand, index)?;
    let handles = build_handles(template, cand, index)?;
    let (dc_op, dc_iterations, dc_from_seed) = solve_dc(template, cand, &handles, index)?;
    let (system, ich, terminal_currents) =
        bias_and_linearize(template, cand, &handles, &dc_op, index)?;
    let gains = solve_gain(template, &system, index, inner_parallel)?;
    let peak = gains.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let gain_peak_db = 20.0 * peak.max(1e-9).log10();
    let av_dc_db = 20.0 * gains.first().copied().unwrap_or(0.0).max(1e-9).log10();
    let latch_dv = match template.latch_nodes {
        Some((a, b)) => (dc_op[a] - dc_op[b]).abs(),
        None => 0.0,
    };
    let base_metrics = SiliconMetrics {
        gain_peak_db,
        bw_hz: bw_from_gain(&template.freqs, &gains),
        ugf_hz: unity_gain_freq(&template.freqs, &gains),
        irn_uv: f64::NAN,
        orn_v: f64::NAN,
        latch_dv,
        dc_op,
        dc_iterations,
        dc_from_seed,
        av_dc_db,
        ich,
        terminal_currents,
    };
    Ok((
        SiliconPrepared {
            candidate: cand.clone(),
            system,
            gains,
            base_metrics,
        },
        handles,
    ))
}

pub fn prepare_candidate(
    template: &SiliconTemplate,
    cand: &SiliconCandidate,
    index: usize,
    inner_parallel: bool,
) -> Result<SiliconPrepared, String> {
    prepare_with_handles(template, cand, index, inner_parallel).map(|(prepared, _)| prepared)
}

fn noise_metrics(
    template: &SiliconTemplate,
    prepared: &SiliconPrepared,
    handles: &[HandleGuard],
    index: usize,
    inner_parallel: bool,
) -> Result<(f64, f64), String> {
    let tvec = if inner_parallel {
        prepared
            .system
            .solve_transpose_parallel(&template.freqs, &template.sense)
    } else {
        prepared
            .system
            .solve_transpose_serial(&template.freqs, &template.sense)
    }
    .ok_or_else(|| format!("candidate {index}: noise transpose solve singular"))?;

    let nfreq = template.freqs.len();
    let mut out_psd = vec![0.0; nfreq];
    let mut total_re = [0.0f64; 16];
    let mut total_im = [0.0f64; 16];
    let mut flicker_re = [0.0f64; 16];
    let mut flicker_im = [0.0f64; 16];
    for (stat, handle) in template.devices.iter().zip(handles) {
        for (fi, &frequency) in template.freqs.iter().enumerate() {
            let status = unsafe {
                co_bsim4::noise(
                    handle.0,
                    frequency,
                    total_re.as_mut_ptr(),
                    total_im.as_mut_ptr(),
                    flicker_re.as_mut_ptr(),
                    flicker_im.as_mut_ptr(),
                )
            };
            if status != 0 {
                return Err(format!(
                    "candidate {index}: BSIM4 noise evaluation failed (status {status})"
                ));
            }
            let mut z = [lti::Complex { re: 0.0, im: 0.0 }; 4];
            for (slot, node) in stat.noise_nodes.iter().enumerate() {
                if let Some(node) = node {
                    z[slot] = tvec[fi][*node];
                }
            }
            let mut acc = 0.0;
            for (row, zi) in z.iter().enumerate() {
                for (col, zj) in z.iter().enumerate() {
                    let s_re = total_re[row * 4 + col];
                    let s_im = total_im[row * 4 + col];
                    let zr = zi.re * s_re - zi.im * s_im;
                    let zi_im = zi.re * s_im + zi.im * s_re;
                    acc += zr * zj.re + zi_im * zj.im;
                }
            }
            out_psd[fi] += acc.max(0.0);
        }
    }
    for (a, b, s_th) in &template.resistor_noise {
        for (fi, psd) in out_psd.iter_mut().enumerate() {
            let mut zre = 0.0f64;
            let mut zim = 0.0f64;
            if a.kind == 0 {
                zre += tvec[fi][a.reference].re;
                zim += tvec[fi][a.reference].im;
            }
            if b.kind == 0 {
                zre -= tvec[fi][b.reference].re;
                zim -= tvec[fi][b.reference].im;
            }
            let zabs = zre.hypot(zim);
            *psd += zabs * zabs * s_th;
        }
    }
    let mut irn_psd = vec![0.0; nfreq];
    for (fi, value) in irn_psd.iter_mut().enumerate() {
        *value = out_psd[fi] / (prepared.gains[fi] * prepared.gains[fi]).max(1e-300);
    }
    Ok((
        band_rms(
            &template.freqs,
            &irn_psd,
            template.band_lo,
            template.band_hi,
        ) * 1e6,
        band_rms(
            &template.freqs,
            &out_psd,
            template.band_lo,
            template.band_hi,
        ),
    ))
}

fn finish_with_handles(
    template: &SiliconTemplate,
    prepared: &SiliconPrepared,
    handles: &[HandleGuard],
    index: usize,
    inner_parallel: bool,
    compute_noise: bool,
) -> Result<SiliconMetrics, String> {
    let mut metrics = prepared.base_metrics.clone();
    if compute_noise {
        let (irn_uv, orn_v) = noise_metrics(template, prepared, handles, index, inner_parallel)?;
        metrics.irn_uv = irn_uv;
        metrics.orn_v = orn_v;
    }
    Ok(metrics)
}

pub fn finish_prepared(
    template: &SiliconTemplate,
    prepared: &SiliconPrepared,
    index: usize,
    inner_parallel: bool,
    compute_noise: bool,
) -> Result<SiliconMetrics, String> {
    if !compute_noise {
        return Ok(prepared.base_metrics.clone());
    }
    let handles = build_handles(template, &prepared.candidate, index)?;
    // BSIM noise reads the model state established by the immediately preceding
    // operating-point evaluation. Re-bias fresh handles without rebuilding the
    // already retained linearized MNA system.
    let _ = evaluate_devices_at_op(
        template,
        &prepared.candidate,
        &handles,
        &prepared.base_metrics.dc_op,
        index,
    )?;
    finish_with_handles(template, prepared, &handles, index, inner_parallel, true)
}

impl CandidateEvaluator for SiliconEvaluator<'_> {
    type Output = SiliconMetrics;

    fn evaluate(&self, index: usize, inner_parallel: bool) -> CandidateOutcome<SiliconMetrics> {
        // Candidates are the parallel level unless the batch handed the pool to
        // the inner frequency sweep, so this candidate's device batches are
        // evaluated inline rather than contending for the shared BSIM pool. A
        // single-worker batch has no outer parallelism to protect.
        let _serial =
            (self.outer_parallel && !inner_parallel).then(co_bsim4::SerialEvalGuard::enter);
        let cand = self
            .candidates
            .get(index)
            .ok_or_else(|| format!("candidate index {index} out of range"))?;
        let (prepared, handles) = prepare_with_handles(self.template, cand, index, inner_parallel)?;
        finish_with_handles(
            self.template,
            &prepared,
            &handles,
            index,
            inner_parallel,
            self.compute_noise,
        )
    }
}

// ---------------------------------------------------------------------------
// Template / candidate marshalling (mirrors the AFE family's record formats).
// ---------------------------------------------------------------------------

type SilDeviceRecord = (
    String, // polarity "nmos"/"pmos"
    f64,    // vb
    f64,    // temperature_k
    f64,    // temp_c (card selection)
    TermRecord,
    TermRecord,
    TermRecord,            // ac d, g, s
    Option<f64>,           // reference_width_um (SKY130 extract_w; None elsewhere)
    Vec<MacroParamRecord>, // TSMC28 explicit macro overrides (empty elsewhere)
    Option<String>,        // TSMC28 layout (None elsewhere)
);
/// `(name, number, expression)`: exactly one of number/expression is set.
pub(crate) type MacroParamRecord = (String, Option<f64>, Option<String>);

pub(crate) fn macro_params_from_records(
    records: Vec<MacroParamRecord>,
) -> PyResult<Vec<(String, co_spice::ParamValue)>> {
    records
        .into_iter()
        .map(|(name, number, expression)| match (number, expression) {
            (Some(value), None) if value.is_finite() => {
                Ok((name, co_spice::ParamValue::Num(value)))
            }
            (None, Some(text)) => Ok((name, co_spice::ParamValue::Str(text))),
            _ => Err(PyValueError::new_err(format!(
                "macro parameter {name:?} needs exactly one finite number or expression"
            ))),
        })
        .collect()
}
type SilDcDeviceRecord = (Vec<TermRecord>, Vec<i64>);
type SilResNoiseRecord = (TermRecord, TermRecord, f64);

pub(crate) fn build_silicon_template(
    spec: &Bound<'_, PyDict>,
    circuit: transient::Problem,
) -> PyResult<SiliconTemplate> {
    let pdk_name: String = required(spec, "pdk")?;
    let root: Option<String> = optional_field(spec, "root")?;
    let pdk = PdkCompiled::new(&pdk_name, root).map_err(pdk_error_to_py)?;
    let fold_mulu0 = pdk_name == "tsmc28";

    let dc_records: Vec<SilDcDeviceRecord> = required(spec, "dc_devices")?;
    let mut dc_devices = Vec::with_capacity(dc_records.len());
    for (index, (terms, rows)) in dc_records.into_iter().enumerate() {
        if terms.len() != 4 || rows.len() != 4 {
            return Err(PyValueError::new_err(
                "each silicon DC device needs four terms and four rows",
            ));
        }
        dc_devices.push(transient_engine::Device {
            terms: [
                term(terms[0]),
                term(terms[1]),
                term(terms[2]),
                term(terms[3]),
            ],
            rows: [
                optional_index(rows[0])?,
                optional_index(rows[1])?,
                optional_index(rows[2])?,
                optional_index(rows[3])?,
            ],
            evaluator_index: index,
        });
    }

    let device_records: Vec<SilDeviceRecord> = required(spec, "devices")?;
    if device_records.len() != dc_devices.len() {
        return Err(PyValueError::new_err(
            "devices and dc_devices must have equal length",
        ));
    }
    let mut devices = Vec::with_capacity(device_records.len());
    for record in device_records {
        let polarity = record.0.to_lowercase();
        let polarity_sign = match polarity.as_str() {
            "nmos" => 1,
            "pmos" => -1,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported polarity {other:?} (expected nmos/pmos)"
                )));
            }
        };
        let ac_d = term(record.4);
        let ac_g = term(record.5);
        let ac_s = term(record.6);
        let reference_width_um = record.7;
        if reference_width_um.is_some_and(|width| !(width.is_finite() && width > 0.0)) {
            return Err(PyValueError::new_err(
                "reference_width_um must be a positive finite width or None",
            ));
        }
        let node_of = |value: mna::Term| (value.kind == 0).then_some(value.reference);
        devices.push(DeviceStatic {
            polarity,
            polarity_sign,
            vb: record.1,
            temperature_k: record.2,
            temp_c: record.3,
            reference_width_um,
            macro_params: macro_params_from_records(record.8)?,
            layout: record.9,
            ac_d,
            ac_g,
            ac_s,
            noise_nodes: [node_of(ac_d), node_of(ac_g), node_of(ac_s), None],
        });
    }
    let resistor_temperature = devices
        .first()
        .map(|device| device.temperature_k)
        .unwrap_or(DEFAULT_TEMP);
    if !resistor_temperature.is_finite() || resistor_temperature <= 0.0 {
        return Err(PyValueError::new_err(
            "MOS temperature must be positive finite kelvin",
        ));
    }
    if devices.iter().skip(1).any(|device| {
        !device.temperature_k.is_finite()
            || (device.temperature_k - resistor_temperature).abs() > 1e-9
    }) {
        return Err(PyValueError::new_err(
            "resistor thermal noise requires one shared circuit temperature",
        ));
    }

    let size: usize = required(spec, "n_aug")?;
    let capacitors: Vec<LtiBranchRecord> = required(spec, "ac_caps")?;
    let resistors: Vec<LtiBranchRecord> = required(spec, "ac_resistors")?;
    let vccs: Vec<LtiVccsRecord> = required(spec, "ac_vccs")?;
    let voltage_sources: Vec<LtiVoltageRecord> = required(spec, "ac_vsources")?;
    let vcvs: Vec<LtiVcvsRecord> = required(spec, "ac_vcvs")?;
    let cccs: Vec<LtiCccsRecord> = required(spec, "ac_cccs")?;
    let ccvs: Vec<LtiCcvsRecord> = required(spec, "ac_ccvs")?;
    let lti_base = lti::Problem {
        size,
        dense_devices: Vec::new(),
        mos_devices: Vec::new(),
        capacitors: capacitors
            .into_iter()
            .map(|record| lti::Branch {
                a: term(record.0),
                b: term(record.1),
                value: record.2,
            })
            .collect(),
        resistors: resistors
            .into_iter()
            .map(|record| lti::Branch {
                a: term(record.0),
                b: term(record.1),
                value: record.2,
            })
            .collect(),
        vccs: vccs
            .into_iter()
            .map(|record| lti::Vccs {
                p: term(record.0),
                q: term(record.1),
                cp: term(record.2),
                cn: term(record.3),
                gm: record.4,
            })
            .collect(),
        voltage_sources: voltage_sources
            .into_iter()
            .map(|record| lti::VoltageSource {
                p: term(record.0),
                q: term(record.1),
                branch: record.2,
                emf_re: record.3,
                emf_im: record.4,
            })
            .collect(),
        vcvs: vcvs
            .into_iter()
            .map(|record| lti::Vcvs {
                p: term(record.0),
                q: term(record.1),
                cp: term(record.2),
                cn: term(record.3),
                branch: record.4,
                mu: record.5,
            })
            .collect(),
        cccs: cccs
            .into_iter()
            .map(|record| lti::Cccs {
                p: term(record.0),
                q: term(record.1),
                control_branch: record.2,
                beta: record.3,
            })
            .collect(),
        ccvs: ccvs
            .into_iter()
            .map(|record| lti::Ccvs {
                p: term(record.0),
                q: term(record.1),
                control_branch: record.2,
                branch: record.3,
                gamma: record.4,
            })
            .collect(),
    };

    let resistor_noise: Vec<SilResNoiseRecord> = required(spec, "resistor_noise")?;
    let resistor_noise = resistor_noise
        .into_iter()
        .map(|(a, b, resistance)| {
            (
                term(a),
                term(b),
                4.0 * KB * resistor_temperature / resistance,
            )
        })
        .collect();

    let band: Vec<f64> = required(spec, "band")?;
    if band.len() != 2 {
        return Err(PyValueError::new_err("band must be [f_lo, f_hi]"));
    }
    let dc_opts: Vec<f64> = required(spec, "dc_options")?;
    if dc_opts.len() != 3 {
        return Err(PyValueError::new_err(
            "dc_options must be [max_iterations, step_limit, gmin]",
        ));
    }
    let [reltol, vabstol, iabstol] = crate::convert::dc_tolerances(spec)?;

    let (bias_names, bias_defaults) = campaign_bias_schema(spec)?;

    Ok(SiliconTemplate {
        pdk: Arc::new(pdk),
        bias_names,
        bias_defaults,
        fold_mulu0,
        circuit,
        dc_devices,
        devices,
        lti_base,
        resistor_noise,
        output_weights: required(spec, "output_weights")?,
        sense: required(spec, "sense")?,
        vin_norm: required(spec, "vin_norm")?,
        freqs: required(spec, "freqs")?,
        band_lo: band[0],
        band_hi: band[1],
        dc_guesses: required(spec, "dc_guesses")?,
        dc_options: transient_engine::DcOptions {
            max_iterations: dc_opts[0] as usize,
            reltol,
            vabstol,
            iabstol,
            step_limit: dc_opts[1],
            gmin: dc_opts[2],
        },
        latch_nodes: optional_field(spec, "latch_nodes")?,
    })
}

pub(crate) fn parse_silicon_candidate(
    item: &Bound<'_, PyAny>,
    template: &SiliconTemplate,
) -> PyResult<SiliconCandidate> {
    let dict = item.cast::<PyDict>()?;
    let corner: String = required(dict, "corner")?;
    let geoms: Vec<Vec<f64>> = required(dict, "devices")?;
    let mut devices = Vec::with_capacity(geoms.len());
    for geom in geoms {
        if geom.len() != 5 {
            return Err(PyValueError::new_err(
                "each silicon candidate device must be [w_um, l_um, nf, mult, delvto]",
            ));
        }
        devices.push(SiliconGeom {
            w_um: geom[0],
            l_um: geom[1],
            nf: geom[2] as i64,
            mult: geom[3] as i64,
            delvto: geom[4],
        });
    }
    let bias = parse_campaign_bias(dict, &template.bias_names, &template.bias_defaults)?;
    let dc_guesses: Option<Vec<Vec<f64>>> = optional_field(dict, "dc_guesses")?;
    let seed: Option<Vec<f64>> = optional_field(dict, "seed")?;
    let trust_seed_as_op: bool = optional_field(dict, "trust_seed_as_op")?.unwrap_or(false);
    Ok(SiliconCandidate {
        devices,
        corner,
        bias,
        dc_guesses,
        seed,
        trust_seed_as_op,
    })
}

/// The `template` key must reference an `CircuitProblem`-compatible
/// passive circuit under `"circuit"`; extract it and clear device slots.
pub(crate) fn extract_circuit(spec: &Bound<'_, PyDict>) -> PyResult<transient::Problem> {
    let circuit_obj = spec
        .get_item("circuit")?
        .ok_or_else(|| PyKeyError::new_err("circuit"))?;
    let circuit_ref = circuit_obj.extract::<PyRef<'_, CircuitProblem>>()?;
    let circuit = circuit_ref.problem.clone();
    if !circuit.validate() {
        return Err(PyValueError::new_err("invalid silicon campaign circuit"));
    }
    Ok(circuit)
}
