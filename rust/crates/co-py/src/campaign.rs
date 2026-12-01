//! Compiled campaign / candidate executor (co-core `campaign` + `otft_campaign`).
//!
//! `CompiledCampaign` holds an immutable circuit template + analysis plan
//! (marshalled once from `CompiledTopology(AFE_TOPO, bias)`) and evaluates a
//! candidate matrix through device-build -> DC -> AC -> noise entirely under one
//! `py.detach`, with no per-candidate Python callback. Only the AFE OTFT family
//! is wired in this step (R5-C); silicon families follow in R5-D. Not connected
//! to any production workflow — the Python analysis paths stay live.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::convert::TermRecord;
use crate::convert::optional_field;
use crate::convert::optional_index;
use crate::convert::required;
use crate::convert::term;
use crate::silicon_campaign;
use co_core::{campaign, otft_campaign};

// `(kind, reference, value)` triple: kind 0 = solved-node index, 2 = fixed
// rail/AC value. Shared by DC bias tokens and AC (`mna::Term`) tokens.
type CampDeviceRecord = (
    TermRecord,
    TermRecord,
    TermRecord,
    i64,
    i64,
    TermRecord,
    TermRecord,
    TermRecord,
    i64,
);
type CampCapRecord = (TermRecord, TermRecord, f64);

fn bias_term(record: TermRecord) -> otft_campaign::BiasTerm {
    match record.0 {
        0 => otft_campaign::BiasTerm::Solved(record.1),
        1 => otft_campaign::BiasTerm::Candidate(record.1),
        _ => otft_campaign::BiasTerm::Rail(record.2),
    }
}

fn noise_index(record: TermRecord) -> Option<usize> {
    (record.0 == 0).then_some(record.1)
}

pub(crate) fn campaign_bias_schema(spec: &Bound<'_, PyDict>) -> PyResult<(Vec<String>, Vec<f64>)> {
    let names: Vec<String> = optional_field(spec, "bias_names")?.unwrap_or_default();
    let defaults: Vec<f64> = optional_field(spec, "bias_defaults")?.unwrap_or_default();
    if names.len() != defaults.len() {
        return Err(PyValueError::new_err(format!(
            "bias_names length {} != bias_defaults length {}",
            names.len(),
            defaults.len()
        )));
    }
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    for name in &names {
        if name.is_empty() || !seen.insert(name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "bias_names must contain unique non-empty names; invalid entry {name:?}"
            )));
        }
    }
    if defaults.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(
            "bias_defaults must contain only finite values",
        ));
    }
    Ok((names, defaults))
}

pub(crate) fn parse_campaign_bias(
    candidate: &Bound<'_, PyDict>,
    names: &[String],
    defaults: &[f64],
) -> PyResult<Vec<f64>> {
    let Some(value) = candidate.get_item("bias")? else {
        return Ok(defaults.to_vec());
    };
    if value.is_none() {
        return Ok(defaults.to_vec());
    }
    let mut bias = if let Ok(mapping) = value.cast::<PyDict>() {
        let mut merged = defaults.to_vec();
        for (key, raw) in mapping.iter() {
            let name: String = key.extract()?;
            let Some(index) = names.iter().position(|known| known == &name) else {
                return Err(PyValueError::new_err(format!(
                    "unknown candidate bias {name:?}; expected one of {names:?}"
                )));
            };
            merged[index] = raw.extract()?;
        }
        merged
    } else {
        value.extract::<Vec<f64>>()?
    };
    if bias.len() != defaults.len() {
        return Err(PyValueError::new_err(format!(
            "candidate bias length {} != template bias length {}",
            bias.len(),
            defaults.len()
        )));
    }
    if bias.iter().any(|entry| !entry.is_finite()) {
        return Err(PyValueError::new_err(
            "candidate bias must contain only finite values",
        ));
    }
    bias.shrink_to_fit();
    Ok(bias)
}

fn build_otft_template(spec: &Bound<'_, PyDict>) -> PyResult<otft_campaign::OtftTemplate> {
    let n_aug: usize = required(spec, "n_aug")?;
    let n_nodes: usize = required(spec, "n_nodes")?;
    let consts: Vec<f64> = required(spec, "consts")?;
    if consts.len() != 11 {
        return Err(PyValueError::new_err(
            "consts must be [vt, ci, roff, reg, c1, c2, c3, c4, kv, kh, temperature]",
        ));
    }
    let consts = otft_campaign::OtftConstants {
        vt: consts[0],
        ci: consts[1],
        roff: consts[2],
        reg: consts[3],
        c1: consts[4],
        c2: consts[5],
        c3: consts[6],
        c4: consts[7],
        kv: consts[8],
        kh: consts[9],
        temperature: consts[10],
    };

    let device_records: Vec<CampDeviceRecord> = required(spec, "devices")?;
    let mut devices = Vec::with_capacity(device_records.len());
    for record in device_records {
        devices.push(otft_campaign::DeviceTemplate {
            dc_d: bias_term(record.0),
            dc_g: bias_term(record.1),
            dc_s: bias_term(record.2),
            di: optional_index(record.3)?,
            gi: optional_index(record.8)?,
            si: optional_index(record.4)?,
            ac_d: term(record.5),
            ac_g: term(record.6),
            ac_s: term(record.7),
            noise_d: noise_index(record.5),
            noise_s: noise_index(record.7),
        });
    }

    let cap_records: Vec<CampCapRecord> = required(spec, "ac_caps")?;
    let ac_caps = cap_records
        .into_iter()
        .map(|(a, b, value)| (term(a), term(b), value))
        .collect();

    let band: Vec<f64> = required(spec, "band")?;
    if band.len() != 2 {
        return Err(PyValueError::new_err("band must be [f_lo, f_hi]"));
    }

    let (bias_names, bias_defaults) = campaign_bias_schema(spec)?;
    Ok(otft_campaign::OtftTemplate {
        n_aug,
        n_nodes,
        consts,
        bias_names,
        bias_defaults,
        devices,
        ac_caps,
        output_weights: required(spec, "output_weights")?,
        sense: required(spec, "sense")?,
        vin_norm: required(spec, "vin_norm")?,
        freqs: required(spec, "freqs")?,
        band_lo: band[0],
        band_hi: band[1],
        gmin: required(spec, "gmin")?,
        dc_tolerances: crate::convert::dc_tolerances(spec)?,
        dc_guesses: required(spec, "dc_guesses")?,
        latch_nodes: optional_field(spec, "latch_nodes")?,
    })
}

fn parse_candidate(
    item: &Bound<'_, PyAny>,
    template: &otft_campaign::OtftTemplate,
) -> PyResult<otft_campaign::OtftCandidate> {
    let dict = item.cast::<PyDict>()?;
    let geoms: Vec<Vec<f64>> = required(dict, "devices")?;
    let mut devices = Vec::with_capacity(geoms.len());
    for g in geoms {
        if g.len() != 7 {
            return Err(PyValueError::new_err(
                "each candidate device must be [w, l, nf, pvt0, mvt0, pbeta0, mbeta0]",
            ));
        }
        devices.push(otft_campaign::DeviceGeom {
            w: g[0],
            l: g[1],
            nf: g[2],
            pvt0: g[3],
            mvt0: g[4],
            pbeta0: g[5],
            mbeta0: g[6],
        });
    }
    let bias = parse_campaign_bias(dict, &template.bias_names, &template.bias_defaults)?;
    let dc_guesses: Option<Vec<Vec<f64>>> = optional_field(dict, "dc_guesses")?;
    let seed: Option<Vec<f64>> = optional_field(dict, "seed")?;
    let trust_seed_as_op: bool = optional_field(dict, "trust_seed_as_op")?.unwrap_or(false);
    Ok(otft_campaign::OtftCandidate {
        devices,
        bias,
        dc_guesses,
        seed,
        trust_seed_as_op,
    })
}

/// Family-normalized metrics shared by the campaign result marshal.
struct CampaignMetrics {
    gain_peak_db: f64,
    gain_dc_db: f64,
    bw_hz: f64,
    ugf_hz: f64,
    irn_uv: f64,
    orn_v: f64,
    latch_dv: f64,
    dc_op: Vec<f64>,
    terminal_currents: Vec<[f64; 4]>,
    dc_iterations: usize,
    dc_from_seed: bool,
    ich: Vec<f64>,
}

type CampaignResults = Vec<Option<Result<CampaignMetrics, String>>>;

enum CampaignKind {
    Otft(Arc<otft_campaign::OtftTemplate>),
    Silicon(Arc<silicon_campaign::SiliconTemplate>),
}

struct SiliconPrepareEvaluator<'a> {
    template: &'a silicon_campaign::SiliconTemplate,
    candidates: &'a [silicon_campaign::SiliconCandidate],
}

impl campaign::CandidateEvaluator for SiliconPrepareEvaluator<'_> {
    type Output = silicon_campaign::SiliconPrepared;

    fn evaluate(
        &self,
        index: usize,
        inner_parallel: bool,
    ) -> campaign::CandidateOutcome<Self::Output> {
        let candidate = self
            .candidates
            .get(index)
            .ok_or_else(|| format!("candidate index {index} out of range"))?;
        silicon_campaign::prepare_candidate(self.template, candidate, index, inner_parallel)
    }
}

struct SiliconPreparedEvaluator<'a> {
    template: &'a silicon_campaign::SiliconTemplate,
    prepared: &'a [Result<silicon_campaign::SiliconPrepared, String>],
    indices: &'a [usize],
    compute_noise: bool,
}

impl campaign::CandidateEvaluator for SiliconPreparedEvaluator<'_> {
    type Output = CampaignMetrics;

    fn evaluate(
        &self,
        local_index: usize,
        inner_parallel: bool,
    ) -> campaign::CandidateOutcome<Self::Output> {
        let index = *self
            .indices
            .get(local_index)
            .ok_or_else(|| format!("prepared candidate index {local_index} out of range"))?;
        let prepared = self
            .prepared
            .get(index)
            .ok_or_else(|| format!("prepared candidate index {index} out of range"))?
            .as_ref()
            .map_err(Clone::clone)?;
        silicon_campaign::finish_prepared(
            self.template,
            prepared,
            index,
            inner_parallel,
            self.compute_noise,
        )
        .map(|metrics| CampaignMetrics {
            gain_peak_db: metrics.gain_peak_db,
            gain_dc_db: metrics.av_dc_db,
            bw_hz: metrics.bw_hz,
            ugf_hz: metrics.ugf_hz,
            irn_uv: metrics.irn_uv,
            orn_v: metrics.orn_v,
            latch_dv: metrics.latch_dv,
            dc_op: metrics.dc_op,
            terminal_currents: metrics.terminal_currents,
            dc_iterations: metrics.dc_iterations,
            dc_from_seed: metrics.dc_from_seed,
            ich: metrics.ich,
        })
    }
}

fn campaign_results_to_py<'py>(
    py: Python<'py>,
    results: CampaignResults,
) -> PyResult<Bound<'py, PyList>> {
    let mut items = Vec::with_capacity(results.len());
    for slot in results {
        let dict = PyDict::new(py);
        match slot {
            None => {
                dict.set_item("ok", false)?;
                dict.set_item("cancelled", true)?;
            }
            Some(Ok(metrics)) => {
                dict.set_item("ok", true)?;
                dict.set_item("gain_peak_dB", metrics.gain_peak_db)?;
                dict.set_item("gain_dB", metrics.gain_dc_db)?;
                dict.set_item("bw_Hz", metrics.bw_hz)?;
                dict.set_item("ugf_Hz", metrics.ugf_hz)?;
                dict.set_item("irn_uV", metrics.irn_uv)?;
                dict.set_item("orn_V", metrics.orn_v)?;
                dict.set_item("latch_dV", metrics.latch_dv)?;
                dict.set_item("dc_op", metrics.dc_op)?;
                dict.set_item("terminal_currents", metrics.terminal_currents)?;
                dict.set_item("ich", metrics.ich)?;
                dict.set_item("dc_iterations", metrics.dc_iterations)?;
                dict.set_item("dc_from_seed", metrics.dc_from_seed)?;
            }
            Some(Err(message)) => {
                dict.set_item("ok", false)?;
                dict.set_item("error", message)?;
            }
        }
        items.push(dict);
    }
    PyList::new(py, items)
}

/// Reusable DC + linearization + AC state for a silicon campaign batch.
///
/// The state contains no native BSIM handles, so it can safely outlive the
/// worker call that prepared it. Noise continuation re-biases fresh handles at
/// the retained operating point and reuses the assembled MNA system and forward
/// AC response.
#[pyclass(name = "PreparedCampaign")]
pub(crate) struct PyPreparedCampaign {
    template: Arc<silicon_campaign::SiliconTemplate>,
    prepared: Vec<Result<silicon_campaign::SiliconPrepared, String>>,
    noise_evaluations: AtomicUsize,
}

#[pymethods]
impl PyPreparedCampaign {
    #[getter]
    fn family(&self) -> &str {
        "silicon_bsim4"
    }

    #[getter]
    fn count(&self) -> usize {
        self.prepared.len()
    }

    #[getter]
    fn prepared_count(&self) -> usize {
        self.prepared.iter().filter(|item| item.is_ok()).count()
    }

    #[getter]
    fn profile<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let prepared = self.prepared_count();
        let profile = PyDict::new(py);
        profile.set_item("candidate_count", self.prepared.len())?;
        profile.set_item("prepared", prepared)?;
        profile.set_item("failed", self.prepared.len() - prepared)?;
        profile.set_item("dc_ac_preparations", prepared)?;
        profile.set_item(
            "noise_continuations",
            self.noise_evaluations.load(Ordering::Relaxed),
        )?;
        Ok(profile)
    }

    /// Evaluate retained states in the requested index order. Omitting
    /// `indices` returns every candidate. `noise` adds only the transpose/noise
    /// continuation; DC, device linearization, and forward AC are never rerun.
    #[pyo3(signature = (indices=None, workers=1, analyses=None))]
    fn evaluate_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Option<Vec<usize>>,
        workers: usize,
        analyses: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let selected = indices.unwrap_or_else(|| (0..self.prepared.len()).collect());
        if let Some(index) = selected
            .iter()
            .copied()
            .find(|index| *index >= self.prepared.len())
        {
            return Err(PyValueError::new_err(format!(
                "prepared candidate index {index} out of range for {} states",
                self.prepared.len()
            )));
        }
        let compute_noise = analyses
            .as_ref()
            .map(|names| names.iter().any(|name| name == "noise"))
            .unwrap_or(false);
        let config = campaign::BatchConfig::new(workers.max(1));
        let results = py.detach(|| {
            let evaluator = SiliconPreparedEvaluator {
                template: &self.template,
                prepared: &self.prepared,
                indices: &selected,
                compute_noise,
            };
            let progress = campaign::BatchProgress::new();
            campaign::evaluate_batch(&evaluator, selected.len(), config, &progress)
        });
        if compute_noise {
            let completed = results
                .iter()
                .filter(|slot| matches!(slot, Some(Ok(_))))
                .count();
            self.noise_evaluations
                .fetch_add(completed, Ordering::Relaxed);
        }
        campaign_results_to_py(py, results)
    }
}

/// An immutable compiled campaign over one circuit template + analysis plan.
#[pyclass(name = "CompiledCampaign")]
pub(crate) struct PyCompiledCampaign {
    kind: CampaignKind,
    family: String,
}

#[pymethods]
impl PyCompiledCampaign {
    #[new]
    fn new(spec: &Bound<'_, PyDict>) -> PyResult<Self> {
        let family: String = required(spec, "family")?;
        let template_obj = spec
            .get_item("template")?
            .ok_or_else(|| PyKeyError::new_err("template"))?;
        let template_dict = template_obj.cast::<PyDict>()?;
        let kind = match family.as_str() {
            "afe_otft" => CampaignKind::Otft(Arc::new(build_otft_template(template_dict)?)),
            "silicon_bsim4" => {
                let circuit = silicon_campaign::extract_circuit(template_dict)?;
                CampaignKind::Silicon(Arc::new(silicon_campaign::build_silicon_template(
                    template_dict,
                    circuit,
                )?))
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported campaign family {other:?} (expected 'afe_otft' or 'silicon_bsim4')"
                )));
            }
        };
        Ok(Self { kind, family })
    }

    #[getter]
    fn family(&self) -> &str {
        &self.family
    }

    /// Prepare reusable DC + device-linearization + forward-AC state.
    ///
    /// This is available for every all-BSIM4 topology accepted by the generic
    /// silicon compiler. The legacy OTFT family keeps its one-shot evaluator
    /// because its compact-device state has different lifetime semantics.
    #[pyo3(signature = (candidates, workers=1))]
    fn prepare_batch(
        &self,
        py: Python<'_>,
        candidates: &Bound<'_, PyList>,
        workers: usize,
    ) -> PyResult<PyPreparedCampaign> {
        let CampaignKind::Silicon(template) = &self.kind else {
            return Err(PyValueError::new_err(
                "prepared campaign stages currently require family 'silicon_bsim4'",
            ));
        };
        let mut parsed = Vec::with_capacity(candidates.len());
        for item in candidates.iter() {
            parsed.push(silicon_campaign::parse_silicon_candidate(&item, template)?);
        }
        let ndev = template.devices.len();
        for (index, candidate) in parsed.iter().enumerate() {
            if candidate.devices.len() != ndev {
                return Err(PyValueError::new_err(format!(
                    "candidate {index} has {} devices, template has {ndev}",
                    candidate.devices.len()
                )));
            }
        }
        let template = template.clone();
        let config = campaign::BatchConfig::new(workers.max(1));
        let results = py.detach({
            let template = template.clone();
            move || {
                let evaluator = SiliconPrepareEvaluator {
                    template: &template,
                    candidates: &parsed,
                };
                let progress = campaign::BatchProgress::new();
                campaign::evaluate_batch(&evaluator, parsed.len(), config, &progress)
            }
        });
        let prepared = results
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| Err("candidate preparation was cancelled".to_string()))
            })
            .collect();
        Ok(PyPreparedCampaign {
            template,
            prepared,
            noise_evaluations: AtomicUsize::new(0),
        })
    }

    /// Evaluate a candidate matrix in one GIL-free batch. `candidates` is a list
    /// of family-specific dicts (`{devices, bias?, dc_guesses?, seed?,
    /// trust_seed_as_op?}` for AFE;
    /// plus `corner` for silicon); results come back in candidate-index order as
    /// `{ok, gain_peak_dB, bw_Hz, irn_uV, latch_dV, dc_op, dc_iterations,
    /// dc_from_seed}` (or `{ok: False, error}`).
    #[pyo3(signature = (candidates, workers=1, analyses=None))]
    fn evaluate_batch<'py>(
        &self,
        py: Python<'py>,
        candidates: &Bound<'py, PyList>,
        workers: usize,
        analyses: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let compute_noise = analyses
            .as_ref()
            .map(|names| names.iter().any(|name| name == "noise"))
            .unwrap_or(true);
        let workers = workers.max(1);
        let n = candidates.len();
        let config = campaign::BatchConfig::new(workers);

        let results: CampaignResults = match &self.kind {
            CampaignKind::Otft(template) => {
                let mut parsed = Vec::with_capacity(n);
                for item in candidates.iter() {
                    parsed.push(parse_candidate(&item, template)?);
                }
                let ndev = template.devices.len();
                for (index, candidate) in parsed.iter().enumerate() {
                    if candidate.devices.len() != ndev {
                        return Err(PyValueError::new_err(format!(
                            "candidate {index} has {} devices, template has {ndev}",
                            candidate.devices.len()
                        )));
                    }
                }
                let template = template.clone();
                py.detach(move || {
                    let evaluator = otft_campaign::OtftEvaluator {
                        template: &template,
                        candidates: &parsed,
                        compute_noise,
                    };
                    let progress = campaign::BatchProgress::new();
                    campaign::evaluate_batch(&evaluator, n, config, &progress)
                        .into_iter()
                        .map(|slot| {
                            slot.map(|outcome| {
                                outcome.map(|m| CampaignMetrics {
                                    gain_peak_db: m.gain_peak_db,
                                    gain_dc_db: m.av_dc_db,
                                    bw_hz: m.bw_hz,
                                    ugf_hz: m.ugf_hz,
                                    irn_uv: m.irn_uv,
                                    orn_v: m.orn_v,
                                    latch_dv: m.latch_dv,
                                    dc_op: m.dc_op,
                                    terminal_currents: m.terminal_currents,
                                    dc_iterations: m.dc_iterations,
                                    dc_from_seed: m.dc_from_seed,
                                    ich: Vec::new(),
                                })
                            })
                        })
                        .collect()
                })
            }
            CampaignKind::Silicon(template) => {
                let mut parsed = Vec::with_capacity(n);
                for item in candidates.iter() {
                    parsed.push(silicon_campaign::parse_silicon_candidate(&item, template)?);
                }
                let ndev = template.devices.len();
                for (index, candidate) in parsed.iter().enumerate() {
                    if candidate.devices.len() != ndev {
                        return Err(PyValueError::new_err(format!(
                            "candidate {index} has {} devices, template has {ndev}",
                            candidate.devices.len()
                        )));
                    }
                }
                let template = template.clone();
                py.detach(move || {
                    let evaluator = silicon_campaign::SiliconEvaluator {
                        template: &template,
                        candidates: &parsed,
                        compute_noise,
                        outer_parallel: config.workers > 1,
                    };
                    let progress = campaign::BatchProgress::new();
                    campaign::evaluate_batch(&evaluator, n, config, &progress)
                        .into_iter()
                        .map(|slot| {
                            slot.map(|outcome| {
                                outcome.map(|m| CampaignMetrics {
                                    gain_peak_db: m.gain_peak_db,
                                    gain_dc_db: m.av_dc_db,
                                    bw_hz: m.bw_hz,
                                    ugf_hz: m.ugf_hz,
                                    irn_uv: m.irn_uv,
                                    orn_v: m.orn_v,
                                    latch_dv: m.latch_dv,
                                    dc_op: m.dc_op,
                                    terminal_currents: m.terminal_currents,
                                    dc_iterations: m.dc_iterations,
                                    dc_from_seed: m.dc_from_seed,
                                    ich: m.ich,
                                })
                            })
                        })
                        .collect()
                })
            }
        };

        campaign_results_to_py(py, results)
    }
}
