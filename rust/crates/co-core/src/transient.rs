//! The circuit description the transient engine solves: passive and
//! controlled-source elements, waveforms and the integration history of the
//! linear capacitors. Devices live in `bsim_transient`.

use crate::{CoreError, mna::Term};

#[derive(Clone, Debug)]
pub struct Resistor {
    pub a: Term,
    pub b: Term,
    pub ai: Option<usize>,
    pub bi: Option<usize>,
    pub conductance: f64,
}

#[derive(Clone, Debug)]
pub struct Capacitor {
    pub a: Term,
    pub b: Term,
    pub ai: Option<usize>,
    pub bi: Option<usize>,
    pub capacitance: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CurrentSource {
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub value: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct DynamicCurrentSource {
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub input_index: usize,
}

#[derive(Clone, Debug)]
pub struct Vccs {
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub cp: Term,
    pub cn: Term,
    pub cpi: Option<usize>,
    pub cni: Option<usize>,
    pub gm: f64,
}

#[derive(Clone, Debug)]
pub struct VoltageSource {
    pub a: Term,
    pub b: Term,
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub branch: usize,
    pub emf: f64,
    pub input_index: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Vcvs {
    pub a: Term,
    pub b: Term,
    pub cp: Term,
    pub cn: Term,
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub cpi: Option<usize>,
    pub cni: Option<usize>,
    pub branch: usize,
    pub mu: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Cccs {
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub control_branch: usize,
    pub beta: f64,
}

#[derive(Clone, Debug)]
pub struct Ccvs {
    pub a: Term,
    pub b: Term,
    pub pi: Option<usize>,
    pub qi: Option<usize>,
    pub branch: usize,
    pub control_branch: usize,
    pub gamma: f64,
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub node_count: usize,
    pub size: usize,
    pub resistors: Vec<Resistor>,
    pub capacitors: Vec<Capacitor>,
    pub current_sources: Vec<CurrentSource>,
    pub dynamic_current_sources: Vec<DynamicCurrentSource>,
    pub vccs: Vec<Vccs>,
    pub voltage_sources: Vec<VoltageSource>,
    pub vcvs: Vec<Vcvs>,
    pub cccs: Vec<Cccs>,
    pub ccvs: Vec<Ccvs>,
    /// Sorted node unknowns the adaptive step controller does not hold to a
    /// truncation-error budget: device-internal algebraic unknowns -- a
    /// Verilog-A device's `ddt(V)` variables, which jump at every slope
    /// discontinuity of their argument however small the step, and resistive
    /// internal nodes, which float on vanishing currents in an off device.
    pub lte_excluded: Vec<usize>,
}

/// Borrowed row-major waveform matrix (`rows` inputs by `columns` samples).
#[derive(Clone, Copy, Debug)]
pub struct Waveforms<'a> {
    data: &'a [f64],
    rows: usize,
    columns: usize,
}

impl<'a> Waveforms<'a> {
    pub fn new(data: &'a [f64], rows: usize, columns: usize) -> Option<Self> {
        (rows.checked_mul(columns)? == data.len()).then_some(Self {
            data,
            rows,
            columns,
        })
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn columns(self) -> usize {
        self.columns
    }

    pub fn row(self, index: usize) -> Option<&'a [f64]> {
        if index >= self.rows {
            return None;
        }
        let start = index * self.columns;
        Some(&self.data[start..start + self.columns])
    }

    pub fn sample(self, index: usize) -> Option<Vec<f64>> {
        (index < self.columns).then(|| {
            (0..self.rows)
                .map(|row| self.data[row * self.columns + index])
                .collect()
        })
    }

    /// Fill a reusable sample buffer without allocating.
    pub fn sample_into(self, index: usize, output: &mut Vec<f64>) -> bool {
        if index >= self.columns {
            return false;
        }
        output.resize(self.rows, 0.0);
        for (row, value) in output.iter_mut().enumerate() {
            *value = self.data[row * self.columns + index];
        }
        true
    }
}

impl Problem {
    pub fn validate(&self) -> bool {
        let row = |index: Option<usize>| index.is_none_or(|value| value < self.node_count);
        let term = |value: Term| value.is_valid(self.node_count, true);
        let branch = |index: usize| index >= self.node_count && index < self.size;

        self.node_count <= self.size
            && self.lte_excluded.windows(2).all(|pair| pair[0] < pair[1])
            && self
                .lte_excluded
                .iter()
                .all(|&index| index < self.node_count)
            && self
                .resistors
                .iter()
                .all(|item| term(item.a) && term(item.b) && row(item.ai) && row(item.bi))
            && self
                .capacitors
                .iter()
                .all(|item| term(item.a) && term(item.b) && row(item.ai) && row(item.bi))
            && self
                .current_sources
                .iter()
                .all(|item| row(item.pi) && row(item.qi))
            && self
                .dynamic_current_sources
                .iter()
                .all(|item| row(item.pi) && row(item.qi))
            && self.vccs.iter().all(|item| {
                term(item.cp)
                    && term(item.cn)
                    && row(item.pi)
                    && row(item.qi)
                    && row(item.cpi)
                    && row(item.cni)
            })
            && self.voltage_sources.iter().all(|source| {
                term(source.a)
                    && term(source.b)
                    && row(source.pi)
                    && row(source.qi)
                    && branch(source.branch)
            })
            && self.vcvs.iter().all(|source| {
                term(source.a)
                    && term(source.b)
                    && term(source.cp)
                    && term(source.cn)
                    && row(source.pi)
                    && row(source.qi)
                    && row(source.cpi)
                    && row(source.cni)
                    && branch(source.branch)
            })
            && self.ccvs.iter().all(|source| {
                term(source.a)
                    && term(source.b)
                    && row(source.pi)
                    && row(source.qi)
                    && branch(source.branch)
                    && branch(source.control_branch)
            })
            && self
                .cccs
                .iter()
                .all(|source| row(source.pi) && row(source.qi) && branch(source.control_branch))
    }

    /// The same circuit with `extra` node unknowns inserted after the existing
    /// nodes (indices `node_count..node_count + extra`), for device-internal
    /// nodes and implicit equations. Branch unknowns, and every reference to
    /// them, move up by `extra`; nothing else changes.
    pub fn with_internal_unknowns(&self, extra: usize) -> Self {
        let first_branch = self.node_count;
        let shift = |index: usize| {
            if index >= first_branch {
                index + extra
            } else {
                index
            }
        };
        let term = |value: Term| {
            if value.kind == 0 {
                Term {
                    reference: shift(value.reference),
                    ..value
                }
            } else {
                value
            }
        };
        let mut out = self.clone();
        out.node_count += extra;
        out.size += extra;
        for item in &mut out.resistors {
            item.a = term(item.a);
            item.b = term(item.b);
        }
        for item in &mut out.capacitors {
            item.a = term(item.a);
            item.b = term(item.b);
        }
        for item in &mut out.vccs {
            item.cp = term(item.cp);
            item.cn = term(item.cn);
        }
        for item in &mut out.voltage_sources {
            item.a = term(item.a);
            item.b = term(item.b);
            item.branch = shift(item.branch);
        }
        for item in &mut out.vcvs {
            item.a = term(item.a);
            item.b = term(item.b);
            item.cp = term(item.cp);
            item.cn = term(item.cn);
            item.branch = shift(item.branch);
        }
        for item in &mut out.cccs {
            item.control_branch = shift(item.control_branch);
        }
        for item in &mut out.ccvs {
            item.a = term(item.a);
            item.b = term(item.b);
            item.branch = shift(item.branch);
            item.control_branch = shift(item.control_branch);
        }
        out
    }

    pub fn try_validate(&self) -> Result<(), CoreError> {
        self.validate()
            .then_some(())
            .ok_or(CoreError::InvalidTopology {
                analysis: "OTFT transient topology",
            })
    }
}

#[derive(Clone, Debug)]
pub struct HistoryTerms {
    pub capacitor_dv: Vec<f64>,
}

impl HistoryTerms {
    pub fn new(problem: &Problem) -> Self {
        Self {
            capacitor_dv: vec![0.0; problem.capacitors.len()],
        }
    }
}

/// Record every linear capacitor's voltage at `state` for the integrator.
pub fn fill_history_terms(
    problem: &Problem,
    state: &[f64],
    inputs: &[f64],
    history: &mut HistoryTerms,
) -> bool {
    if state.len() != problem.size || history.capacitor_dv.len() != problem.capacitors.len() {
        return false;
    }
    for (position, capacitor) in problem.capacitors.iter().enumerate() {
        let Some(va) = capacitor.a.resolve(state, inputs) else {
            return false;
        };
        let Some(vb) = capacitor.b.resolve(state, inputs) else {
            return false;
        };
        history.capacitor_dv[position] = va - vb;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(reference: usize) -> Term {
        Term {
            kind: 0,
            reference,
            value: 0.0,
        }
    }

    #[test]
    fn internal_unknowns_go_between_nodes_and_branches() {
        let rail = Term {
            kind: 2,
            reference: 0,
            value: 0.0,
        };
        let problem = Problem {
            node_count: 2,
            size: 3,
            resistors: vec![Resistor {
                a: node(0),
                b: node(1),
                ai: Some(0),
                bi: Some(1),
                conductance: 1.0,
            }],
            capacitors: Vec::new(),
            current_sources: Vec::new(),
            dynamic_current_sources: Vec::new(),
            vccs: Vec::new(),
            voltage_sources: vec![VoltageSource {
                a: node(0),
                b: rail,
                pi: Some(0),
                qi: None,
                branch: 2,
                emf: 1.0,
                input_index: None,
            }],
            vcvs: Vec::new(),
            cccs: vec![Cccs {
                pi: Some(1),
                qi: None,
                control_branch: 2,
                beta: 2.0,
            }],
            ccvs: Vec::new(),
            lte_excluded: Vec::new(),
        };
        assert!(problem.validate());
        let grown = problem.with_internal_unknowns(5);
        assert!(grown.validate());
        assert_eq!((grown.node_count, grown.size), (7, 8));
        // Node rows and node terms stay put; the branch moves up by 5.
        assert_eq!(grown.resistors[0].bi, Some(1));
        assert_eq!(grown.voltage_sources[0].branch, 7);
        assert_eq!(grown.cccs[0].control_branch, 7);
    }
}
