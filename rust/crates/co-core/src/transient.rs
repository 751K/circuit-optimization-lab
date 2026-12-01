//! The circuit description the transient engine solves: passive and
//! controlled-source elements, waveforms and the integration history of the
//! linear capacitors, and the MNA stamps of those linear elements. Devices and
//! the Newton drivers live in `transient_engine`.

use crate::{
    CoreError,
    mna::{DenseSystem, Term},
};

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
    /// truncation-error budget. [`Problem::with_internal_unknowns`] puts every
    /// device-internal unknown here, for any device family.
    ///
    /// The controller still sees what those unknowns integrate: the estimator
    /// injects the BDF3 charge defect on every device row that carries charge
    /// -- internal ones included (a Verilog-A device's `ddt(V)` rows) -- and
    /// projects it through the Jacobian, so an internal state's error is held
    /// to the budget of every circuit node it reaches. Only the projected
    /// error *read off* the internal unknowns is left out. Those are algebraic:
    /// the `ddt(V)` flows jump at every slope discontinuity of their argument
    /// however small the step, and resistive internal nodes float on vanishing
    /// currents in an off device.
    ///
    /// Measured on the hard-switched OTFT chopper (2 periods, 225 Hz, 20 us
    /// edges, reltol 1e-4) against a 400k-step fixed Gear2 reference: with the
    /// exclusion, 397 steps and terminal error 2.6e-2 V max / 4.3e-3 V median,
    /// the internal `d1 s1 gate1` errors no larger than the terminals'.
    /// Budgeting `d1 s1 gate1` too took 116655 steps (294x) for 2.5e-2 V max,
    /// and stalled outright at reltol 1e-5 / 1e-6 (the off switches' floating
    /// `d1 s1`); budgeting `gate1` alone doubled the steps and was slightly
    /// *less* accurate. Tightening reltol instead buys accuracy far cheaper
    /// (1e-6: 1655 steps, 1.9e-3 V max). On the AFE step response every
    /// variant gave the same steps (32) and error (~1e-4 V).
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
    /// Per unknown: whether any element of this description (not a device)
    /// stamps its row or column -- a node a resistor, capacitor or source
    /// touches, a source branch, or a controlling branch.
    pub fn element_unknowns(&self) -> Vec<bool> {
        let mut touched = vec![false; self.size];
        let mut mark = |index: Option<usize>| {
            if let Some(i) = index
                && let Some(slot) = touched.get_mut(i)
            {
                *slot = true;
            }
        };
        let term = |value: Term| (value.kind == 0).then_some(value.reference);
        for r in &self.resistors {
            for i in [term(r.a), term(r.b), r.ai, r.bi] {
                mark(i);
            }
        }
        for c in &self.capacitors {
            for i in [term(c.a), term(c.b), c.ai, c.bi] {
                mark(i);
            }
        }
        for c in &self.current_sources {
            mark(c.pi);
            mark(c.qi);
        }
        for c in &self.dynamic_current_sources {
            mark(c.pi);
            mark(c.qi);
        }
        for g in &self.vccs {
            for i in [g.pi, g.qi, term(g.cp), term(g.cn), g.cpi, g.cni] {
                mark(i);
            }
        }
        for v in &self.voltage_sources {
            for i in [term(v.a), term(v.b), v.pi, v.qi, Some(v.branch)] {
                mark(i);
            }
        }
        for e in &self.vcvs {
            for i in [
                term(e.a),
                term(e.b),
                term(e.cp),
                term(e.cn),
                e.pi,
                e.qi,
                e.cpi,
                e.cni,
                Some(e.branch),
            ] {
                mark(i);
            }
        }
        for f in &self.cccs {
            for i in [f.pi, f.qi, Some(f.control_branch)] {
                mark(i);
            }
        }
        for h in &self.ccvs {
            for i in [
                term(h.a),
                term(h.b),
                h.pi,
                h.qi,
                Some(h.branch),
                Some(h.control_branch),
            ] {
                mark(i);
            }
        }
        touched
    }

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
    /// them, move up by `extra`; the inserted unknowns join `lte_excluded`
    /// (see there); nothing else changes.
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
        out.lte_excluded
            .extend(self.node_count..self.node_count + extra);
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

/// The capacitor history at `state` (inputs at the same time), or `None` when
/// an input column is missing.
pub(crate) fn history_for(
    circuit: &Problem,
    state: &[f64],
    inputs: &[f64],
) -> Option<HistoryTerms> {
    let mut history = HistoryTerms::new(circuit);
    if fill_history_terms(circuit, state, inputs, &mut history) {
        Some(history)
    } else {
        None
    }
}

/// Stamp every linear element of `circuit` -- resistors, capacitors (through
/// the integration `coefficients` and two history levels), independent and
/// controlled sources, and `gmin` on every node -- into `system` at `state`.
/// Returns `false` when a terminal or input column cannot be resolved.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stamp_linear_elements(
    circuit: &Problem,
    state: &[f64],
    input_now: &[f64],
    coefficients: [f64; 3],
    history: &HistoryTerms,
    history2: &HistoryTerms,
    gmin: f64,
    system: &mut DenseSystem,
) -> bool {
    for resistor in &circuit.resistors {
        let Some(va) = resistor.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vb) = resistor.b.resolve(state, input_now) else {
            return false;
        };
        let current = resistor.conductance * (va - vb);
        if let Some(row) = resistor.ai {
            system.add_residual(row, current);
            system.add_jacobian(row, row, resistor.conductance);
            if let Some(column) = resistor.bi {
                system.add_jacobian(row, column, -resistor.conductance);
            }
        }
        if let Some(row) = resistor.bi {
            system.add_residual(row, -current);
            system.add_jacobian(row, row, resistor.conductance);
            if let Some(column) = resistor.ai {
                system.add_jacobian(row, column, -resistor.conductance);
            }
        }
    }

    for (position, capacitor) in circuit.capacitors.iter().enumerate() {
        let Some(va) = capacitor.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vb) = capacitor.b.resolve(state, input_now) else {
            return false;
        };
        let current = capacitor.capacitance
            * (coefficients[0] * (va - vb)
                + coefficients[1] * history.capacitor_dv[position]
                + coefficients[2] * history2.capacitor_dv[position]);
        let admittance = capacitor.capacitance * coefficients[0];
        if let Some(row) = capacitor.ai {
            system.add_residual(row, current);
            system.add_jacobian(row, row, admittance);
            if let Some(column) = capacitor.bi {
                system.add_jacobian(row, column, -admittance);
            }
        }
        if let Some(row) = capacitor.bi {
            system.add_residual(row, -current);
            system.add_jacobian(row, row, admittance);
            if let Some(column) = capacitor.ai {
                system.add_jacobian(row, column, -admittance);
            }
        }
    }

    for source in &circuit.current_sources {
        if let Some(row) = source.pi {
            system.add_residual(row, source.value);
        }
        if let Some(row) = source.qi {
            system.add_residual(row, -source.value);
        }
    }
    for source in &circuit.dynamic_current_sources {
        let Some(&current) = input_now.get(source.input_index) else {
            return false;
        };
        if let Some(row) = source.pi {
            system.add_residual(row, current);
        }
        if let Some(row) = source.qi {
            system.add_residual(row, -current);
        }
    }

    for source in &circuit.voltage_sources {
        let branch_current = state[source.branch];
        let emf = match source.input_index {
            Some(index) => match input_now.get(index) {
                Some(value) => *value,
                None => return false,
            },
            None => source.emf,
        };
        let mut vp = 0.0;
        let mut vq = 0.0;
        if let Some(row) = source.pi {
            vp = state[row];
            system.add_residual(row, branch_current);
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            vq = state[row];
            system.add_residual(row, -branch_current);
            system.add_jacobian(row, source.branch, -1.0);
        }
        system.residual[source.branch] += vp - vq - emf;
        system.note_row_scale(source.branch, vp.abs().max(vq.abs()).max(emf.abs()));
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
    }

    for source in &circuit.vccs {
        let Some(vcp) = source.cp.resolve(state, input_now) else {
            return false;
        };
        let Some(vcn) = source.cn.resolve(state, input_now) else {
            return false;
        };
        let current = source.gm * (vcp - vcn);
        if let Some(row) = source.pi {
            system.add_residual(row, -current);
            if let Some(column) = source.cpi {
                system.add_jacobian(row, column, -source.gm);
            }
            if let Some(column) = source.cni {
                system.add_jacobian(row, column, source.gm);
            }
        }
        if let Some(row) = source.qi {
            system.add_residual(row, current);
            if let Some(column) = source.cpi {
                system.add_jacobian(row, column, source.gm);
            }
            if let Some(column) = source.cni {
                system.add_jacobian(row, column, -source.gm);
            }
        }
    }

    for source in &circuit.vcvs {
        let branch_current = state[source.branch];
        if let Some(row) = source.pi {
            system.add_residual(row, branch_current);
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            system.add_residual(row, -branch_current);
            system.add_jacobian(row, source.branch, -1.0);
        }
        let Some(vp) = source.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vq) = source.b.resolve(state, input_now) else {
            return false;
        };
        let Some(vcp) = source.cp.resolve(state, input_now) else {
            return false;
        };
        let Some(vcn) = source.cn.resolve(state, input_now) else {
            return false;
        };
        system.residual[source.branch] += vp - vq - source.mu * (vcp - vcn);
        system.note_row_scale(
            source.branch,
            vp.abs().max(vq.abs()).max((source.mu * (vcp - vcn)).abs()),
        );
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
        if let Some(column) = source.cpi {
            system.add_jacobian(source.branch, column, -source.mu);
        }
        if let Some(column) = source.cni {
            system.add_jacobian(source.branch, column, source.mu);
        }
    }

    for source in &circuit.cccs {
        let current = source.beta * state[source.control_branch];
        if let Some(row) = source.pi {
            system.add_residual(row, -current);
            system.add_jacobian(row, source.control_branch, -source.beta);
        }
        if let Some(row) = source.qi {
            system.add_residual(row, current);
            system.add_jacobian(row, source.control_branch, source.beta);
        }
    }

    for source in &circuit.ccvs {
        let branch_current = state[source.branch];
        if let Some(row) = source.pi {
            system.add_residual(row, branch_current);
            system.add_jacobian(row, source.branch, 1.0);
        }
        if let Some(row) = source.qi {
            system.add_residual(row, -branch_current);
            system.add_jacobian(row, source.branch, -1.0);
        }
        let Some(vp) = source.a.resolve(state, input_now) else {
            return false;
        };
        let Some(vq) = source.b.resolve(state, input_now) else {
            return false;
        };
        system.residual[source.branch] += vp - vq - source.gamma * state[source.control_branch];
        system.note_row_scale(
            source.branch,
            vp.abs()
                .max(vq.abs())
                .max((source.gamma * state[source.control_branch]).abs()),
        );
        if let Some(column) = source.pi {
            system.add_jacobian(source.branch, column, 1.0);
        }
        if let Some(column) = source.qi {
            system.add_jacobian(source.branch, column, -1.0);
        }
        system.add_jacobian(source.branch, source.control_branch, -source.gamma);
    }

    for (row, voltage) in state.iter().copied().take(circuit.node_count).enumerate() {
        system.add_residual(row, gmin * voltage);
        system.add_jacobian(row, row, gmin);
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
        assert_eq!(grown.lte_excluded, vec![2, 3, 4, 5, 6]);
        // Node rows and node terms stay put; the branch moves up by 5.
        assert_eq!(grown.resistors[0].bi, Some(1));
        assert_eq!(grown.voltage_sources[0].branch, 7);
        assert_eq!(grown.cccs[0].control_branch, 7);
    }
}
