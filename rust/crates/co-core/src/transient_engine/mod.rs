//! The device transient engine: DC operating point (Newton and homotopy),
//! fixed-grid and adaptive transient Newton for circuits of `N`-node
//! compact-model devices (native BSIM4, the Verilog-A OTFT) driven through
//! [`Evaluator`]. The linear elements it stamps are described in
//! [`crate::transient`].

use crate::integrator;
use crate::step_control::{Predictor, StepController};
use crate::stimulus;
use crate::transient::{
    HistoryTerms, Problem as CircuitProblem, Waveforms, fill_history_terms, history_for,
    stamp_linear_elements,
};
/// Diagonal-preference threshold for sparse pivoting.
///
/// 1.0 is strict partial pivoting. Accepting the diagonal when it is within a
/// tenth of the best candidate keeps an MNA factorisation close to its
/// fill-reducing ordering, which is where the speedup lives; conductance
/// matrices are diagonally dominant enough that this costs no accuracy in
/// practice, and a failed factorisation is reported rather than papered over.
const DC_PIVOT_TOLERANCE: f64 = 0.1;

use crate::{
    CoreError,
    linalg::{LinearSystem, PrivateGroup},
    mna::Term,
};

/// The unknowns each device owns alone -- no other device lists them and no
/// circuit element stamps them (a compact model's internal nodes and flow
/// variables) -- grouped per device with the device's other unknowns, for
/// [`LinearSystem::set_private_groups`].
pub fn private_groups<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
) -> Vec<PrivateGroup> {
    let size = circuit.size;
    let unknowns = |device: &Device<N>| {
        let mut list: Vec<usize> = device
            .terms
            .iter()
            .filter(|t| t.kind == 0)
            .map(|t| t.reference)
            .chain(device.rows.iter().flatten().copied())
            .filter(|&i| i < size)
            .collect();
        list.sort_unstable();
        list.dedup();
        list
    };
    let touched = circuit.element_unknowns();
    let mut owners = vec![0usize; size];
    let lists: Vec<Vec<usize>> = devices.iter().map(unknowns).collect();
    for list in &lists {
        for &i in list {
            owners[i] += 1;
        }
    }
    lists
        .into_iter()
        .filter_map(|list| {
            let (private, ports): (Vec<usize>, Vec<usize>) = list
                .into_iter()
                .partition(|&i| owners[i] == 1 && !touched[i]);
            (!private.is_empty()).then_some(PrivateGroup { private, ports })
        })
        .collect()
}

/// A Newton system for `circuit`, condensing the devices' private unknowns.
fn newton_system<const N: usize>(circuit: &CircuitProblem, devices: &[Device<N>]) -> LinearSystem {
    let mut system = LinearSystem::new_auto(circuit.size);
    system.set_private_groups(private_groups(circuit, devices));
    system
}

#[derive(Clone, Copy, Debug)]
pub struct Device<const N: usize> {
    pub terms: [Term; N],
    pub rows: [Option<usize>; N],
    pub evaluator_index: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Evaluation<const N: usize> {
    pub currents: [f64; N],
    pub conductance: [[f64; N]; N],
    pub charges: [f64; N],
    pub capacitance: [[f64; N]; N],
}

impl<const N: usize> Default for Evaluation<N> {
    fn default() -> Self {
        Self {
            currents: [0.0; N],
            conductance: [[0.0; N]; N],
            charges: [0.0; N],
            capacitance: [[0.0; N]; N],
        }
    }
}

pub trait Evaluator<const N: usize> {
    fn evaluate(&mut self, index: usize, terminals: [f64; N]) -> Option<Evaluation<N>>;

    fn evaluate_batch(
        &mut self,
        indices: &[usize],
        terminals: &[[f64; N]],
        evaluations: &mut [Evaluation<N>],
    ) -> BatchStatus {
        if indices.len() != terminals.len() || indices.len() != evaluations.len() {
            return BatchStatus::default();
        }
        let mut attempted = 0;
        for ((&index, &terminal), output) in indices.iter().zip(terminals).zip(evaluations) {
            attempted += 1;
            let Some(evaluation) = self.evaluate(index, terminal) else {
                return BatchStatus {
                    completed: false,
                    attempted,
                };
            };
            *output = evaluation;
        }
        BatchStatus {
            completed: true,
            attempted,
        }
    }

    /// DC-Newton variant used inside `solve_dc`, which consumes only the currents
    /// and conductance. A small-signal device backend may skip capacitance/charge
    /// extraction here (D6 acLoad-skip) — the returned `charges`/`capacitance` are
    /// then unspecified and must not be read. The default runs the full
    /// `evaluate`, so implementors that do not override this are unaffected.
    fn evaluate_dc(&mut self, index: usize, terminals: [f64; N]) -> Option<Evaluation<N>> {
        self.evaluate(index, terminals)
    }

    /// Which of the device's `N` unknowns are flows (amperes) rather than
    /// potentials (volts): a Verilog-A `ddt` variable carried as an implicit
    /// unknown, say. Convergence tolerances follow it. The default is all
    /// potentials, which every terminal is.
    fn flow_slots(&self) -> [bool; N] {
        [false; N]
    }

    /// Drain-source channel noise `[white, flicker]` (A^2/Hz, the `[0, 0]`
    /// terminal entry) at `frequency_hz`, for the device last evaluated at
    /// `terminals`. Backends without a noise model return `None`.
    fn noise_ds(
        &mut self,
        _index: usize,
        _terminals: [f64; N],
        _frequency_hz: f64,
    ) -> Option<[f64; 2]> {
        None
    }

    /// The channel's `[vds, vdsat]` (V, signed in the device's own polarity)
    /// at `terminals`, for an operating-region report: the device is
    /// saturated when `|vds| >= |vdsat|`. Backends that define no saturation
    /// voltage return `None`.
    fn saturation(&mut self, _index: usize, _terminals: [f64; N]) -> Option<[f64; 2]> {
        None
    }
}

pub use crate::recording::{
    DeviceHistory, Linearization, LinearizationSpec, PackedStack, RecordEnv, RecordSpec, Recorder,
    Recording, Sample, Tap, TerminalSinks,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct BatchStatus {
    pub completed: bool,
    pub attempted: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub gear2: bool,
    pub max_iterations: usize,
    pub voltage_tolerance: f64,
    pub step_limit: f64,
    pub gmin: f64,
    pub profile: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub newton_iterations: usize,
    pub device_evaluations: usize,
    pub device_batches: usize,
    pub gear2_predictor_steps: usize,
    pub lte_estimates: usize,
    pub lte_linear_solves: usize,
    pub lte_rejections: usize,
    pub newton_rejections: usize,
    pub failed_steps: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Result {
    pub completed: bool,
    pub states: Vec<Vec<f64>>,
    pub failures: usize,
    pub first_failure: Option<usize>,
    pub profile: Profile,
}

pub fn validate_fixed_grid_input<const N: usize>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    initial: &[f64],
    times: &[f64],
    inputs: Waveforms<'_>,
) -> std::result::Result<(), CoreError> {
    let topology_valid = circuit.validate()
        && devices.iter().all(|device| {
            device
                .terms
                .iter()
                .all(|term| term.is_valid(circuit.node_count, true))
                && device
                    .rows
                    .iter()
                    .flatten()
                    .all(|row| *row < circuit.node_count)
        });
    if !topology_valid {
        return Err(CoreError::InvalidTopology {
            analysis: "device transient topology",
        });
    }
    let input_valid = times.len() >= 2
        && initial.len() == circuit.size
        && inputs.columns() == times.len()
        && initial.iter().all(|value| value.is_finite())
        && times.iter().all(|value| value.is_finite())
        && times.windows(2).all(|window| window[1] > window[0]);
    input_valid.then_some(()).ok_or(CoreError::InvalidInput {
        analysis: "device transient",
        detail: "state, time, or input dimensions are invalid",
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_devices<const N: usize, E: Evaluator<N>>(
    evaluator: &mut E,
    devices: &[Device<N>],
    evaluator_indices: &[usize],
    state: &[f64],
    inputs: &[f64],
    terminals: &mut [[f64; N]],
    evaluations: &mut [Evaluation<N>],
    profile: &mut Profile,
    profile_enabled: bool,
) -> bool {
    if devices.len() != evaluator_indices.len()
        || devices.len() != terminals.len()
        || devices.len() != evaluations.len()
    {
        return false;
    }
    for (device, terminal_values) in devices.iter().zip(terminals.iter_mut()) {
        for (position, term) in device.terms.into_iter().enumerate() {
            let Some(value) = term.resolve(state, inputs) else {
                return false;
            };
            terminal_values[position] = value;
        }
    }
    let status = evaluator.evaluate_batch(evaluator_indices, terminals, evaluations);
    if profile_enabled {
        profile.device_batches += 1;
        profile.device_evaluations += status.attempted;
    }
    status.completed
}

/// Per unknown, whether it is a flow (see [`DcOptions`]): every branch
/// current, plus each device unknown its evaluator declares a flow. The DC
/// test holds flows to `iabstol`; the transient Newton test and step limit,
/// which budget potentials in volts, leave them out -- as they always left out
/// branch currents. A device flow such as a `ddt` variable is fixed by the
/// potentials through its own linear row, and its magnitude is whatever unit
/// the model writes it in, so a volt tolerance on it would make convergence
/// depend on that unit.
fn unknown_is_flow<const N: usize, E: Evaluator<N>>(
    circuit: &CircuitProblem,
    devices: &[Device<N>],
    evaluator: &E,
) -> Vec<bool> {
    let mut flow: Vec<bool> = (0..circuit.size)
        .map(|index| index >= circuit.node_count)
        .collect();
    let slots = evaluator.flow_slots();
    for device in devices {
        for (slot, &is_flow) in slots.iter().enumerate() {
            let term = device.terms[slot];
            if is_flow
                && term.kind == 0
                && let Some(entry) = flow.get_mut(term.reference)
            {
                *entry = true;
            }
        }
    }
    flow
}

mod adaptive;
mod dc;
mod fixed_grid;
mod settle;

pub use adaptive::*;
pub use dc::*;
pub use fixed_grid::*;
pub use settle::*;

#[cfg(test)]
mod tests;
