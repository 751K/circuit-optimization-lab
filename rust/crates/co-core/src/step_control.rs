//! The transient engine's shared step components.
//!
//! * [`Predictor`] chooses where Newton *starts* each step: a linear (and, with
//!   enough accepted history, quadratic) extrapolation of accepted state, gated
//!   off across visible input edges and extreme step growth. Every driver seeds
//!   Newton through it — the fixed-grid solve (and the SAR conversion loop that
//!   resumes it), and the adaptive Gear2 solve.
//! * [`StepController`] owns the adaptive accept/reject decision: the local
//!   error normalization, rejection bookkeeping, the PI memory of the previous
//!   accepted error, and the next trial step. Step-size *formulas* stay in
//!   [`crate::integrator`]; window and breakpoint arithmetic in
//!   [`StepPlanner`].
//!
//! Neither component knows about devices or the Newton system; the drivers in
//! [`crate::transient_engine`] compose them with the shared Newton step.
//! Every expression here keeps the operation order the golden results froze
//! on.

use std::cmp::Ordering;

use crate::integrator::{
    self, ADAPTIVE_ACCEPT_WRMS, ADAPTIVE_ERR_FLOOR, ADAPTIVE_SCALE_FLOOR, StepPlanner,
};
use crate::transient_engine::Profile;

/// Whether Newton gets an extrapolated seed.
///
/// The seed is an extrapolation of accepted state; it has nothing to do with
/// which BDF row the corrector uses, and a bad seed costs iterations rather
/// than accuracy. The environment variable keeps its historical spelling
/// because it is documented and user-facing.
fn newton_seed_predictor_enabled() -> bool {
    std::env::var("CIRCUITOPT_BSIM_GEAR2_PREDICTOR")
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off"
            )
        })
        .unwrap_or(true)
}

/// Linear extrapolation of two accepted states into `state`.
///
/// A visible input-slope discontinuity disables prediction for the edge and the
/// following sample. This avoids carrying a pre-edge state slope across clock
/// or DAC-code transitions while retaining the predictor on smooth waveforms.
#[allow(clippy::too_many_arguments)]
fn linear_seed(
    state: &mut [f64],
    previous: &[f64],
    previous2: &[f64],
    input_now: &[f64],
    input_previous: &[f64],
    input_previous2: &[f64],
    h: f64,
    h_previous: f64,
) -> bool {
    if state.len() != previous.len()
        || state.len() != previous2.len()
        || input_now.len() != input_previous.len()
        || input_now.len() != input_previous2.len()
        || !h.is_finite()
        || !h_previous.is_finite()
        || h <= 0.0
        || h_previous <= 0.0
    {
        return false;
    }
    let ratio = h / h_previous;
    if !ratio.is_finite() || ratio > integrator::PREDICTOR_MAX_STEP_RATIO {
        return false;
    }
    for ((&now, &previous_input), &previous2_input) in
        input_now.iter().zip(input_previous).zip(input_previous2)
    {
        let actual_delta = now - previous_input;
        let predicted_delta = ratio * (previous_input - previous2_input);
        let curvature = (actual_delta - predicted_delta).abs();
        let activity = actual_delta.abs() + predicted_delta.abs();
        if !curvature.is_finite()
            || curvature > integrator::PREDICTOR_INPUT_CURVATURE * activity.max(1e-12)
        {
            return false;
        }
    }
    for ((output, &previous_value), &previous2_value) in
        state.iter_mut().zip(previous).zip(previous2)
    {
        *output = previous_value + ratio * (previous_value - previous2_value);
        if !output.is_finite() {
            state.copy_from_slice(previous);
            return false;
        }
    }
    true
}

/// Upgrade [`linear_seed`] to a variable-step quadratic extrapolation when
/// three accepted states are available.
///
/// The linear seed performs all dimension, step-ratio, and input-edge guards
/// first. Missing or ill-conditioned older history simply keeps that
/// already-valid linear seed.
#[allow(clippy::too_many_arguments)]
fn quadratic_seed(
    state: &mut [f64],
    previous: &[f64],
    previous2: &[f64],
    previous3: &[f64],
    input_now: &[f64],
    input_previous: &[f64],
    input_previous2: &[f64],
    h: f64,
    h_previous: f64,
    h_previous2: f64,
) -> bool {
    if !linear_seed(
        state,
        previous,
        previous2,
        input_now,
        input_previous,
        input_previous2,
        h,
        h_previous,
    ) {
        return false;
    }
    if previous3.len() != previous.len()
        || !h_previous2.is_finite()
        || h_previous2 <= 0.0
        || h_previous / h_previous2 > integrator::PREDICTOR_MAX_STEP_RATIO
    {
        return true;
    }

    let span = h_previous + h_previous2;
    let c0 = (h + h_previous) * (h + span) / (h_previous * span);
    let c1 = -h * (h + span) / (h_previous * h_previous2);
    let c2 = h * (h + h_previous) / (h_previous2 * span);
    if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() {
        return true;
    }
    for (((output, &value0), &value1), &value2) in
        state.iter_mut().zip(previous).zip(previous2).zip(previous3)
    {
        let predicted = c0 * value0 + c1 * value1 + c2 * value2;
        if !predicted.is_finite() {
            return linear_seed(
                state,
                previous,
                previous2,
                input_now,
                input_previous,
                input_previous2,
                h,
                h_previous,
            );
        }
        *output = predicted;
    }
    true
}

/// The Newton-seed predictor every transient driver shares.
///
/// This is a *predictor* only: it chooses where Newton starts, never how the
/// step is discretized (the integration row comes from [`crate::integrator`]).
///
/// It owns the accepted history *behind* the driver's current sample — the two
/// older states and the older input vector — and the
/// `CIRCUITOPT_BSIM_GEAR2_PREDICTOR` gate. A driver that keeps its whole
/// trajectory anyway (the fixed grid, whose states array must survive a SAR
/// stop/rewrite/resume unchanged) hands that history in through
/// [`Predictor::seed_linear`] instead of copying it here.
#[derive(Clone, Debug)]
pub struct Predictor {
    enabled: bool,
    /// Accepted state one sample before the driver's current state.
    previous: Vec<f64>,
    /// Accepted state two samples before the driver's current state.
    previous2: Vec<f64>,
    /// Input vector one sample before the driver's current inputs.
    input_previous: Vec<f64>,
}

impl Predictor {
    /// A predictor that seeds when the driver asks for one (`active`) and the
    /// environment does not veto it. The environment is read once, here.
    pub fn new(active: bool) -> Self {
        Self {
            enabled: active && newton_seed_predictor_enabled(),
            previous: Vec::new(),
            previous2: Vec::new(),
            input_previous: Vec::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Linear seed from history the caller supplies. `true` when `state` now
    /// holds an extrapolated seed; on `false` it holds either its input or
    /// `previous`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_linear(
        &self,
        state: &mut [f64],
        previous: &[f64],
        previous2: &[f64],
        input_now: &[f64],
        input_previous: &[f64],
        input_previous2: &[f64],
        h: f64,
        h_previous: f64,
    ) -> bool {
        self.enabled
            && linear_seed(
                state,
                previous,
                previous2,
                input_now,
                input_previous,
                input_previous2,
                h,
                h_previous,
            )
    }

    /// Quadratic (falling back to linear) seed from the owned history behind
    /// `current`. `h_previous2 <= 0` means only two states are usable.
    #[allow(clippy::too_many_arguments)]
    pub fn seed(
        &self,
        state: &mut [f64],
        current: &[f64],
        input_now: &[f64],
        input_current: &[f64],
        h: f64,
        h_previous: f64,
        h_previous2: f64,
    ) -> bool {
        self.enabled
            && quadratic_seed(
                state,
                current,
                &self.previous,
                &self.previous2,
                input_now,
                input_current,
                &self.input_previous,
                h,
                h_previous,
                h_previous2,
            )
    }

    /// Forget all history: every older sample becomes `current`. Used at the
    /// start of a solve and when the integration restarts at a breakpoint.
    pub fn restart(&mut self, current: &[f64], input_current: &[f64]) {
        self.previous.clear();
        self.previous.extend_from_slice(current);
        self.previous2.clear();
        self.previous2.extend_from_slice(current);
        self.input_previous.clear();
        self.input_previous.extend_from_slice(input_current);
    }

    /// Shift the history by one sample. Call with the driver's current sample
    /// *before* the driver replaces it with the newly accepted one.
    pub fn advance(&mut self, current: &[f64], input_current: &[f64]) {
        std::mem::swap(&mut self.previous, &mut self.previous2);
        self.previous.clear();
        self.previous.extend_from_slice(current);
        self.input_previous.clear();
        self.input_previous.extend_from_slice(input_current);
    }
}

/// Weighted RMS of the projected correction over the node unknowns, skipping
/// the sorted `excluded` ones (see `Problem::lte_excluded`).
pub(crate) fn projected_lte_wrms(
    correction: &[f64],
    state: &[f64],
    previous: &[f64],
    node_count: usize,
    excluded: &[usize],
    reltol: f64,
    voltage_abstol: f64,
) -> f64 {
    let node_count = node_count
        .min(correction.len())
        .min(state.len())
        .min(previous.len());
    let mut skip = excluded.iter().copied().peekable();
    let mut sum = 0.0;
    let mut controlled_count = 0usize;
    for index in 0..node_count {
        if skip.next_if_eq(&index).is_some() {
            continue;
        }
        let scale = (reltol * state[index].abs().max(previous[index].abs()) + voltage_abstol)
            .max(ADAPTIVE_SCALE_FLOOR);
        let normalized = correction[index] / scale;
        sum += normalized * normalized;
        controlled_count += 1;
    }
    if controlled_count == 0 {
        return f64::INFINITY;
    }
    (sum / controlled_count as f64).sqrt()
}

/// The adaptive accept/reject state machine.
///
/// It owns the trial step and the step history (`previous_step`,
/// `previous2_step`; `<= 0` encodes "no usable history"), the PI controller's
/// memory, the rejection bookkeeping, and the error normalization. The driver
/// asks it for the next trial ([`next_trial`](Self::next_trial)), solves, hands
/// back the error estimate, and commits or retries as told.
#[derive(Clone, Debug)]
pub struct StepController {
    planner: StepPlanner,
    reltol: f64,
    voltage_abstol: f64,
    max_steps: usize,
    min_step: f64,
    restart_step: f64,
    step: f64,
    previous_step: f64,
    previous2_step: f64,
    previous_accepted_error: Option<f64>,
    follows_rejection: bool,
    accepted_steps: usize,
    rejected_steps: usize,
}

impl StepController {
    /// `initial_step <= 0` picks the planner's startup step for
    /// `source_times`; the result is also the post-restart step.
    pub fn new(
        planner: StepPlanner,
        source_times: &[f64],
        initial_step: f64,
        reltol: f64,
        voltage_abstol: f64,
        max_steps: usize,
    ) -> Self {
        let mut step = if initial_step > 0.0 {
            initial_step
        } else {
            planner.startup_step(source_times, integrator::ADAPTIVE_STARTUP_FRACTION)
        };
        if step <= 0.0 || !step.is_finite() {
            step = planner.span() / 100.0;
        }
        step = step.min(planner.max_step());
        Self {
            min_step: planner.min_step(),
            planner,
            reltol,
            voltage_abstol,
            max_steps,
            restart_step: step,
            step,
            previous_step: -1.0,
            previous2_step: -1.0,
            previous_accepted_error: None,
            follows_rejection: false,
            accepted_steps: 0,
            rejected_steps: 0,
        }
    }

    pub fn planner(&self) -> &StepPlanner {
        &self.planner
    }

    /// Whether the solve has reached the end of its window.
    pub fn is_done(&self, current_time: f64) -> bool {
        self.planner.is_done(current_time)
    }

    /// The next trial step leaving `current_time`, clamped by the planner, or
    /// `None` when the solve is done, out of step budget, or collapsed.
    pub fn next_trial(&mut self, current_time: f64) -> Option<f64> {
        if self.accepted_steps + self.rejected_steps >= self.max_steps
            || self.planner.is_done(current_time)
        {
            return None;
        }
        self.step = self
            .planner
            .propose(current_time, self.step, self.previous_step)?;
        Some(self.step)
    }

    /// The current trial step.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Whether at least one step of BDF history exists since the start or the
    /// last breakpoint restart.
    pub fn has_history(&self) -> bool {
        self.previous_step > 0.0
    }

    pub fn previous_step(&self) -> f64 {
        self.previous_step
    }

    pub fn previous2_step(&self) -> f64 {
        self.previous2_step
    }

    pub fn accepted_steps(&self) -> usize {
        self.accepted_steps
    }

    pub fn rejected_steps(&self) -> usize {
        self.rejected_steps
    }

    /// The scaled integration row for the current trial.
    pub fn coefficients(&self) -> [f64; 3] {
        integrator::gear2_or_be_scaled(self.step, self.previous_step)
    }

    /// BDF3-minus-BDF2 defect weights for the current trial, `None` while the
    /// history is too short to estimate the error.
    pub fn defect_weights(&self, coefficients: [f64; 3]) -> Option<[f64; 4]> {
        integrator::charge_defect_weights(
            self.step,
            self.previous_step,
            self.previous2_step,
            coefficients,
        )
    }

    /// Weighted RMS of a local-error `correction` against the
    /// `reltol * max(|state|, |previous|) + vabstol` weights, over the node
    /// unknowns minus the sorted `excluded` ones.
    pub fn error_norm(
        &self,
        correction: &[f64],
        state: &[f64],
        previous: &[f64],
        node_count: usize,
        excluded: &[usize],
    ) -> f64 {
        projected_lte_wrms(
            correction,
            state,
            previous,
            node_count,
            excluded,
            self.reltol,
            self.voltage_abstol,
        )
    }

    /// Whether a normalized error is within tolerance. Only an error that
    /// compares *greater* than the limit rejects.
    pub fn within_tolerance(error: f64) -> bool {
        error.partial_cmp(&ADAPTIVE_ACCEPT_WRMS) != Some(Ordering::Greater)
    }

    fn record_rejection(&mut self, error: f64, newton_failure: bool) {
        self.rejected_steps += 1;
        self.follows_rejection = true;
        self.step = integrator::rejected_step(self.step, error, newton_failure).max(self.min_step);
    }

    /// Newton did not converge on the trial: shrink and retry.
    pub fn reject_newton(&mut self, profile: &mut Profile, profiling: bool) {
        if profiling {
            profile.newton_rejections += 1;
        }
        self.record_rejection(f64::INFINITY, true);
    }

    /// The error estimate exceeded tolerance: shrink by it and retry.
    pub fn reject_error(&mut self, error: f64, profile: &mut Profile, profiling: bool) {
        if profiling {
            profile.lte_rejections += 1;
        }
        self.record_rejection(error, false);
    }

    /// Commit one accepted trial that landed at `time`. `error` is `None` when
    /// the trial had no estimate (the step is then kept as is). Returns `true`
    /// when `time` is a breakpoint: the history is dropped and the driver must
    /// restart its own history there too.
    pub fn accept(&mut self, time: f64, error: Option<f64>) -> bool {
        self.accepted_steps += 1;
        let hit_critical = self.planner.hit_critical(time);
        if hit_critical {
            self.previous_step = -1.0;
            self.previous2_step = -1.0;
            self.previous_accepted_error = None;
        } else {
            self.previous2_step = self.previous_step;
            self.previous_step = self.step;
        }
        self.step = if hit_critical {
            self.restart_step.min(self.planner.max_step())
        } else if let Some(error) = error {
            let next = integrator::pi_accepted_step(
                self.step,
                error,
                self.previous_accepted_error,
                self.follows_rejection,
            );
            self.previous_accepted_error = Some(error.max(ADAPTIVE_ERR_FLOOR));
            next
        } else {
            self.step
        };
        self.follows_rejection = false;
        hit_critical
    }

    /// Commit the history-free startup trial, accepted as two backward-Euler
    /// half steps of `half` ending at `time` with Richardson error `error`.
    /// Returns `true` at a breakpoint, as [`accept`](Self::accept).
    pub fn accept_startup_pair(&mut self, time: f64, half: f64, error: f64) -> bool {
        self.accepted_steps += 2;
        let hit_critical = self.planner.hit_critical(time);
        if hit_critical {
            self.previous_step = -1.0;
            self.previous2_step = -1.0;
            self.previous_accepted_error = None;
            self.step = self.restart_step.min(self.planner.max_step());
        } else {
            self.previous2_step = half;
            self.previous_step = half;
            let next = integrator::pi_accepted_step(
                half,
                error,
                self.previous_accepted_error,
                self.follows_rejection,
            );
            self.previous_accepted_error = Some(error.max(ADAPTIVE_ERR_FLOOR));
            self.step = next;
        }
        self.follows_rejection = false;
        hit_critical
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn always_on() -> Predictor {
        Predictor {
            enabled: true,
            previous: Vec::new(),
            previous2: Vec::new(),
            input_previous: Vec::new(),
        }
    }

    #[test]
    fn gear2_predictor_extrapolates_variable_step_state() {
        let mut state = [0.0, 0.0];
        assert!(linear_seed(
            &mut state,
            &[2.0, -1.0],
            &[1.0, -0.5],
            &[0.6],
            &[0.4],
            &[0.3],
            2.0,
            1.0,
        ));
        assert_eq!(state, [4.0, -2.0]);
    }

    #[test]
    fn gear2_predictor_rejects_input_edges_and_extreme_step_growth() {
        let previous = [2.0];
        let previous2 = [1.0];
        let mut edge_state = previous;
        assert!(!linear_seed(
            &mut edge_state,
            &previous,
            &previous2,
            &[1.0],
            &[0.0],
            &[0.0],
            1.0,
            1.0,
        ));
        assert_eq!(edge_state, previous);

        let mut growth_state = previous;
        assert!(!linear_seed(
            &mut growth_state,
            &previous,
            &previous2,
            &[],
            &[],
            &[],
            5.0,
            1.0,
        ));
        assert_eq!(growth_state, previous);
    }

    #[test]
    fn adaptive_predictor_uses_quadratic_history_and_linear_fallback() {
        // Samples of x=t^2 at t=2,1,0 extrapolate exactly to x(3)=9.
        let mut quadratic = [0.0];
        assert!(quadratic_seed(
            &mut quadratic,
            &[4.0],
            &[1.0],
            &[0.0],
            &[],
            &[],
            &[],
            1.0,
            1.0,
            1.0,
        ));
        assert_eq!(quadratic, [9.0]);

        // A restart has no third step yet, so retain the valid linear seed.
        let mut fallback = [0.0];
        assert!(quadratic_seed(
            &mut fallback,
            &[4.0],
            &[1.0],
            &[0.0],
            &[],
            &[],
            &[],
            1.0,
            1.0,
            -1.0,
        ));
        assert_eq!(fallback, [7.0]);
    }

    #[test]
    fn predictor_history_shifts_and_restarts() {
        let mut predictor = always_on();
        // Accepted x = t^2 at t = 0, 1, 2 (inputs constant).
        predictor.restart(&[0.0], &[0.5]);
        predictor.advance(&[0.0], &[0.5]);
        predictor.advance(&[1.0], &[0.5]);
        let mut seed = [0.0];
        assert!(predictor.seed(&mut seed, &[4.0], &[0.5], &[0.5], 1.0, 1.0, 1.0));
        assert_eq!(seed, [9.0]);

        // After a restart all history is the current sample: a flat seed.
        predictor.restart(&[4.0], &[0.5]);
        let mut flat = [0.0];
        assert!(predictor.seed(&mut flat, &[4.0], &[0.5], &[0.5], 1.0, 1.0, -1.0));
        assert_eq!(flat, [4.0]);

        let disabled = Predictor {
            enabled: false,
            ..predictor.clone()
        };
        let mut untouched = [-3.0];
        assert!(!disabled.seed(&mut untouched, &[4.0], &[0.5], &[0.5], 1.0, 1.0, 1.0));
        assert!(!disabled.seed_linear(&mut untouched, &[4.0], &[1.0], &[], &[], &[], 1.0, 1.0));
        assert_eq!(untouched, [-3.0]);
    }

    #[test]
    fn projected_lte_excludes_algebraic_branch_currents() {
        let correction = [1e-7, 1.0e-3];
        let state = [0.5, 1.0e-3];
        let previous = [0.5, -1.0e-3];
        let error = projected_lte_wrms(&correction, &state, &previous, 1, &[], 1e-4, 1e-6);

        assert!(error < ADAPTIVE_ACCEPT_WRMS);
    }

    fn controller(critical: Vec<f64>) -> StepController {
        let times = [0.0, 1.0];
        StepController::new(
            StepPlanner::new(&times, critical, 0.0),
            &times,
            0.01,
            1e-3,
            1e-6,
            100,
        )
    }

    #[test]
    fn controller_rejects_shrink_and_block_growth_until_a_clean_step() {
        let mut control = controller(Vec::new());
        let mut profile = Profile::default();
        assert_eq!(control.next_trial(0.0), Some(0.01));
        assert!(!control.has_history());

        control.reject_newton(&mut profile, true);
        assert_eq!(
            control.step(),
            integrator::rejected_step(0.01, f64::INFINITY, true)
        );
        control.reject_error(4.0, &mut profile, true);
        let shrunk = integrator::rejected_step(0.0025, 4.0, false);
        assert_eq!(control.step(), shrunk);
        assert_eq!((profile.newton_rejections, profile.lte_rejections), (1, 1));
        assert_eq!(control.rejected_steps(), 2);

        // A tiny error right after a rejection may not grow the step.
        assert!(!control.accept_startup_pair(shrunk, 0.5 * shrunk, 1e-6));
        assert_eq!(control.step(), 0.5 * shrunk);
        assert_eq!(control.accepted_steps(), 2);
        assert!(control.has_history());
        assert_eq!(control.previous2_step(), 0.5 * shrunk);

        // The next clean step grows by the PI rule, fed the remembered error.
        let trial = control.next_trial(shrunk).unwrap();
        assert!(!control.accept(shrunk + trial, Some(1e-6)));
        assert_eq!(
            control.step(),
            integrator::pi_accepted_step(trial, 1e-6, Some(1e-6), false)
        );
        assert!(control.step() > trial);
    }

    #[test]
    fn controller_restarts_history_on_a_breakpoint_and_honours_the_budget() {
        let mut control = controller(vec![0.012]);
        let first = control.next_trial(0.0).unwrap();
        assert!(!control.accept_startup_pair(first, 0.5 * first, 0.5));
        let second = control.next_trial(first).unwrap();
        // The breakpoint at 0.012 clamps the trial and restarts the history.
        assert_eq!(second, 0.012 - first);
        assert!(control.accept(0.012, None));
        assert!(!control.has_history());
        assert_eq!(control.step(), 0.01);

        let mut tiny = StepController::new(
            StepPlanner::new(&[0.0, 1.0], Vec::new(), 0.0),
            &[0.0, 1.0],
            0.01,
            1e-3,
            1e-6,
            1,
        );
        assert!(tiny.next_trial(0.0).is_some());
        tiny.accept(0.01, None);
        assert_eq!(tiny.next_trial(0.01), None);
    }

    #[test]
    fn only_an_error_above_the_limit_is_out_of_tolerance() {
        assert!(StepController::within_tolerance(ADAPTIVE_ACCEPT_WRMS));
        assert!(StepController::within_tolerance(0.0));
        assert!(!StepController::within_tolerance(1.5));
        assert!(!StepController::within_tolerance(f64::INFINITY));
    }
}
