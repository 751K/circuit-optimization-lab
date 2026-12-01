//! AT4000TG OTFT as the Verilog-A model states it (`PDK/veriloga.va`).
//!
//! The device is a set of branch contributions over its own nodes, exactly as
//! the `.va` source writes them, and nothing is solved inside the device: the
//! internal nodes are ordinary unknowns of the circuit Newton, as in Spectre.
//!
//! Unknowns (`NODES = 8`):
//!
//! | index | unknown | role |
//! |---|---|---|
//! | 0 1 2 | `d g s` | terminals |
//! | 3 4 5 | `d1 s1 gate1` | internal nodes |
//! | 6 7 | `xs xd` | `ddt(V(s,gate1))`, `ddt(V(d,gate1))` (scaled, see below) |
//!
//! Branches:
//!
//! ```text
//! I(s,s1)     <+ V(s)>V(s1) ? Icont : -Icont
//! I(d1,d)     <+ V(s1)>V(d) ? Ich : -Ich
//! I(s1,d1)    <+ (V(s1)-V(d1))/0.1
//! I(d1,d)     <+ (V(d1)-V(d))/Rleak + 0.1/Rleak
//! I(gate1,gate) <+ (V(gate1)-V(gate))/R_cap
//! I(s,gate1)  <+ Cgss*ddt(V(s,gate1)) + V(s,gate1)/R_cap2
//! I(d,gate1)  <+ Cgdd*ddt(V(d,gate1)) + V(d,gate1)/R_cap2
//! ```
//!
//! `Cgss`/`Cgdd` depend on the bias and multiply `ddt(V)`: the current is
//! `C(V) dV/dt`, not the derivative of a charge. Like a Verilog-A compiler, the
//! device carries each `ddt(V)` as an implicit unknown `x` with the equation
//! `x - DDT_SCALE d(V)/dt = 0` (a resistive part `x` and a reactive part
//! `-DDT_SCALE V`), and the branch current is `C(V) x / DDT_SCALE`. The scale
//! (1 pF) puts `x` in amperes for a picofarad-class branch, and the device
//! declares `x` a flow ([`Evaluator::flow_slots`]) so convergence holds it to
//! the current tolerances. At DC `x = 0` exactly, so the scale never moves an
//! operating point; it only conditions the transient matrix. A per-device
//! scale (the branch's nominal capacitance) was tried and cost the stiff
//! chopper edges a Newton failure, so it stays fixed.
//!
//! Row convention (the engine's): each row's `currents` + `d/dt charges` is the
//! current leaving that node into the device.

use crate::autodiff::Dual;
use crate::bsim_transient::{Evaluation, Evaluator};
use crate::otft::Params;

pub const NODES: usize = 8;
pub const D: usize = 0;
pub const G: usize = 1;
pub const S: usize = 2;
pub const D1: usize = 3;
pub const S1: usize = 4;
pub const G1: usize = 5;
pub const XS: usize = 6;
pub const XD: usize = 7;

/// `R_cap` of the `.va` source.
pub const R_CAP: f64 = 100.0;
/// The fixed `(s1, d1)` resistor of the `.va` source.
pub const R_S1_D1: f64 = 0.1;
/// `x = DDT_SCALE * dV/dt` is in amperes (1 pF times a slew in V/s).
pub const DDT_SCALE: f64 = 1e-12;

/// Number of voltage nodes the branch equations are differentiated against.
const V: usize = 6;
type D6 = Dual<V>;

fn select(condition: bool, a: D6, b: D6) -> (D6, D6) {
    if condition { (a, b) } else { (b, a) }
}

/// `(Icont signed into I(s,s1), Ich signed into I(d1,d), Cgss, Cgdd)`.
fn branch_quantities(p: &Params, nodes: &[D6; V]) -> (D6, D6, D6, D6) {
    let (vd, vg, vs, vd1, vs1) = (nodes[D], nodes[G], nodes[S], nodes[D1], nodes[S1]);
    // `Vs/Vs1/Vd/Vd1` of the source: the ordered pairs.
    let (v_s, v_s1) = select(vs.v > vs1.v, vs, vs1);
    let (v_d1, v_d) = select(vd1.v > vd.v, vd1, vd);

    // Contact.
    let dv = v_s - vg;
    let vt = -(0.0045 * dv.powi2() + 0.7125 * dv + 0.9625);
    let vods1 = p.vss * ((v_s - vg + vt) / p.vss).softplus();
    let vodd1 = p.vss * ((v_s1 - vg + vt) / p.vss).softplus();
    let ecsat = 17.0 / (dv.abs() + 0.1);
    let lambdac = 1.0 / (p.lc * ecsat);
    let cmod = 1.0 + lambdac * (v_s - v_s1);
    let icont = p.contact_scale * (vods1.powf(p.exponent) - vodd1.powf(p.exponent)) * cmod;
    let i_s_s1 = if vs.v > vs1.v { icont } else { -icont };

    // Channel.
    let vods = p.vss * ((v_d1 - vg + p.vfb) / p.vss).softplus();
    let vodd = p.vss * ((v_d - vg + p.vfb) / p.vss).softplus();
    let chmod = 1.0 + p.lambda * (v_d1 - v_d);
    let ich = p.current_scale * (vods.powf(p.exponent) - vodd.powf(p.exponent)) * chmod;
    let i_d1_d = if vs1.v > vd.v { ich } else { -ich };

    // Parasitic capacitances.
    let arg_gs = v_s - vg + p.vfb;
    let arg_gd = -vg + p.vfb + v_d;
    let shape = |arg: D6, k: f64| p.two_over_pi * (arg * k).atan() + 1.0;
    let cgs2 = 1.43 * p.cap_half_wl_ci * shape(arg_gs, 0.6);
    let cgd2 = 0.33 * p.cap_half_wl_ci * shape(arg_gs, 2.01);
    let cgs3 = 0.34 * p.cap_cgs3_base * shape(arg_gd, 0.21);
    let cgd3 = 0.52 * p.cap_cgd3_base * shape(arg_gd, 0.42);
    let cgss = p.k1 * ((cgs2 + cgs3) + p.cap_cgs1) * 1e4 * 1e-12;
    let cgdd = p.k1 * ((cgd2 + cgd3) + p.cap_cgd1) * 1e4 * 1e-12;
    (i_s_s1, i_d1_d, cgss, cgdd)
}

/// I/G/Q/C over the eight unknowns at `values`; `None` if anything is not
/// finite.
pub fn evaluate(p: &Params, values: [f64; NODES]) -> Option<Evaluation<NODES>> {
    let nodes: [D6; V] = std::array::from_fn(|k| Dual::variable(values[k], k));
    let (i_s_s1, i_ch, cgss, cgdd) = branch_quantities(p, &nodes);
    let (vd, vg, vs, vd1, vs1, vg1) = (
        nodes[D], nodes[G], nodes[S], nodes[D1], nodes[S1], nodes[G1],
    );
    let (xs, xd) = (values[XS], values[XD]);

    let i_leak = (vd1 - vd + 0.1) * p.inv_rleak;
    let i_s1_d1 = (vs1 - vd1) / R_S1_D1;
    let i_g1_g = (vg1 - vg) / R_CAP;
    let i_s_g1 = cgss * (xs / DDT_SCALE) + (vs - vg1) * p.gate_leak_g;
    let i_d_g1 = cgdd * (xd / DDT_SCALE) + (vd - vg1) * p.gate_leak_g;

    // Current leaving each node into the device.
    let mut rows = [D6::constant(0.0); V];
    rows[D] = i_d_g1 - (i_ch + i_leak);
    rows[G] = -i_g1_g;
    rows[S] = i_s_s1 + i_s_g1;
    rows[D1] = (i_ch + i_leak) - i_s1_d1;
    rows[S1] = i_s1_d1 - i_s_s1;
    rows[G1] = i_g1_g - (i_s_g1 + i_d_g1);

    let mut out = Evaluation::<NODES>::default();
    for (k, row) in rows.iter().enumerate() {
        out.currents[k] = row.v;
        out.conductance[k][..V].copy_from_slice(&row.d);
    }
    // The `x` columns of the capacitor branches.
    let (gs, gd) = (cgss.v / DDT_SCALE, cgdd.v / DDT_SCALE);
    out.conductance[S][XS] = gs;
    out.conductance[G1][XS] = -gs;
    out.conductance[D][XD] = gd;
    out.conductance[G1][XD] = -gd;
    // Implicit rows: x - DDT_SCALE d(V(a) - V(gate1))/dt = 0.
    for (row, terminal) in [(XS, S), (XD, D)] {
        out.currents[row] = values[row];
        out.conductance[row][row] = 1.0;
        out.charges[row] = -DDT_SCALE * (values[terminal] - values[G1]);
        out.capacitance[row][terminal] = -DDT_SCALE;
        out.capacitance[row][G1] = DDT_SCALE;
    }

    let finite = out.currents.iter().all(|x| x.is_finite())
        && out.conductance.iter().flatten().all(|x| x.is_finite());
    finite.then_some(out)
}

/// What the `.va` noise statements read besides the branch currents: the
/// device temperature [K], `CI` [F/cm^2 scale of the model], and `w`/`l` [m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseConstants {
    pub temperature: f64,
    pub ci: f64,
    pub w_m: f64,
    pub l_m: f64,
}

/// One parameter set per device, evaluated straight from the branch equations.
/// `noise` is either empty (no noise model) or holds one entry per device.
#[derive(Clone, Copy, Debug)]
pub struct OtftEvaluator<'a> {
    pub params: &'a [Params],
    pub noise: &'a [NoiseConstants],
}

impl Evaluator<NODES> for OtftEvaluator<'_> {
    #[inline]
    fn evaluate(&mut self, index: usize, values: [f64; NODES]) -> Option<Evaluation<NODES>> {
        evaluate(self.params.get(index)?, values)
    }

    fn flow_slots(&self) -> [bool; NODES] {
        std::array::from_fn(|slot| slot == XS || slot == XD)
    }

    /// The `.va` source's `I(s,d)` white and flicker sources at the device's
    /// own internal operating point: `2q(Ich+Ioff) + 4kT*gm*2/3` and
    /// `hooge*q*Ich^2 / (w l CI 1e4 (Vd1-Vg+Vfb)) / f`, with `gm` the partial
    /// `-ddx(Ich, V(gate))` at fixed `s1`/`d1`.
    fn noise_ds(
        &mut self,
        index: usize,
        values: [f64; NODES],
        frequency_hz: f64,
    ) -> Option<[f64; 2]> {
        let p = self.params.get(index)?;
        let n = self.noise.get(index)?;
        let (white, flicker) = crate::otft::noise_psd(
            p,
            values[S],
            values[D],
            values[G],
            values[S1],
            values[D1],
            n.temperature,
            n.ci,
            n.w_m,
            n.l_m,
            frequency_hz,
        );
        (white.is_finite() && flicker.is_finite()).then_some([white, flicker])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::otft;

    fn params() -> Params {
        Params {
            vfb: -3.0,
            vss: 0.5,
            lc: 5.0,
            lambda: 0.01,
            contact_scale: 2.2e-6,
            exponent: 4.0,
            current_scale: 1e-8,
            inv_rleak: 1e-12,
            two_over_pi: 2.0 / std::f64::consts::PI,
            cap_cgs1: 1e-8,
            cap_cgd1: 2e-8,
            cap_half_wl_ci: 3e-8,
            cap_cgs3_base: 4e-8,
            cap_cgd3_base: 5e-8,
            k1: 1.0,
            gate_leak_g: 1e-12,
        }
    }

    const POINT: [f64; NODES] = [4.348, 43.975, 5.783, 4.117, 6.766, 43.9, 3e-9, -2e-9];

    #[test]
    fn branch_values_match_the_scalar_model() {
        let p = params();
        let v = POINT;
        let i = otft::eval_currents(&p, v[S], v[D], v[G], v[S1], v[D1]);
        let c = otft::capacitances(&p, v[S], v[D], v[G], v[S1], v[D1]);
        let e = evaluate(&p, v).unwrap();
        let rel = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-30);
        // KCL at s1: I(s1,d1) - I(s,s1).
        assert!(rel(e.currents[S1], i[1] - i[0]));
        // KCL at d1: I(d1,d) - I(s1,d1).
        assert!(rel(e.currents[D1], i[2] - i[1]));
        // s row: contact + displacement + leak.
        let i_s_g1 = c[0] * v[XS] / DDT_SCALE + (v[S] - v[G1]) * p.gate_leak_g;
        assert!(rel(e.currents[S], i[0] + i_s_g1));
        let i_d_g1 = c[1] * v[XD] / DDT_SCALE + (v[D] - v[G1]) * p.gate_leak_g;
        assert!(rel(e.currents[D], i_d_g1 - i[2]));
    }

    #[test]
    fn conductance_matches_central_differences() {
        let p = params();
        let base = evaluate(&p, POINT).unwrap();
        for col in 0..NODES {
            let h = 1e-7 * POINT[col].abs().max(1e-3);
            let mut up = POINT;
            let mut dn = POINT;
            up[col] += h;
            dn[col] -= h;
            let (eu, ed) = (evaluate(&p, up).unwrap(), evaluate(&p, dn).unwrap());
            for row in 0..NODES {
                let fd = (eu.currents[row] - ed.currents[row]) / (2.0 * h);
                let got = base.conductance[row][col];
                // FD resolves no better than the row magnitude allows.
                let floor = 8.0 * f64::EPSILON * base.currents[row].abs() / h;
                let scale = got.abs().max(fd.abs()).max(1e-15);
                assert!(
                    (got - fd).abs() <= 1e-5 * scale + floor,
                    "G[{row}][{col}] {got} vs {fd}"
                );
                let fq = (eu.charges[row] - ed.charges[row]) / (2.0 * h);
                let cq = base.capacitance[row][col];
                assert!(
                    (cq - fq).abs() <= 1e-6 * cq.abs().max(1e-24),
                    "C[{row}][{col}]"
                );
            }
        }
    }

    #[test]
    fn channel_noise_reads_the_internal_operating_point() {
        let p = params();
        let k = NoiseConstants {
            temperature: 300.15,
            ci: 2.4e-9,
            w_m: 5e-3,
            l_m: 30e-6,
        };
        let noise = [k];
        let mut with = OtftEvaluator {
            params: std::slice::from_ref(&p),
            noise: &noise,
        };
        let got = with.noise_ds(0, POINT, 10.0).unwrap();
        let (white, flicker) = otft::noise_psd(
            &p,
            POINT[S],
            POINT[D],
            POINT[G],
            POINT[S1],
            POINT[D1],
            k.temperature,
            k.ci,
            k.w_m,
            k.l_m,
            10.0,
        );
        assert_eq!(got, [white, flicker]);
        assert!(white.is_finite() && flicker.is_finite());
        // No constants, no noise model.
        let mut without = OtftEvaluator {
            params: std::slice::from_ref(&p),
            noise: &[],
        };
        assert!(without.noise_ds(0, POINT, 10.0).is_none());
    }

    #[test]
    fn dc_internal_nodes_reproduce_the_condensed_model() {
        // Hold d, g, s; Newton the device's own internal rows (d1, s1, gate1;
        // x = 0 at DC) and compare with the old in-device solve.
        let p = params();
        let (vd, vg, vs) = (4.0, 40.0, 6.0);
        let span = vs - vd;
        let old = otft::newton_internal_fast(
            &p,
            vs,
            vd,
            vg,
            vs - 0.01 * span,
            vd + 0.01 * span,
            1e-12,
            40,
        );
        assert!(old.converged);
        let mut v = [vd, vg, vs, vd + 0.1, vs - 0.1, vg, 0.0, 0.0];
        let rows = [D1, S1, G1];
        for _ in 0..100 {
            let e = evaluate(&p, v).unwrap();
            let mut a = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for (i, &r) in rows.iter().enumerate() {
                b[i] = -e.currents[r];
                for (j, &c) in rows.iter().enumerate() {
                    a[i][j] = e.conductance[r][c];
                }
            }
            // 3x3 Gaussian elimination.
            for k in 0..3 {
                let piv = (k..3)
                    .max_by(|&x, &y| a[x][k].abs().total_cmp(&a[y][k].abs()))
                    .unwrap();
                a.swap(k, piv);
                b.swap(k, piv);
                for i in k + 1..3 {
                    let f = a[i][k] / a[k][k];
                    let pivot_row = a[k];
                    for (x, y) in a[i][k..].iter_mut().zip(&pivot_row[k..]) {
                        *x -= f * y;
                    }
                    b[i] -= f * b[k];
                }
            }
            let mut dx = [0.0; 3];
            for k in (0..3).rev() {
                dx[k] = (b[k] - (k + 1..3).map(|j| a[k][j] * dx[j]).sum::<f64>()) / a[k][k];
            }
            for (i, &r) in rows.iter().enumerate() {
                v[r] += dx[i];
            }
            if dx.iter().all(|x| x.abs() < 1e-13) {
                break;
            }
        }
        assert!((v[S1] - old.vs1).abs() < 1e-9, "{} vs {}", v[S1], old.vs1);
        assert!((v[D1] - old.vd1).abs() < 1e-9, "{} vs {}", v[D1], old.vd1);
        // gate1 sits at the R_cap / R_cap2 divider.
        let gl = p.gate_leak_g;
        let g1 = (vg / R_CAP + (vs + vd) * gl) / (1.0 / R_CAP + 2.0 * gl);
        assert!((v[G1] - g1).abs() < 1e-12);
    }

    #[test]
    fn gate_step_settles_to_the_dc_point_in_the_unified_engine() {
        use crate::bsim_transient::{DcOptions, Device, Options, solve_dc, solve_fixed_grid};
        use crate::mna::Term;
        use crate::transient::{Problem, Resistor, Waveforms};

        let node = |k| Term {
            kind: 0,
            reference: k,
            value: 0.0,
        };
        let rail = |v| Term {
            kind: 2,
            reference: 0,
            value: v,
        };
        let gate = Term {
            kind: 1,
            reference: 0,
            value: 0.0,
        };
        // Unknowns: drain 0, d1 1, s1 2, gate1 3, xs 4, xd 5.
        let circuit = Problem {
            node_count: 6,
            size: 6,
            resistors: vec![Resistor {
                a: node(0),
                b: rail(0.0),
                ai: Some(0),
                bi: None,
                conductance: 1e-6,
            }],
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
        let devices = [Device {
            terms: [
                node(0),
                gate,
                rail(40.0),
                node(1),
                node(2),
                node(3),
                node(4),
                node(5),
            ],
            rows: [
                Some(0),
                None,
                None,
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
            ],
            evaluator_index: 0,
        }];
        let params = [params()];
        let mut evaluator = OtftEvaluator {
            params: &params,
            noise: &[],
        };
        let newton = Options {
            gear2: true,
            max_iterations: 50,
            voltage_tolerance: 1e-9,
            step_limit: 2.0,
            gmin: 1e-12,
            profile: false,
        };
        let dc = |vg: f64, evaluator: &mut OtftEvaluator<'_>| {
            solve_dc(
                &circuit,
                &devices,
                evaluator,
                &[20.0, 20.0, 39.9, vg, 0.0, 0.0],
                &[vg],
                DcOptions {
                    max_iterations: 200,
                    reltol: DcOptions::SPECTRE_RELTOL,
                    vabstol: DcOptions::SPECTRE_VABSTOL,
                    iabstol: DcOptions::SPECTRE_IABSTOL,
                    step_limit: 2.0,
                    gmin: 1e-12,
                },
            )
        };
        let start = dc(40.0, &mut evaluator);
        let end = dc(30.0, &mut evaluator);
        assert!(start.converged && end.converged);

        let steps = 400;
        let times: Vec<f64> = (0..=steps).map(|k| k as f64 * 1e-6).collect();
        let gate_wave: Vec<f64> = times
            .iter()
            .map(|&t| if t < 1e-5 { 40.0 } else { 30.0 })
            .collect();
        let inputs = Waveforms::new(&gate_wave, 1, times.len()).unwrap();
        let result = solve_fixed_grid(
            &circuit,
            &devices,
            &mut evaluator,
            &start.state,
            &times,
            inputs,
            newton,
        );
        assert!(result.completed, "transient failed");
        let last = result.states.last().unwrap();
        for (k, (got, want)) in last.iter().zip(&end.state).take(4).enumerate() {
            assert!((got - want).abs() < 1e-6, "node {k}: {got} vs DC {want}");
        }
        // Settled: the ddt unknowns are back at zero.
        let peak = result
            .states
            .iter()
            .map(|s| s[4].abs().max(s[5].abs()))
            .fold(0.0, f64::max);
        assert!(peak > 0.0);
        assert!(
            last[4].abs().max(last[5].abs()) < 1e-6 * peak,
            "x {} {} vs peak {peak}",
            last[4],
            last[5]
        );
    }
}
