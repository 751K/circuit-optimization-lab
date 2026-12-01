"""Private bridge from ``CompiledTopology`` AC metadata to Rust LTI MNA."""
from __future__ import annotations

import numpy as np


def _term_record(term):
    kind, value = term
    if kind == "n":
        return 0, int(value), 0.0
    return 2, 0, float(value)


def build_lti_problem(plan, devices, device_instances, bias_points, ss,
                      capacitors, resistors, vccs, ac_drives=None, engine=None):
    """``engine`` (from :func:`engine_small_signal`) supplies devices that
    carry internal unknowns: each enters as a dense block over its terminals
    plus its internal unknowns, appended after the circuit's own unknowns."""
    import circuitopt_core

    size = int(plan.n_aug)
    dense_devices = []
    mos_devices = []
    for name, drain, gate, source in devices:
        device = device_instances[name]
        if engine is not None and name in engine.index:
            k = engine.index[name]
            internal = [("n", size + engine.internal * k + j)
                        for j in range(engine.internal)]
            dense_devices.append((
                [_term_record(value) for value in
                 (drain, gate, source, *internal)],
                engine.G[k].tolist(),
                engine.C[k].tolist(),
            ))
            continue
        if getattr(device, "HAS_TERMINAL_LINEARIZATION", False):
            conductance, capacitance = device.get_terminal_linearization(
                *bias_points[name])
            dense_devices.append((
                [_term_record(value) for value in
                 (drain, gate, source, ("v", 0.0))],
                np.asarray(conductance, float).tolist(),
                np.asarray(capacitance, float).tolist(),
            ))
        else:
            params = ss[name]
            mos_devices.append((
                _term_record(drain), _term_record(gate), _term_record(source),
                float(params["gm"]), float(params["gds"]),
                float(params["Cgs"]), float(params["Cgd"]),
            ))

    spec = {
        "size": size + (engine.internal * len(engine.index) if engine else 0),
        "dense_devices": dense_devices,
        "mos_devices": mos_devices,
        "capacitors": [
            (_term_record(a), _term_record(b), float(value))
            for a, b, value in capacitors
        ],
        "resistors": [
            (_term_record(a), _term_record(b), float(conductance))
            for _name, a, b, _resistance, conductance in resistors
        ],
        "vccs": [
            (_term_record(p), _term_record(q), _term_record(cp),
             _term_record(cn), float(gm))
            for p, q, cp, cn, gm in vccs
        ],
        "voltage_sources": [
            (_term_record(p), _term_record(q), int(branch),
             float(complex(emf).real), float(complex(emf).imag))
            for p, q, branch, emf in plan.ac_vsources(ac_drives)
        ],
        "vcvs": [
            (_term_record(p), _term_record(q), _term_record(cp),
             _term_record(cn), int(branch), float(mu))
            for p, q, cp, cn, branch, mu in plan.ac_vcvs(ac_drives)
        ],
        "cccs": [
            (_term_record(p), _term_record(q), int(control), float(beta))
            for p, q, control, beta in plan.ac_cccs(ac_drives)
        ],
        "ccvs": [
            (_term_record(p), _term_record(q), int(control), int(branch),
             float(gamma))
            for p, q, control, branch, gamma in plan.ac_ccvs(ac_drives)
        ],
    }
    return circuitopt_core.LtiProblem(spec)


class EngineSmallSignal:
    """Device small-signal blocks from the shared engine at a DC state.

    Besides each device's full block over its terminals and internal unknowns
    (``G``/``C``, what the small-signal MNA stamps), it carries every device
    reduced onto its own terminals (``Gt``/``Ct``: the internal unknowns
    eliminated by the engine's Schur complement, exact at DC and to first
    order in frequency), the terminal DC currents, the family's channel
    ``[vds, vdsat]`` and each device's slot values. Every report that used to
    re-evaluate a condensed device model -- ``ss``, operating regions, switch
    charge -- reads these instead, so it describes the device the analyses
    actually solved.
    """

    def terminal_currents(self):
        """``{device: [d, g, s, bulk]}`` DC terminal currents leaving each
        node into the device (a three-terminal device has no bulk: 0)."""
        out = {}
        for name, k in self.index.items():
            row = list(self.currents[k, :self.terminals]) + [0.0]
            out[name] = row[:4]
        return out

    def __init__(self, names, slots, G, C, currents, noise, terminals=3, *,
                 problem=None, state=None):
        count = len(names)
        self.names = list(names)
        self.index = {name: k for k, name in enumerate(names)}
        self.internal = int(slots) - int(terminals)
        self.G = np.asarray(G, float).reshape(count, slots, slots)
        self.C = np.asarray(C, float).reshape(count, slots, slots)
        # DC current leaving each slot's node into the device.
        self.currents = np.asarray(currents, float).reshape(count, slots)
        # Drain-source (white, flicker at 1 Hz) per device.
        self.terminals = int(terminals)
        self.noise = (None if noise is None
                      else np.asarray(noise, float).reshape(count, 2))
        self.problem = problem
        self.state = (None if state is None
                      else np.ascontiguousarray(state, dtype=float))
        self.Gt = self.Ct = self.saturation = self.values = None
        if problem is not None and state is not None:
            t, slots_t, Gt, Ct, _cur, sat, values = problem.terminal_small_signal(
                self.state, np.empty(0, dtype=float))
            self.Gt = np.asarray(Gt, float).reshape(count, t, t)
            self.Ct = np.asarray(Ct, float).reshape(count, t, t)
            self.saturation = np.asarray(sat, float).reshape(count, 2)
            self.values = np.asarray(values, float).reshape(count, slots_t)

    def small_signal_params(self, name):
        """``{gm, gds, Cgs, Cgd, Ich}`` of ``name`` from its terminal-reduced
        block (terminal order ``d, g, s``; rows are currents leaving each node
        into the device).

        ``gm = dI_d/dV_g`` and ``gds = dI_d/dV_d`` at fixed source, with the
        internal unknowns re-solved -- the same numbers for either polarity
        (for a source-high device the drain current and both controlling
        voltages change sign together). ``Cgs = -Ct[g, s]``, ``Cgd = -Ct[g,
        d]`` are the low-frequency gate capacitances to source and drain, and
        ``Ich`` is the magnitude of the DC drain terminal current.
        """
        k = self.index[name]
        G, C = self.Gt[k], self.Ct[k]
        return {
            "gm": float(G[0, 1]),
            "gds": float(G[0, 0]),
            "Cgs": float(-C[1, 2]),
            "Cgd": float(-C[1, 0]),
            "Ich": float(abs(self.currents[k, 0])),
        }

    def region(self, name):
        """``(vds, vdsat)`` the family reports for ``name`` (NaN pair when it
        defines no saturation voltage)."""
        vds, vdsat = self.saturation[self.index[name]]
        return float(vds), float(vdsat)

    def sweep(self, name, terminal_values):
        """``name`` at each row of ``terminal_values`` (``points x
        terminals``, order ``d, g, s``): internal unknowns re-solved at DC
        with the terminals held, warm-started from this state. Returns
        ``(Gt, Ct, currents, saturation, values)`` per row."""
        rows = np.ascontiguousarray(np.atleast_2d(terminal_values), dtype=float)
        Gt, Ct, cur, sat, values = self.problem.terminal_sweep(
            self.state, np.empty(0, dtype=float), self.index[name], rows)
        m, t = rows.shape
        return (np.asarray(Gt, float).reshape(m, t, t),
                np.asarray(Ct, float).reshape(m, t, t),
                np.asarray(cur, float).reshape(m, t),
                np.asarray(sat, float).reshape(m, 2),
                np.asarray(values, float).reshape(m, -1))

    def channel_charge(self, name, vg_off, points=65):
        """Gate charge ``name`` releases when its gate swings from this
        state's value to ``vg_off`` with drain and source held, in excess of
        what its off-state capacitance carries: ``|integral (Cgg(Vg) -
        Cgg(vg_off)) dVg|`` [C], with ``Cgg`` the engine's terminal-reduced
        low-frequency gate capacitance at each gate voltage (internal unknowns
        re-solved there).

        The off-state ``Cgg`` is the overlap/fringe part, which only couples
        the clock edge (feedthrough); what the device loses over the swing
        beyond it is the mobile channel charge a turning-off switch dumps
        into its source and drain. For a capacitance-based model (the
        Verilog-A OTFT has no charge state) this integral is the charge its
        own ``C(V)`` describes; for a charge-based one it is exactly the
        channel-charge difference.
        """
        k = self.index[name]
        vd, vg, vs = self.values[k, :3]
        vgs = np.linspace(float(vg), float(vg_off), int(points))
        rows = np.column_stack([np.full_like(vgs, vd), vgs, np.full_like(vgs, vs)])
        _G, Ct, _cur, _sat, _values = self.sweep(name, rows)
        cgg = Ct[:, 1, 1]
        excess = cgg - cgg[-1]
        return float(abs(np.sum(0.5 * (excess[1:] + excess[:-1]) * np.diff(vgs))))


def engine_small_signal(problem, plan, state):
    """Evaluate ``problem``'s devices once at the solved DC ``state``."""
    state = np.ascontiguousarray(state, dtype=float)
    slots, G, C, currents, noise = problem.device_small_signal(
        state, np.empty(0, dtype=float), noise_frequency=1.0)
    return EngineSmallSignal(
        [item.name for item in plan.devices], slots, G, C, currents, noise,
        problem=problem, state=state)


def complex_array(pairs):
    """Convert the stable PyO3 ``(real, imag)`` ABI to a NumPy complex array."""
    values = np.asarray(pairs, float)
    return values[..., 0] + 1j * values[..., 1]
