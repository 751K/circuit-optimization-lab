"""R3 parity tests for Rust AC/noise LTI MNA assembly."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from circuitopt.analysis import ac_solver, noise_solver
from circuitopt.circuit.topology import Topology

try:
    import circuitopt_core
except ImportError:  # pragma: no cover - optional compiled wheel
    circuitopt_core = None


requires_rust_lti = pytest.mark.skipif(
    circuitopt_core is None or not hasattr(circuitopt_core, "LtiProblem"),
    reason="R3 circuitopt_core LTI extension is not installed")


def _node(index):
    return 0, index, 0.0


def _known(value):
    return 2, 0, value


def _rc_problem():
    return circuitopt_core.LtiProblem({
        "size": 1,
        "dense_devices": [],
        "mos_devices": [],
        "capacitors": [(_node(0), _known(0.0), 1e-9)],
        "resistors": [(_node(0), _known(1.0), 1e-3)],
        "vccs": [], "voltage_sources": [], "vcvs": [], "cccs": [], "ccvs": [],
    })


@requires_rust_lti
def test_rust_lti_rc_assembly_and_solve():
    problem = _rc_problem()
    conductance, capacitance, rhs_g, rhs_c = problem.matrices()
    np.testing.assert_array_equal(conductance, [[1e-3]])
    np.testing.assert_array_equal(capacitance, [[1e-9]])
    np.testing.assert_array_equal(rhs_g, [1e-3])
    np.testing.assert_array_equal(rhs_c, [0.0])

    frequencies = np.array([1.0, 1e3, 1e6])
    pairs = problem.solve(frequencies)
    assert isinstance(pairs, np.ndarray)
    got = pairs[..., 0] + 1j * pairs[..., 1]
    expected = 1e-3 / (1e-3 + 2j * np.pi * frequencies * 1e-9)
    np.testing.assert_allclose(got[:, 0], expected, rtol=1e-13, atol=1e-15)

    with pytest.raises(ValueError, match="contiguous"):
        problem.solve(np.arange(8.0)[::2])
    with pytest.raises(ValueError, match="frequencies must be finite"):
        problem.solve(np.array([np.nan]))
    with pytest.raises(ValueError, match="sense length must match"):
        problem.solve_transpose(np.array([1.0]), np.empty(0))


@requires_rust_lti
@pytest.mark.parametrize("field,record", [
    ("resistors", (_node(4), _known(0.0), 1.0)),
    ("voltage_sources", (_node(0), _known(0.0), 4, 1.0, 0.0)),
])
def test_rust_lti_rejects_out_of_bounds_topology(field, record):
    spec = {
        "size": 1,
        "dense_devices": [],
        "mos_devices": [],
        "capacitors": [],
        "resistors": [],
        "vccs": [],
        "voltage_sources": [],
        "vcvs": [],
        "cccs": [],
        "ccvs": [],
    }
    spec[field] = [record]

    with pytest.raises(ValueError, match="invalid LTI MNA problem"):
        circuitopt_core.LtiProblem(spec)


@requires_rust_lti
def test_public_ac_and_noise_run_on_rust_lti():
    """AC and noise run the compiled LTI solver; the R-divider + C response
    matches the closed-form transfer function and the output noise equals the
    thermal noise of the parallel resistance shaped by the same pole.

    (Formerly an engine A/B against the removed Python dense assembly; the
    closed-form circuit is the referee now.)"""
    topo = Topology(
        solved=["OUT"], devices=[], rails={"IN": 0.0, "GND": 0.0},
        resistors=[("R1", "IN", "OUT", 1e3),
                   ("R2", "OUT", "GND", 1e3)],
        capacitors=[("C", "OUT", "GND", 1e-9)],
        ac_drives={"IN": 1.0}, outputs=("OUT",))
    frequencies = np.logspace(0, 6, 21)

    ac_got = ac_solver.ac_solve({}, {}, frequencies, topo=topo)
    noise_got = noise_solver.noise_analysis(
        {}, {}, frequencies, topo=topo, ac_result=ac_got)

    assert ac_got["rust_lti_solver"] is True
    assert noise_got["rust_lti_solver"] is True

    # H(jw) = (R2 || divider) with C: 0.5 / (1 + jw * (R1||R2) * C).
    jw = 2j * np.pi * frequencies
    r_par = 1e3 * 1e3 / (1e3 + 1e3)
    expected_response = 0.5 / (1.0 + jw * r_par * 1e-9)
    np.testing.assert_allclose(ac_got["response"], expected_response,
                               rtol=1e-12, atol=1e-15)

    # Output noise: both resistors inject 4kT/R through the same transfer
    # shape -> S_out = 4kT * r_par / |1 + jw r_par C|^2.
    kboltz = 1.380649e-23
    temperature = 300.15
    expected_psd = (4.0 * kboltz * temperature * r_par
                    / np.abs(1.0 + jw * r_par * 1e-9) ** 2)
    np.testing.assert_allclose(noise_got["out_psd"], expected_psd,
                               rtol=1e-12, atol=1e-30)


@requires_rust_lti
def test_ac_and_noise_accept_a_strided_frequency_array():
    """A non-contiguous float64 frequency array must solve, not raise.

    The compiled entry points demand a contiguous float64 buffer, and
    ``np.asarray(freqs, float)`` does NOT provide one: handed an array that is
    already float64 it returns the same strided view. Every caller that reads
    its frequencies out of a column of a 2-D table — ``raw[:, 0]`` from an
    ngspice rawfile, most obviously — arrives here with a row-width stride and
    used to get ``ValueError: frequencies must be a contiguous float64 array``
    from AC, and a silent demotion to the scalar path from the noise batch.
    The answer must also be identical to the contiguous one, not merely present.
    """
    topo = Topology(
        solved=["OUT"], devices=[], rails={"IN": 0.0, "GND": 0.0},
        resistors=[("R1", "IN", "OUT", 1e3), ("R2", "OUT", "GND", 1e3)],
        capacitors=[("C", "OUT", "GND", 1e-9)],
        ac_drives={"IN": 1.0}, outputs=("OUT",))

    contiguous = np.logspace(0, 6, 21)
    # A column of a 2-D table: float64 already, so asarray leaves it strided.
    table = np.column_stack([contiguous, np.zeros_like(contiguous)])
    strided = table[:, 0]
    assert not strided.flags["C_CONTIGUOUS"] and strided.dtype == np.float64

    ac_ref = ac_solver.ac_solve({}, {}, contiguous, topo=topo)
    ac_got = ac_solver.ac_solve({}, {}, strided, topo=topo)
    np.testing.assert_array_equal(ac_got["response"], ac_ref["response"])

    noise_ref = noise_solver.noise_analysis(
        {}, {}, contiguous, topo=topo, ac_result=ac_ref)
    noise_got = noise_solver.noise_analysis(
        {}, {}, strided, topo=topo, ac_result=ac_got)
    np.testing.assert_array_equal(noise_got["out_psd"], noise_ref["out_psd"])


@requires_rust_lti
def test_transient_accepts_a_strided_time_grid():
    """Same contract for the time base, which reaches three compiled entries.

    `tgrid` is borrowed by `integration_rows`, the fixed-grid solve and the
    adaptive solve, and each rejects a strided buffer. `transient` used to pass
    the caller's array through `np.asarray`, so a time base sliced out of a 2-D
    table raised `times must be a contiguous float64 array` from inside the
    compiled path -- surfaced as a bare "Rust fixed-grid transient failed".
    Normalising once at the entry point covers all three.
    """
    topo = Topology(
        solved=["OUT"], devices=[], rails={"IN": "IN", "GND": 0.0},
        resistors=[("R1", "IN", "OUT", 1e3)],
        capacitors=[("C", "OUT", "GND", 1e-9)], outputs=("OUT",))
    contiguous = np.linspace(0.0, 1e-6, 51)
    strided = np.column_stack([contiguous, np.zeros_like(contiguous)])[:, 0]
    assert not strided.flags["C_CONTIGUOUS"] and strided.dtype == np.float64
    wave = np.linspace(0.0, 1.0, 51)

    from circuitopt import transient
    ref = transient({}, {"IN": 0.0}, contiguous, topo=topo, inputs={"IN": wave})
    got = transient({}, {"IN": 0.0}, strided, topo=topo, inputs={"IN": wave})
    np.testing.assert_array_equal(got["vout"], ref["vout"])


@requires_rust_lti
def test_rust_ac_preserves_complex_source_phase():
    topology = Topology(
        solved=["IN", "OUT"],
        devices=[],
        rails={"GND": 0.0},
        resistors=[("R1", "IN", "OUT", 1e3),
                   ("R2", "OUT", "GND", 1e3)],
        vsources=[("V1", "IN", "GND", 0.0)],
        ac_drives={"V1": 1j},
        outputs=("OUT",),
    )
    result = ac_solver.ac_solve({}, {}, np.array([1.0]), topo=topology)

    np.testing.assert_allclose(result["response"], [0.5j], rtol=1e-13, atol=1e-15)


@requires_rust_lti
def test_rust_lti_parallel_calls_are_bitwise_deterministic():
    """Rayon frequency solves and concurrent GIL-free calls preserve row order."""
    problem = _rc_problem()
    frequencies = np.logspace(0, 8, 257)
    sense = np.array([1.0])
    expected_ac = np.asarray(problem.solve(frequencies))
    expected_noise = np.asarray(problem.solve_transpose(frequencies, sense))

    def solve_once(_):
        return (np.asarray(problem.solve(frequencies)),
                np.asarray(problem.solve_transpose(frequencies, sense)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(solve_once, range(16)))

    for ac_rows, noise_rows in results:
        np.testing.assert_array_equal(ac_rows, expected_ac)
        np.testing.assert_array_equal(noise_rows, expected_noise)
