"""Solver diagnostics: counter mechanics and strict model-failure propagation.

``circuitopt.diagnostics`` makes the solvers' deliberate exception-fallback paths
observable without changing any numerical result. These tests pin the counter
API and prove that a model evaluation failure is recorded and raised instead of
turning a diverged device into a plausible-but-wrong solve.
"""
import logging

import pytest

from circuitopt import diagnostics
from circuitopt.circuit.device_model import create_device


@pytest.fixture(autouse=True)
def _clean_counters():
    diagnostics.reset()
    yield
    diagnostics.reset()


def test_note_counts_and_snapshot_is_a_copy():
    diagnostics.note("dc.fsolve_guess_fail", ValueError("singular"))
    diagnostics.note("dc.fsolve_guess_fail")
    diagnostics.note("pss.dc_seed_fail")
    snap = diagnostics.snapshot()
    assert snap == {"dc.fsolve_guess_fail": 2, "pss.dc_seed_fail": 1}
    assert diagnostics.total() == 3
    # snapshot() hands back a copy -- mutating it must not corrupt the registry.
    snap["dc.fsolve_guess_fail"] = 999
    assert diagnostics.snapshot()["dc.fsolve_guess_fail"] == 2


def test_last_details_records_exception_repr_and_detail():
    diagnostics.note("dc.residual_eval_fail", RuntimeError("no convergence"))
    diagnostics.note_critical("model.ss_params_zeroed", detail="gm/gds -> 0/1e-12")
    details = diagnostics.last_details()
    assert details["dc.residual_eval_fail"] == "RuntimeError: no convergence"
    assert details["model.ss_params_zeroed"] == "gm/gds -> 0/1e-12"


def test_reset_clears_everything():
    diagnostics.note("a")
    diagnostics.note_critical("b")
    diagnostics.reset()
    assert diagnostics.snapshot() == {}
    assert diagnostics.total() == 0
    assert diagnostics.summary() == "diagnostics: no solver-fallback events recorded"


def test_summary_orders_by_frequency_then_name():
    for _ in range(3):
        diagnostics.note("transient.gear2_step_raised")
    diagnostics.note("dc.box_guess_fail")
    lines = diagnostics.summary().splitlines()
    assert lines[0].startswith("diagnostics:")
    assert "transient.gear2_step_raised" in lines[1]   # most frequent first
    assert "dc.box_guess_fail" in lines[2]


def test_note_never_raises_even_on_bad_input():
    # Diagnostics must never add a second failure mode to an already-failing path.
    class Nasty:
        def __repr__(self):
            raise ValueError("repr blew up")

    diagnostics.note("weird", Nasty())          # exc whose repr raises
    diagnostics.note(None)                       # non-str category
    diagnostics.note("ok")
    assert diagnostics.snapshot().get("ok") == 1


def test_note_critical_first_sighting_logs_at_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="circuitopt.diagnostics"):
        diagnostics.note_critical("model.device_state_zeroed",
                                  RuntimeError("op solve failed"))
        diagnostics.note_critical("model.device_state_zeroed",
                                  RuntimeError("again"))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # First sighting surfaces at WARNING; the repeat stays counter-only.
    assert len(warnings) == 1
    assert "model.device_state_zeroed" in warnings[0].getMessage()
    assert diagnostics.snapshot()["model.device_state_zeroed"] == 2


def test_model_ss_params_failure_is_recorded_and_raised():
    """A failed device evaluation must invalidate the run, never fabricate gm/gds."""
    dev = create_device("pmos_tft", W=1000, L=20)

    def _boom(*_a, **_k):
        raise RuntimeError("forced device-eval failure")

    # Kill both compiled and finite-difference small-signal branches.
    dev.get_op = _boom
    dev.get_Idc = _boom
    dev._eval_currents = _boom

    with pytest.raises(RuntimeError, match="refusing to fabricate"):
        dev.get_ss_params(40.0, 0.0, 20.0)

    assert diagnostics.snapshot().get("model.ss_params_failed", 0) >= 1
    assert "candidate is invalid" in diagnostics.last_details()[
        "model.ss_params_failed"]


# ---------------------------------------------------------------------------
# Recovery paths absorb numerical failures only (run_contract.NUMERICAL_FAILURES)
# ---------------------------------------------------------------------------

def test_numerical_failures_cover_the_deliberate_error_types():
    import numpy as np

    from circuitopt.run_contract import (NUMERICAL_FAILURES, ModelEvaluationError,
                                         SimulationInvalid)

    for exc in (np.linalg.LinAlgError("singular"), FloatingPointError("overflow"),
                ZeroDivisionError("x"), SimulationInvalid("c", "m"),
                ModelEvaluationError("M1", "eval", ValueError("v"))):
        assert isinstance(exc, NUMERICAL_FAILURES)
    for exc in (TypeError(), AttributeError(), NameError(), KeyError(), IndexError(),
                ImportError()):
        assert not isinstance(exc, NUMERICAL_FAILURES)


def test_dc_residual_check_recovers_from_numerics_but_not_from_bugs():
    from circuitopt.analysis.dc_solver import dc_residual_ok

    def singular(_x):
        raise FloatingPointError("overflow")

    assert dc_residual_ok(singular, [0.0]) is False
    assert diagnostics.snapshot().get("dc.residual_eval_fail") == 1

    def buggy(_x):
        return undefined_name  # noqa: F821

    with pytest.raises(NameError):
        dc_residual_ok(buggy, [0.0])


def test_search_marks_a_failed_candidate_but_raises_on_a_bug():
    from circuitopt.campaign.search import FAILED, Variable, _Objective

    variables = [Variable("w", 0.1, 10.0)]

    def diverged(_p):
        raise RuntimeError("no DC convergence")

    cost, _p, metrics = _Objective(diverged, variables, {})([0.5])
    assert cost == FAILED and "RuntimeError" in metrics["error"]

    def buggy(p):
        return p["missing"]

    with pytest.raises(KeyError):
        _Objective(buggy, variables, {})([0.5])
