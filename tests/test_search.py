"""circuitopt.campaign.search: grid snapping, log space, staged rejection, polish, record."""
import json
import math

import pytest

from circuitopt.campaign.search import (TIER, Penalty, Rejected, Variable, initial_population,
                               minimize)

VARS = [Variable("w", 0.1, 10.0, 0.01), Variable("v", -1.0, 1.0, 0.05)]


def bowl(p):
    """Optimum at w = 2.37 (on the 0.01 grid), v = 0.35 (on the 0.05 grid)."""
    return (math.log(p["w"] / 2.37)) ** 2 + (p["v"] - 0.35) ** 2, {"w": p["w"]}


def test_variable_scale_and_snap():
    w, v = VARS
    assert w.is_log and not v.is_log
    assert w.snap(2.3712) == 2.37 and w.snap(50.0) == 10.0
    assert v.snap(0.333) == 0.35 and v.snap(-3.0) == -1.0
    assert w.from_u(w.to_u(3.3)) == pytest.approx(3.3)
    with pytest.raises(ValueError):
        Variable("bad", 1.0, 1.0)
    with pytest.raises(ValueError):
        Variable("neg", -1.0, 1.0, log=True)


def test_trust_region_population_starts_at_x0():
    pop = initial_population(VARS, 40, x0={"w": 1.0, "v": 0.0}, trust=0.1,
                             global_frac=0.25, seed=0)
    assert pop[0] == pytest.approx([0.0, 0.0])               # log(1.0), 0.0
    local = pop[:30]
    span = [VARS[0].u_bounds[1] - VARS[0].u_bounds[0], 2.0]
    assert all(abs(row[0]) <= 0.1 * span[0] + 1e-12 and abs(row[1]) <= 0.1 * span[1] + 1e-12
               for row in local)


def test_minimize_finds_the_grid_optimum_and_records(tmp_path):
    record = tmp_path / "evals.jsonl"
    r = minimize(bowl, VARS, base={"fixed": 1}, x0={"w": 1.0, "v": 0.0}, maxiter=15,
                 popsize=6, seed=3, workers=1, polish_rounds=40, record=record, log=None)
    assert r.params == {"fixed": 1, "w": 2.37, "v": 0.35}
    assert r.cost == pytest.approx(0.0, abs=1e-12)
    assert r.metrics == {"w": 2.37}
    lines = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(lines) == r.nfev and set(lines[0]) == {"stage", "cost", "params", "metrics"}
    assert any(line["stage"].startswith("polish") for line in lines)


def staged(p):
    pen = Penalty(gate=1.0)
    pen.add(p["v"] + 0.5)          # infeasible when v > 0.5
    pen.check(2)
    if p["w"] > 5.0:
        raise RuntimeError("solver blew up")
    return p["w"], None


def test_penalty_tiers_and_failures():
    pen = Penalty(gate=1.0)
    pen.add(-3.0)                  # negative violation counts as zero
    pen.add(0.5)
    pen.check(3)                   # 0.5 <= gate: no rejection
    pen.add(1.0)
    with pytest.raises(Rejected) as stop:
        pen.check(3)
    assert stop.value.cost == pytest.approx(3 * TIER + 1.5)
    r = minimize(staged, VARS, maxiter=5, popsize=5, seed=1, workers=1,
                 polish_rounds=10, log=None)
    assert r.params["v"] <= 0.5 and r.params["w"] == pytest.approx(0.1)
