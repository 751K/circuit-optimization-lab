"""Iterative sizing search: differential evolution plus a grid pattern search.

:mod:`circuitopt.campaign.explore` samples a design space once and Pareto-filters it.
This module *iterates*: it minimizes a user cost function over grid-snapped
design variables, and is built for the case where one evaluation is a few
milliseconds of solver time but a candidate needs many of them (corners,
temperatures, a noise sweep).

What it adds over a plain ``scipy.optimize.differential_evolution`` call:

* **log-space search** for variables spanning >= 4x (W, L, currents, R), and
  snapping of every value to its manufacturing grid before evaluation;
* **trust-region start**: given a start point, the initial population is a
  Latin hypercube in ``trust`` x range around it plus a ``global_frac`` share
  over the full bounds (row 0 is the start point itself), instead of all
  random -- the first generation is already near the known design;
* **staged evaluation**: the cost may raise :class:`Rejected` (usually via
  :class:`Penalty`) as soon as a candidate is clearly infeasible, skipping
  its remaining corners/noise; earlier rejections rank below later ones;
* a **grid pattern search** after DE (DE stalls near the optimum), evaluating
  +-step grid units on every variable per parallel batch;
* parallel scoring on a spawn process pool, and an optional JSONL **record**
  of every evaluation (parameters, cost, metrics) for surrogate training.

The cost function receives a parameter dict (``base`` updated with the
snapped variables) and returns ``cost`` or ``(cost, metrics)``. With
``workers > 1`` it must be importable by the worker processes: a module-level
function, and a script that calls :func:`minimize` must do so under
``if __name__ == "__main__":``.

Measured on a 23-variable, 11-PVT-point OTA sizing problem: 86 s to a better
optimum than a plain DE run reached in 476 s.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..run_contract import NUMERICAL_FAILURES

FAILED = 1e6           # cost of an evaluation that raised
TIER = 1000.0          # cost offset per rejection level (see Penalty.check)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS")


@dataclass(frozen=True)
class Variable:
    """One design variable: bounds, manufacturing grid, search scale.

    ``log=None`` picks log-space search for positive ranges spanning >= 4x.
    """

    name: str
    lo: float
    hi: float
    grid: float = 0.0
    log: bool | None = None

    def __post_init__(self):
        if not self.hi > self.lo:
            raise ValueError(f"{self.name}: need hi > lo")
        if self.grid < 0:
            raise ValueError(f"{self.name}: grid must be >= 0")
        if self.log and self.lo <= 0:
            raise ValueError(f"{self.name}: log search needs lo > 0")

    @property
    def is_log(self) -> bool:
        if self.log is not None:
            return bool(self.log)
        return self.lo > 0 and self.hi / self.lo >= 4.0

    def snap(self, value: float) -> float:
        if self.grid:
            value = round(value / self.grid) * self.grid
        return float(f"{min(max(value, self.lo), self.hi):.6g}")

    def to_u(self, value: float) -> float:
        return math.log(value) if self.is_log else float(value)

    def from_u(self, u: float) -> float:
        return math.exp(u) if self.is_log else float(u)

    @property
    def u_bounds(self) -> tuple[float, float]:
        return self.to_u(self.lo), self.to_u(self.hi)


class Rejected(Exception):
    """Raised by a cost function to stop evaluating a candidate early."""

    def __init__(self, cost: float, metrics: Mapping[str, Any] | None = None):
        super().__init__(cost)
        self.cost = float(cost)
        self.metrics = metrics


class Penalty:
    """Constraint-violation accumulator for staged evaluation.

    ``add`` adds violation; ``check(level)`` raises :class:`Rejected` with cost
    ``level * TIER + total`` once the total exceeds ``gate``. Use decreasing
    levels as evaluation goes deeper (e.g. 3 after nominal, 2 after corners,
    1 before an expensive noise sweep) so a candidate that got further always
    ranks better than one stopped earlier, whatever its partial penalty.
    """

    def __init__(self, gate: float = 10.0):
        self.gate = float(gate)
        self.total = 0.0

    def add(self, value: float) -> float:
        self.total += max(0.0, float(value))
        return self.total

    def check(self, level: int, gate: float | None = None) -> None:
        if self.total > (self.gate if gate is None else float(gate)):
            raise Rejected(level * TIER + self.total)


@dataclass
class SearchResult:
    params: dict
    cost: float
    metrics: dict | None
    nfev: int
    seconds: float
    history: list = field(default_factory=list)   # (stage, seconds, cost) improvements


class _Objective:
    """Picklable wrapper: search coordinates -> (cost, params, metrics)."""

    def __init__(self, cost, variables, base):
        self.cost, self.variables, self.base = cost, tuple(variables), dict(base or {})

    def params(self, u) -> dict:
        p = dict(self.base)
        for var, x in zip(self.variables, u):
            p[var.name] = var.snap(var.from_u(float(x)))
        return p

    def __call__(self, u):
        p = self.params(u)
        try:
            out = self.cost(p)
        except Rejected as stop:
            return stop.cost, p, stop.metrics
        except NUMERICAL_FAILURES as exc:  # a failed candidate, not a failed search
            return FAILED, p, {"error": f"{type(exc).__name__}: {exc}"[:200]}
        if isinstance(out, tuple):
            f, metrics = out
        else:
            f, metrics = out, None
        f = float(f)
        return (f if math.isfinite(f) else FAILED), p, metrics


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else None
    if isinstance(value, complex):
        return [value.real, value.imag]
    return value


def initial_population(variables: Sequence[Variable], size: int, *, x0=None,
                       trust: float = 0.15, global_frac: float = 0.25,
                       seed=0) -> np.ndarray:
    """Search-space population: LHS around ``x0`` (dict) plus a global share."""
    from scipy.stats import qmc

    lo = np.array([v.u_bounds[0] for v in variables])
    hi = np.array([v.u_bounds[1] for v in variables])
    sample = qmc.LatinHypercube(d=len(variables), seed=seed).random(size)
    pop = lo + sample * (hi - lo)
    if x0:
        start = np.array([v.to_u(min(max(float(x0.get(v.name, 0.5 * (v.lo + v.hi))),
                                         v.lo), v.hi)) for v in variables])
        n_local = size - int(round(global_frac * size))
        half = trust * (hi - lo)
        a, b = np.maximum(lo, start - half), np.minimum(hi, start + half)
        pop[:n_local] = a + sample[:n_local] * (b - a)
        pop[0] = start
    return pop


def minimize(cost: Callable[[dict], Any], variables: Sequence[Variable], *,
             base: Mapping[str, Any] | None = None,
             x0: Mapping[str, float] | None = None,
             maxiter: int = 60, popsize: int = 8, seed: int = 0,
             workers: int | None = None, trust: float = 0.15,
             global_frac: float = 0.25, polish_rounds: int = 40,
             record: str | os.PathLike | None = None,
             device_cache: int | None = 1024,
             log: Callable[[str], None] | None = print) -> SearchResult:
    """Minimize ``cost(params)`` over ``variables`` (see the module docstring).

    ``x0`` is the start point (by variable name; missing names start at the
    range centre); without it the population is a plain Latin hypercube.
    ``workers`` defaults to all cores but one; 1 runs in-process.
    ``record`` appends one JSON line per evaluation.

    ``device_cache`` sets the native BSIM4 handle LRU of the worker processes
    (``BSIM4_DEVICE_CACHE_SIZE``, unless already set; the library default is
    128). A sizing loop revisits the same devices at every corner: 32 devices x
    6 corner/temperature points already overflow 128 handles and rebuild them
    every candidate. A handle is ~70 kB. Reused handles warm-start the DC
    solve from a different point, so results can move at the DC-tolerance
    level (~1e-8 dB). It only reaches worker processes started here.
    """
    import multiprocessing as mp

    from scipy.optimize import differential_evolution

    variables = tuple(variables)
    if not variables:
        raise ValueError("minimize needs at least one variable")
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else int(workers)
    objective = _Objective(cost, variables, base)
    t0 = time.perf_counter()
    state = {"best": (math.inf, None, None), "nfev": 0, "stage": "DE gen 0", "history": []}
    sink = open(record, "a", encoding="utf-8") if record else None

    def emit(msg):
        if log:
            log(msg)

    for name in _THREAD_VARS:
        os.environ.setdefault(name, "1")   # one solver thread per worker process
    if device_cache:
        os.environ.setdefault("BSIM4_DEVICE_CACHE_SIZE", str(int(device_cache)))
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    raw_map = pool.map if pool else map

    def evaluate_many(_func, xs):
        results = list(raw_map(objective, [np.asarray(x, float) for x in xs]))
        for f, p, m in results:
            state["nfev"] += 1
            if sink:
                sink.write(json.dumps(_jsonable({
                    "stage": state["stage"], "cost": f, "params": {
                        v.name: p[v.name] for v in variables}, "metrics": m})) + "\n")
            if f < state["best"][0]:
                state["best"] = (f, p, m)
                state["history"].append((state["stage"], time.perf_counter() - t0, f))
        return [f for f, _, _ in results]

    generation, shown = [0], [math.inf]

    def on_generation(intermediate_result):
        generation[0] += 1
        state["stage"] = f"DE gen {generation[0]}"
        best = state["best"][0]
        if best < shown[0]:
            shown[0] = best
            emit(f"gen {generation[0]:3d} {time.perf_counter() - t0:7.1f}s best {best:.4f}")

    try:
        pop = initial_population(variables, popsize * len(variables), x0=x0,
                                 trust=trust, global_frac=global_frac,
                                 seed=np.random.default_rng(seed))
        emit(f"{len(variables)} variables ({sum(v.is_log for v in variables)} log), "
             f"{len(pop)} candidates/generation, {workers} workers")
        bounds = [v.u_bounds for v in variables]
        r = differential_evolution(
            _scipy_placeholder, bounds, init=pop, seed=seed, maxiter=maxiter, tol=1e-6,
            polish=False, updating="deferred", workers=evaluate_many,
            callback=on_generation)
        emit(f"DE: {state['nfev']} evaluations, {r.nit} generations, "
             f"{time.perf_counter() - t0:.1f}s, best {state['best'][0]:.4f}")
        if polish_rounds > 0 and state["best"][1] is not None:
            _polish(variables, state, evaluate_many, polish_rounds, emit, t0)
    finally:
        if pool:
            pool.close()
            pool.join()
        if sink:
            sink.close()
    f, p, m = state["best"]
    seconds = time.perf_counter() - t0
    emit(f"done: {state['nfev']} evaluations in {seconds:.1f}s, best {f:.4f}")
    return SearchResult(params=p, cost=f, metrics=m, nfev=state["nfev"],
                        seconds=seconds, history=state["history"])


def _scipy_placeholder(u):   # pragma: no cover - minimize maps via evaluate_many
    raise RuntimeError("only a signature for scipy; "
                       "minimize evaluates through its own parallel map")


def _polish(variables, state, evaluate_many, rounds, emit, t0):
    """Pattern search on the grid: +-step on every variable per batch, step 8->1."""
    f, p, _ = state["best"]
    current = [p[v.name] for v in variables]
    step, done = 8, 0
    while step >= 1 and done < rounds:
        done += 1
        state["stage"] = f"polish step {step}"
        trials = []
        for i, var in enumerate(variables):
            unit = var.grid or (var.hi - var.lo) / 256.0
            for sign in (-1, 1):
                value = var.snap(current[i] + sign * step * unit)
                if value != current[i]:
                    trial = list(current)
                    trial[i] = value
                    trials.append(trial)
        costs = evaluate_many(None, [[v.to_u(x) for v, x in zip(variables, t)] for t in trials])
        k = int(np.argmin(costs)) if costs else -1
        if costs and costs[k] < f - 1e-9:
            current, f = trials[k], costs[k]
        else:
            step //= 2
    emit(f"polish: {done} rounds, {time.perf_counter() - t0:.1f}s, best {state['best'][0]:.4f}")
