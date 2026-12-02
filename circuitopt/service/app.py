"""FastAPI application factory for the local circuit-solver service.

``create_app()`` builds the ``/api/v1`` app. Every route is a thin adapter onto
the existing solver stack — no numerical logic lives here:

* ``GET  /api/v1/health``        — liveness + version.
* ``GET  /api/v1/capabilities``  — self-description (models/PDKs, analyses and
  their legal option keys, process-corner names) so a GUI builds its dropdowns
  from the server, never from hardcoded front-end lists.
* ``POST /api/v1/validate``      — parse a circuit + validate its ``analyses``
  block; the validation *outcome* is the payload (always HTTP 200).
* ``POST /api/v1/solve``         — run ``run_analysis_suite`` and return
  JSON-safe results (or a structured 422 on parse/solve failure).

``fastapi`` is an optional dependency (the ``serve`` extra); importing this
module requires it. Callers that only need ``import circuitopt`` never reach
here — see :mod:`circuitopt.service` for the lazy-import contract.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from queue import Empty as queue_Empty
from typing import Any, Optional

try:
    from fastapi import (Body, FastAPI, HTTPException, Response, WebSocket,
                         WebSocketDisconnect)
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
except ImportError as exc:  # optional dependency (serve extra)
    raise ImportError(
        'the service layer needs FastAPI; pip install "circuit-optimization[serve]"'
    ) from exc

from .. import __version__
from ..campaign.corners import circuit_corner_names, pvt_axes_error
from .jobs import JOB_KINDS, JobManager
from .operations import (
    OperationError,
    build_capabilities,
    solve_circuit,
    validate_circuit,
)


# ── request envelopes ─────────────────────────────────────────────────────────
# pydantic is used ONLY for the thin request wrapper, never to re-describe the
# circuit schema — the single source of truth for a circuit is circuit_from_dict.
# ``circuit`` is therefore an opaque ``dict`` passed straight through.

class SolveRequest(BaseModel):
    """Body of ``POST /api/v1/solve``.

    ``circuit`` is a raw circuit-JSON object (the line format in
    ``docs/json_circuit_format.md``) forwarded verbatim to the loader.
    ``selected`` optionally restricts execution to a subset of analyses;
    ``corner`` optionally overrides the process corner for the whole suite.
    """
    circuit: dict[str, Any] = Field(..., description="Circuit JSON object (line format)")
    selected: Optional[list[str]] = Field(
        None, description="Subset of analyses to run, e.g. ['ac', 'noise']")
    corner: Optional[str] = Field(
        None, description="Process-corner override (OTFT typical/slow/fast or a silicon corner)")


class ExploreJobRequest(BaseModel):
    """Body of ``POST /api/v1/jobs/explore`` — same semantics as ``circuit-opt explore``.

    ``circuit`` is a full circuit-JSON object carrying an ``explore`` block; ``n``
    is the candidate count, ``seed`` the RNG seed, ``corner`` an optional process
    corner, and ``workers`` sizes the Rust campaign pool. All but ``circuit`` are
    optional (server defaults apply)."""
    circuit: dict[str, Any] = Field(..., description="Circuit JSON with an 'explore' block")
    n: Optional[int] = Field(None, description="Number of candidates to sample")
    seed: Optional[int] = Field(None, description="RNG seed")
    corner: Optional[str] = Field(None, description="Process-corner override")
    workers: Optional[int] = Field(None, ge=1, description="Rust campaign workers")


class McJobRequest(BaseModel):
    """Body of ``POST /api/v1/jobs/mc`` — same semantics as ``circuit-opt mc``.

    ``circuit`` is a full circuit-JSON object; ``n`` is the MC sample count,
    ``seed`` the RNG seed, ``corner`` the base process corner (typical/slow/fast).

    ``freqs``/``band`` set the range the metrics are measured over, exactly as for
    :class:`PvtJobRequest`. A caller that omits them inherits the circuit's own
    ``analyses`` block, then the AFE defaults — which are four decades wrong for a
    silicon amplifier, and wrong in the direction that collapses the MC spread to
    zero (see :func:`~circuitopt.service.jobs._sweep_ranges`). Most decks carry no
    ``analyses`` block at all, so a GUI generally does know better and should say
    so."""
    circuit: dict[str, Any] = Field(..., description="Circuit JSON object")
    n: Optional[int] = Field(None, description="Number of MC samples")
    seed: Optional[int] = Field(None, description="RNG seed")
    corner: Optional[str] = Field(None, description="Base process corner (typical/slow/fast)")
    workers: Optional[int] = Field(None, ge=1, description="Parallel MC sample workers")
    freqs: Optional[dict[str, Any]] = Field(
        None, description="Frequency grid {start, stop, num, scale}; omit to inherit "
                          "the circuit's own analyses.ac.freqs")
    band: Optional[list[float]] = Field(
        None, min_length=2, max_length=2,
        description="Noise integration band [lo, hi] Hz; omit to inherit the "
                    "circuit's own analyses.noise.band")


class PvtJobRequest(BaseModel):
    """Body of ``POST /api/v1/jobs/pvt`` — same semantics as ``circuit-opt corners``.

    ``corners`` omitted sweeps the circuit's own family names (OTFT
    ``typical/slow/fast``, or the silicon card corners) — the two name spaces are
    disjoint, so the default is the only universally correct choice. ``temps`` (°C)
    and ``vdd_scale`` add the silicon-only PVT axes; requesting either for an
    OTFT / default-PDK circuit is a 422, not a silently flat sweep."""
    circuit: dict[str, Any] = Field(..., description="Circuit JSON object")
    corners: Optional[list[str]] = Field(
        None, description="Corner names; omit for the circuit's own family set")
    temps: Optional[list[float]] = Field(
        None, description="Temperature axis in °C (silicon only)")
    vdd_scale: Optional[list[float]] = Field(
        None, description="Supply-scale axis, uniform bias multipliers (silicon only)")
    workers: Optional[int] = Field(None, ge=1, description="Parallel grid workers")
    freqs: Optional[dict[str, Any]] = Field(
        None, description="Frequency grid {start, stop, num, scale}; omit to inherit "
                          "the circuit's own analyses.ac.freqs")
    band: Optional[list[float]] = Field(
        None, min_length=2, max_length=2,
        description="Noise integration band [lo, hi] Hz; omit to inherit the "
                    "circuit's own analyses.noise.band")


# ── capabilities assembly ─────────────────────────────────────────────────────

# ── app factory ───────────────────────────────────────────────────────────────

_LOCALHOST_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def create_app(job_workers: int = 1) -> FastAPI:
    """Build and return the ``/api/v1`` FastAPI application.

    CORS is restricted to ``localhost`` / ``127.0.0.1`` on any port (the Tauri
    dev front-end runs Vite on 5173, but the port is not pinned) — this is a
    local-only service, so no other origins are allowed.

    ``job_workers`` sizes the background-job thread pool (see :mod:`.jobs`); the
    conservative default of 1 keeps CPU-bound solves from oversubscribing the
    BLAS/Numba thread pools. The ``serve`` CLI's ``--job-workers`` sets it. The
    :class:`~circuitopt.service.jobs.JobManager` is placed on ``app.state.jobs`` so
    tests can inject their own.
    """
    @asynccontextmanager
    async def lifespan(app_: FastAPI):
        # The JobManager (and its worker-thread pool) lives for the app's lifetime;
        # shutdown drains it so no worker thread outlives the server.
        app_.state.jobs = JobManager(workers=job_workers)
        try:
            yield
        finally:
            app_.state.jobs.shutdown()

    app = FastAPI(
        title="circuit-optimization service",
        version=__version__,
        summary="Local HTTP layer over the Cadence-calibrated circuit solvers.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_LOCALHOST_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "api": "v1"}

    @app.get("/api/v1/capabilities")
    def capabilities() -> dict:
        return build_capabilities(jobs=JOB_KINDS)

    @app.post("/api/v1/validate")
    def validate(circuit: dict[str, Any] = Body(...)) -> dict:
        """Parse a circuit + validate its analyses block.

        The validation *result* is the payload: both outcomes return HTTP 200,
        as ``{"valid": true}`` or ``{"valid": false, "errors": [...]}``. Error
        strings are the raw exception messages so a GUI can display them as-is.
        """
        return validate_circuit(circuit)

    @app.post("/api/v1/solve")
    def solve(req: SolveRequest) -> dict:
        """Run the analysis suite and return JSON-safe results.

        Failures are surfaced as HTTP 422 with a ``{"stage": ..., "message": ...}``
        detail distinguishing a ``parse`` error (bad circuit structure) from a
        ``solve`` error (e.g. DC non-convergence). Tracebacks are never leaked.
        """
        try:
            return solve_circuit(
                req.circuit, selected=req.selected, corner=req.corner
            )
        except OperationError as exc:
            raise HTTPException(
                status_code=422,
                detail=exc.as_dict(),
            ) from exc

    # ── background jobs (explore / mismatch MC) ───────────────────────────────

    def _submit(kind: str, params: dict, response) -> dict:
        job = app.state.jobs.submit(kind, params)
        response.status_code = 202
        return {"job_id": job.id, "kind": job.kind, "status": job.status}

    @app.post("/api/v1/jobs/explore", status_code=202)
    def submit_explore(req: ExploreJobRequest, response: Response) -> dict:
        """Queue a design-space exploration (semantics of ``circuit-opt explore``).

        Returns 202 with ``{"job_id", "kind", "status"}``; poll ``GET
        /api/v1/jobs/{id}`` or stream ``WS /api/v1/jobs/{id}/events`` for progress
        and the final result. Only supplied fields override server defaults."""
        params: dict[str, Any] = {"circuit": req.circuit}
        if req.n is not None:
            params["n"] = req.n
        if req.seed is not None:
            params["seed"] = req.seed
        if req.corner is not None:
            params["corner"] = req.corner
        if req.workers is not None:
            params["workers"] = req.workers
        return _submit("explore", params, response)

    @app.post("/api/v1/jobs/mc", status_code=202)
    def submit_mc(req: McJobRequest, response: Response) -> dict:
        """Queue a mismatch Monte-Carlo (semantics of ``circuit-opt mc``). Returns
        202 with ``{"job_id", "kind", "status"}``; see ``submit_explore``."""
        params: dict[str, Any] = {"circuit": req.circuit}
        if req.n is not None:
            params["n"] = req.n
        if req.seed is not None:
            params["seed"] = req.seed
        if req.corner is not None:
            params["corner"] = req.corner
        if req.workers is not None:
            params["workers"] = req.workers
        if req.freqs is not None:
            params["freqs"] = req.freqs
        if req.band is not None:
            params["band"] = req.band
        return _submit("mc", params, response)

    @app.post("/api/v1/jobs/pvt", status_code=202)
    def submit_pvt(req: PvtJobRequest, response: Response) -> dict:
        """Queue a PVT corner sweep (semantics of ``circuit-opt corners``). Returns
        202 with ``{"job_id", "kind", "status"}``; see ``submit_explore``.

        A PVT axis on a circuit that has no such axis is rejected here, before the
        job is queued, so the caller gets a 422 rather than a job that fails a second
        later with the same message."""
        params: dict[str, Any] = {"circuit": req.circuit}
        if req.corners is not None:
            params["corners"] = req.corners
        if req.temps is not None:
            params["temps"] = req.temps
        if req.vdd_scale is not None:
            params["vdd_scale"] = req.vdd_scale
        if req.workers is not None:
            params["workers"] = req.workers
        if req.freqs is not None:
            params["freqs"] = req.freqs
        if req.band is not None:
            params["band"] = req.band
        if req.temps is not None or req.vdd_scale is not None:
            try:
                _silicon = circuit_corner_names(req.circuit)[1]
            except Exception as exc:
                raise HTTPException(
                    status_code=422,
                    detail={"stage": "parse", "message": str(exc)}) from exc
            message = pvt_axes_error(_silicon)
            if message is not None:
                raise HTTPException(
                    status_code=422, detail={"stage": "parse", "message": message})
        return _submit("pvt", params, response)

    @app.get("/api/v1/jobs")
    def list_jobs() -> dict:
        """List job status snapshots (newest first; no result/error payloads)."""
        return {"jobs": app.state.jobs.list()}

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        """Full status of one job: snapshot + (once terminal) ``result`` or
        ``error``. Unknown id -> 404."""
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404,
                                detail={"stage": "job", "message": f"unknown job {job_id!r}"})
        out = job.snapshot()
        if job.result is not None:
            out["result"] = job.result
        if job.error is not None:
            out["error"] = job.error
        return out

    @app.delete("/api/v1/jobs/{job_id}")
    def cancel_job(job_id: str) -> dict:
        """Request cooperative cancellation. Unknown id -> 404; an
        already-terminal job -> 409 (nothing to cancel)."""
        try:
            state = app.state.jobs.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail={"stage": "job", "message": f"unknown job {job_id!r}"}) from exc
        if state == "terminal":
            job = app.state.jobs.get(job_id)
            raise HTTPException(
                status_code=409,
                detail={"stage": "job",
                        "message": f"job {job_id!r} already terminal ({job.status})"})
        return {"job_id": job_id, "status": "cancelling"}

    @app.websocket("/api/v1/jobs/{job_id}/events")
    async def job_events(websocket: WebSocket, job_id: str) -> None:
        """Stream progress events for a job, then a terminal frame, then close.

        The job runs on a worker *thread* and pushes events onto a thread-safe
        ``queue.Queue``; this async endpoint bridges to it by draining the queue
        in a thread executor (``run_in_executor`` with a short timeout), so the
        event loop is never blocked by the solver. An unknown id closes
        immediately with an error frame. Events already emitted before the client
        connected are still in the queue, so a late subscriber does not miss them.
        """
        await websocket.accept()
        job = app.state.jobs.get(job_id)
        if job is None:
            await websocket.send_json({"type": "error", "message": f"unknown job {job_id!r}"})
            await websocket.close()
            return

        loop = asyncio.get_event_loop()
        q = job._events
        try:
            while True:
                try:
                    # Block the *worker* thread (not the loop) for up to 0.5s waiting
                    # for the next event; the timeout lets us re-check job.terminal
                    # even if the queue has drained (e.g. events consumed by polling).
                    event = await loop.run_in_executor(None, _drain_one, q, 0.5)
                except queue_Empty:
                    if job.terminal and q.empty():
                        # Terminal frame is always enqueued by the worker; if we
                        # got here the client connected after it was drained, so
                        # synthesize a final frame from the job's recorded state.
                        await websocket.send_json(_terminal_frame(job))
                        break
                    continue
                await websocket.send_json(event)
                if isinstance(event, dict) and event.get("type") == "terminal":
                    break
        except WebSocketDisconnect:
            return
        await websocket.close()

    return app


def _drain_one(q, timeout: float):
    """Blocking ``queue.get`` with a timeout — run in an executor by the WS route
    so a slow worker never stalls the event loop. Raises ``queue.Empty`` on
    timeout (imported as ``queue_Empty`` in the route)."""
    return q.get(timeout=timeout)


def _terminal_frame(job) -> dict:
    """A terminal WS frame reconstructed from a job's recorded state, for clients
    that subscribe after the worker already drained its own terminal event."""
    frame = {"type": "terminal", "status": job.status}
    if job.error is not None:
        frame["error"] = job.error
    return frame
