"""Transport-neutral application operations for HTTP and MCP adapters.

The numerical stack has one public control surface here.  Protocol adapters
translate their own request/error conventions, but circuit parsing, option
validation, solver dispatch, signoff evaluation, and JSON serialization stay
identical across transports.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Iterable

from .. import __version__
from ..analysis.analysis_dispatch import ANALYSIS_ORDER, run_analysis_suite
from ..analysis.analysis_options import known_keys, validate_analysis_cfg
from ..circuit.circuit_loader import circuit_from_dict
from ..campaign.corners import corner_plan
from ..circuit.device_factory import CORNERS, SKY130_CORNERS
from ..circuit.device_model import registered_models
from ..pdk.freepdk45 import FREEPDK45_CORNERS
from ..pdk.tsmc28 import TSMC28_CORE_CORNERS
from ..run_contract import (
    NUMERICAL_FAILURES,
    SimulationInvalid,
    evaluate_signoff,
    validate_signoff_config,
)
from .jobs import JOB_KINDS
from .serialize import serialize_results, to_jsonable

logger = logging.getLogger(__name__)


class OperationError(RuntimeError):
    """A stable parse/solve failure independent of HTTP or MCP."""

    def __init__(self, stage: str, message: str, **details: Any):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.details = details

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "message": self.message,
            **to_jsonable(self.details),
        }


def build_capabilities(*, jobs: Iterable[str] = JOB_KINDS) -> dict[str, Any]:
    """Return capabilities assembled from the authoritative registries.

    ``corners`` lists what each model family *accepts*. It is a server-level menu,
    not a per-circuit one: a given circuit admits exactly one family's names (see
    :func:`validate_circuit`, which reports that circuit's own set)."""
    analyses = {name: sorted(known_keys(name)) for name in ANALYSIS_ORDER}
    return {
        "version": __version__,
        "api": "v1",
        "models": registered_models(),
        "analyses": analyses,
        "corners": {
            "otft": sorted(CORNERS),
            "sky130": sorted(SKY130_CORNERS),
            "freepdk45": sorted(FREEPDK45_CORNERS),
            # A separate family because it is a separate model namespace (its
            # tt/ss/ff/sf/fs sections match SKY130's).
            "tsmc28": sorted(TSMC28_CORE_CORNERS),
        },
        "jobs": list(jobs),
    }


def validate_circuit(circuit: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate a circuit without running numerical analyses.

    A circuit that parses also reports the corner sweep it admits (``corners``) and
    whether the silicon-only PVT axes apply (``silicon``). Those depend on the
    circuit's own model family, not on the server: the OTFT ``typical/slow/fast``
    names and the silicon card corners are disjoint sets, so a client that offers a
    static union offers corners that cannot resolve. Both fields are absent when the
    circuit does not parse, because neither is knowable then."""
    errors: list[str] = []
    try:
        spec = circuit_from_dict(circuit)
    except Exception as exc:
        return {"valid": False, "errors": [str(exc)]}

    for name, cfg in (spec.analyses or {}).items():
        if isinstance(cfg, dict):
            try:
                validate_analysis_cfg(name, cfg)
            except Exception as exc:
                errors.append(str(exc))
    try:
        validate_signoff_config(spec)
    except Exception as exc:
        errors.append(str(exc))

    out: dict[str, Any] = {"valid": not errors}
    if errors:
        out["errors"] = errors
    try:
        _binding, names, silicon = corner_plan(spec)
    except Exception as exc:
        # An unresolvable model binding is a real circuit error, but it is not a
        # *validation* error at this layer: report the corner set as unknown rather
        # than failing a circuit whose analyses block is fine.
        out["corner_error"] = str(exc)
    else:
        out["corners"] = list(names)
        out["silicon"] = silicon
    return out


def solve_circuit(
    circuit: dict[str, Any],
    *,
    selected: list[str] | None = None,
    corner: str | None = None,
) -> dict[str, Any]:
    """Run one analysis suite and return the stable serialized envelope."""
    try:
        spec = circuit_from_dict(circuit)
    except Exception as exc:
        raise OperationError("parse", str(exc)) from exc

    started = time.perf_counter()
    try:
        results = run_analysis_suite(spec, selected=selected, corner=corner)
        signoff = evaluate_signoff(spec, results)
    except SimulationInvalid as exc:
        payload = exc.as_dict()
        message = str(payload.pop("message", str(exc)))
        raise OperationError(
            "solve", message, status="invalid", **payload
        ) from exc
    except Exception as exc:
        if not isinstance(exc, NUMERICAL_FAILURES):
            # Likely a bug rather than a numerical failure: keep the traceback.
            logger.exception("solve failed unexpectedly")
        raise OperationError("solve", str(exc)) from exc

    return {
        "status": "valid",
        "results": serialize_results(results),
        "signoff": to_jsonable(signoff),
        "elapsed_s": to_jsonable(time.perf_counter() - started),
    }
