"""Resolution of optional local simulator and PDK installations."""
from __future__ import annotations

import os
import shutil
import sys
from glob import glob


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_VENV = os.path.join(PROJECT_ROOT, ".venv")


def _absolute(value: str) -> str:
    return os.path.abspath(os.path.expanduser(value))


def _venv_roots() -> tuple[str, ...]:
    """Active/interpreter/project virtual environments, in priority order."""
    candidates = []
    configured = os.environ.get("VIRTUAL_ENV")
    if configured:
        candidates.append(_absolute(configured))
    if os.path.isfile(os.path.join(sys.prefix, "pyvenv.cfg")):
        candidates.append(_absolute(sys.prefix))
    candidates.append(LOCAL_VENV)
    return tuple(dict.fromkeys(candidates))


def _command(value: str) -> str | None:
    candidate = _absolute(value) if os.path.sep in value else shutil.which(value)
    return candidate if candidate and os.access(candidate, os.X_OK) else None


def pdk_root() -> str:
    """PDK root: explicit environment, then an active/project virtual environment."""
    configured = os.environ.get("PDK_ROOT")
    if configured:
        return _absolute(configured)
    candidates = [os.path.join(root, "pdk") for root in _venv_roots()]
    return next((path for path in candidates if os.path.isdir(path)), candidates[0])


def tsmc28_model_dir() -> str:
    """TSMC28HPC+ HSPICE model directory without embedding a machine path.

    Resolution order is ``TSMC28_MODEL_DIR``, ``TSMC28_PDK_ROOT``, the portable
    project-local ``PDK/tsmc28hpcp``, then ``PDK_ROOT/tsmc28hpcp``. A root may
    itself be the HSPICE model directory, a normal installed PDK containing
    ``models/hspice``, or the outer directory of an iPDK delivery. The returned
    fallback is deterministic even before the PDK is installed; callers provide
    the actionable missing-file error.
    """
    configured_dir = os.environ.get("TSMC28_MODEL_DIR")
    if configured_dir:
        return _absolute(configured_dir)
    configured_root = os.environ.get("TSMC28_PDK_ROOT")
    if configured_root:
        roots = [_absolute(configured_root)]
    else:
        roots = [
            os.path.join(PROJECT_ROOT, "PDK", "tsmc28hpcp"),
            os.path.join(pdk_root(), "tsmc28hpcp"),
        ]
    roots = list(dict.fromkeys(roots))
    candidates = []
    for root in roots:
        candidates.extend([root, os.path.join(root, "models", "hspice")])
        candidates.extend(sorted(glob(os.path.join(root, "*", "models", "hspice"))))
    model_file = "cln28hpcp_1d8_elk_v1d0_2p2.l"
    return next((path for path in candidates
                 if os.path.isfile(os.path.join(path, model_file))), candidates[0])


_GPDK045_MODEL_FILE = "gpdk045_mos.scs"
_GPDK045_DIR_CACHE: dict[tuple, str] = {}


def gpdk045_model_dir() -> str:
    """Cadence GPDK045 Spectre model directory without embedding a machine path.

    Resolution order is ``GPDK045_MODEL_DIR``, ``GPDK045_PDK_ROOT``, the portable
    project-local ``PDK/gpdk045``, then ``PDK_ROOT/gpdk045``. A root may itself be
    the ``models/spectre`` directory, the ``gpdk045_v_6_0`` delivery, or a
    directory holding that delivery.

    Every GPDK045 device construction asks for this directory, and the glob over
    candidate deliveries dominated a whole small-circuit evaluation. A found
    directory is therefore memoized per resolution context (the environment
    variables and roots it depends on) and re-validated with a single stat.
    """
    key = (os.environ.get("GPDK045_MODEL_DIR"), os.environ.get("GPDK045_PDK_ROOT"),
           os.environ.get("PDK_ROOT"), os.environ.get("VIRTUAL_ENV"),
           sys.prefix, PROJECT_ROOT)
    cached = _GPDK045_DIR_CACHE.get(key)
    if cached is not None and os.path.isfile(os.path.join(cached, _GPDK045_MODEL_FILE)):
        return cached
    found = _gpdk045_model_dir_uncached()
    if os.path.isfile(os.path.join(found, _GPDK045_MODEL_FILE)):
        _GPDK045_DIR_CACHE[key] = found
    return found


def _gpdk045_model_dir_uncached() -> str:
    configured_dir = os.environ.get("GPDK045_MODEL_DIR")
    if configured_dir:
        return _absolute(configured_dir)
    configured_root = os.environ.get("GPDK045_PDK_ROOT")
    if configured_root:
        roots = [_absolute(configured_root)]
    else:
        roots = [
            os.path.join(PROJECT_ROOT, "PDK", "gpdk045"),
            os.path.join(pdk_root(), "gpdk045"),
        ]
    roots = list(dict.fromkeys(roots))
    candidates = []
    for root in roots:
        candidates.extend([root, os.path.join(root, "models", "spectre")])
        candidates.extend(sorted(glob(os.path.join(root, "*", "models", "spectre"))))
    return next((path for path in candidates
                 if os.path.isfile(os.path.join(path, _GPDK045_MODEL_FILE))), candidates[0])


def tsmc65_model_dir(voltage: str = "2.5V") -> str:
    """TSMC65N HSPICE model directory for one voltage-family deck.

    Resolution order is ``TSMC65_MODEL_DIR``, ``TSMC65_PDK_ROOT``, the portable
    project-local ``PDK/tsmc65n``, then ``PDK_ROOT/tsmc65n``. A root may itself
    be the HSPICE model directory, the normal ``models`` payload, or the outer
    PDK delivery. ``voltage`` selects the inspected ``2.5V`` or ``3.3V`` deck.
    """
    key = str(voltage).strip().lower().replace(" ", "")
    aliases = {
        "2.5": "2.5V",
        "2.5v": "2.5V",
        "2d5": "2.5V",
        "3.3": "3.3V",
        "3.3v": "3.3V",
        "3d3": "3.3V",
    }
    family = aliases.get(key)
    if family is None:
        raise ValueError("TSMC65 voltage must be one of 2.5V or 3.3V")
    model_file = (
        "crn65lp_2d5_lk_v1d7.l" if family == "2.5V"
        else "crn65lp_3d3_lk_v1d5.l"
    )
    configured_dir = os.environ.get("TSMC65_MODEL_DIR")
    if configured_dir:
        return _absolute(configured_dir)
    configured_root = os.environ.get("TSMC65_PDK_ROOT")
    if configured_root:
        roots = [_absolute(configured_root)]
    else:
        roots = [
            os.path.join(PROJECT_ROOT, "PDK", "tsmc65n"),
            os.path.join(pdk_root(), "tsmc65n"),
        ]
    roots = list(dict.fromkeys(roots))
    candidates = []
    for root in roots:
        candidates.extend([
            root,
            os.path.join(root, "models"),
            os.path.join(root, "models", "online", family, "hspice"),
            os.path.join(root, "online", family, "hspice"),
        ])
        candidates.extend(sorted(glob(os.path.join(
            root, "*", "models", "online", family, "hspice"))))
    return next((path for path in candidates
                 if os.path.isfile(os.path.join(path, model_file))), candidates[0])


def ngspice_binary() -> str | None:
    """Runnable ngspice: explicit environment, project uv environment, PATH."""
    configured = os.environ.get("NGSPICE_BIN")
    if configured:
        return _command(configured)
    for root in _venv_roots():
        for relative in (("ngspice", "bin", "ngspice"), ("bin", "ngspice")):
            candidate = os.path.join(root, *relative)
            if os.access(candidate, os.X_OK):
                return candidate
    return shutil.which("ngspice")
