"""Persistent cache for parsed SPICE model-library ASTs.

The cache stores only parser output.  Numerical model elaboration and BSIM4
card construction remain on the normal code path, so a cache hit cannot change
simulation results.  Cache entries are content-addressed and invalidated when
the source bytes, parser contract, or Python major/minor version changes.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pickle
import platform
import tempfile
from typing import Callable, TypeVar

from .parser import SpiceModelLibrary


_CACHE_PROTOCOL = 1
_T = TypeVar("_T")


def _cache_roots() -> tuple[Path, ...]:
    configured = os.environ.get("CIRCUITOPT_SPICE_CACHE_DIR")
    if configured:
        return (Path(os.path.expanduser(configured)).resolve(),)
    if platform.system() == "Darwin":
        primary = Path.home() / "Library" / "Caches" / "CircuitOpt" / "spice"
    else:
        configured_home = os.environ.get("XDG_CACHE_HOME")
        primary = (
            Path(configured_home).expanduser() / "circuitopt" / "spice"
            if configured_home else Path.home() / ".cache" / "circuitopt" / "spice"
        )
    # A source checkout may run in a restricted desktop sandbox where the user
    # cache is not writable. Keep a project-local fallback for that case.
    project_root = Path(__file__).resolve().parents[2]
    fallback = project_root / ".circuitopt-cache" / "spice"
    return tuple(dict.fromkeys((primary, fallback)))


def _cache_key(source: Path, payload: bytes, parser_id: str) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    identity = "|".join((
        str(source), digest, str(_CACHE_PROTOCOL), str(parser_id),
        platform.python_implementation(), platform.python_version(),
    ))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _load_entry(path: Path, key: str) -> SpiceModelLibrary | None:
    try:
        with path.open("rb") as stream:
            entry = pickle.load(stream)
        if entry.get("protocol") != _CACHE_PROTOCOL or entry.get("key") != key:
            return None
        library = entry.get("library")
        if not isinstance(library, SpiceModelLibrary):
            return None
        return library
    except (EOFError, OSError, AttributeError, KeyError, TypeError,
            ValueError, pickle.PickleError):
        return None


def _store_entry(path: Path, key: str, library: SpiceModelLibrary) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                pickle.dump(
                    {"protocol": _CACHE_PROTOCOL, "key": key, "library": library},
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            return True
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
    except (OSError, pickle.PickleError, TypeError):
        # A read-only home directory or a concurrent cache cleanup must never
        # prevent the solver from falling back to normal parsing.
        return False


def load_cached_spice_library(
    source: str | os.PathLike[str],
    parser: Callable[..., _T],
    *,
    parser_id: str,
    encoding: str = "ascii",
    errors: str = "strict",
) -> _T:
    """Load a parsed SPICE library, reusing a validated local disk entry.

    ``parser`` receives ``text`` and ``path=...``.  The generic return type is
    intentional so adapters can retain their parser's concrete library type.
    Set ``CIRCUITOPT_SPICE_CACHE=0`` to disable both reads and writes.
    """
    path = Path(source).expanduser().resolve()
    payload = path.read_bytes()
    enabled = os.environ.get("CIRCUITOPT_SPICE_CACHE", "1").strip().lower()
    if enabled not in {"0", "false", "off", "no"}:
        key = _cache_key(path, payload, parser_id)
        cache_paths = tuple(root / f"{key}.pickle" for root in _cache_roots())
        for cache_path in cache_paths:
            cached = _load_entry(cache_path, key)
            if cached is not None:
                return cached  # type: ignore[return-value]
    text = payload.decode(encoding, errors=errors)
    library = parser(text, path=str(path))
    if enabled not in {"0", "false", "off", "no"}:
        for cache_path in cache_paths:
            if _store_entry(cache_path, key, library):
                break
    return library
