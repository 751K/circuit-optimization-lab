#!/usr/bin/env python3
"""Regression check of the compiled PDK core against a frozen baseline.

``circuitopt_core.CompiledPdk`` (``co-pdk`` + ``co-spice``) is the only PDK card
compiler. Before the Python reference implementation (the former
``circuitopt/pdk/*/library.py``, ``gpdk045/passives.py`` and the
``circuitopt/spice`` parser/elaborator/expression evaluator) was deleted, the
exhaustive differential case list of the retired ``tools/pdk_parity_sweep.py``
(default seed 0, scale 1) was run once through that reference and the outcome
of every case was frozen *as a SHA-256 digest* of a canonical serialization:

* device cards: polarity, BSIM4 version, the binding metadata (model/bin/macro
  name, corner, layout, voltage, overrides, card file name), and the model and
  instance parameters as ordered ``(name, float.hex(value))`` pairs — so the
  digest covers values bit-for-bit *and* parameter order;
* TSMC28 ``macro_parameters``: ordered ``(name, float.hex(value))``;
* GPDK045 ``expand_passive``: model, subckt, internal nodes and the ordered
  resistor/capacitor element lists (values as ``float.hex``);
* error outcomes: ``ValueError``-ness plus the exception message (local paths
  replaced by placeholders);
* ``spice``: the expression-evaluator fuzz (``SpiceScope``) outcomes.

This tool re-runs the same cases through the Rust core and compares digests.

**The baseline cannot be regenerated.** The reference it was frozen from no
longer exists; the digest files are the only record of its results. Keep
``data/pdk_digests/`` (it is gitignored and local: D12 — the case files hold
the bin-edge geometries the sweep derived from the licensed decks, the digest
files hold hashes only, never a parameter value). If a deliberate Rust change
moves a card, investigate the mismatching case indices; there is no
``--rebaseline``.

Files per target (``freepdk45``, ``sky130``, ``tsmc28``, ``tsmc65``,
``gpdk045``, ``spice``)::

    data/pdk_digests/<target>.json        # digests + counts + required delivery files
    data/pdk_digests/<target>.cases.pkl   # the frozen case inputs (pickle, local only)

A target whose files or whose PDK delivery is absent is skipped.

Usage::

    PDK_ROOT=/path/to/pdk python tools/pdk_card_digests.py              # all targets
    PDK_ROOT=/path/to/pdk python tools/pdk_card_digests.py --pdk gpdk045

Output is counts and mismatching case indices/kinds only. Exit status 1 on any
mismatch.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DIGEST_DIR = ROOT / "data" / "pdk_digests"
TARGETS = ("freepdk45", "sky130", "tsmc28", "tsmc65", "gpdk045", "spice")
FORMAT = 1
_MAX_REPORTED = 40

#: Binding metadata digested per PDK (``card_path`` as its file name only).
META_KEYS: dict[str, tuple[str, ...]] = {
    "freepdk45": ("model_name", "bin_name", "card_path", "corner", "polarity"),
    "sky130": ("card_path", "model_name", "bin_name", "corner", "polarity"),
    "tsmc28": ("bin_name", "model_name", "model_type", "macro_name", "layout", "corner",
               "instance_overrides", "macro_overrides", "polarity", "temperature_c"),
    "tsmc65": ("bin_name", "model_name", "model_type", "macro_name", "voltage", "corner",
               "polarity", "temperature_c"),
    "gpdk045": ("bin_name", "macro_name", "corner", "polarity", "temperature_c"),
}


# ==========================================================================
# Canonical serialization (shared by the frozen baseline and the check)
# ==========================================================================


def enc(value):
    """JSON-able canonical form: numbers as ``float.hex``, sequences as lists,
    mappings as ordered ``[key, value]`` pairs."""
    import numpy as np

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return ["b", bool(value)]
    if isinstance(value, (int, float, np.integer, np.floating)):
        return ["f", float(value).hex()]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, dict):
        return [[str(k), enc(v)] for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [enc(v) for v in value]
    raise TypeError(f"cannot canonicalize {type(value).__name__}")


def params(mapping, *, lower: bool) -> list:
    """Ordered ``[name, float.hex]`` pairs."""
    return [[str(k).lower() if lower else str(k), float(v).hex()]
            for k, v in dict(mapping).items()]


def digest(payload) -> str:
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:32]


def _local_paths() -> list[tuple[str, str]]:
    """Local delivery paths that may appear in messages, longest first."""
    from circuitopt.pdk.compiled import SKY130_BUNDLED_CARD_DIR
    from circuitopt.toolchain import (
        gpdk045_model_dir,
        pdk_root,
        tsmc28_model_dir,
        tsmc65_model_dir,
    )

    found = [("<SKY130_CARDS>", str(SKY130_BUNDLED_CARD_DIR)), ("<REPO>", str(ROOT))]
    for label, getter in (("<PDK_ROOT>", pdk_root), ("<TSMC28>", tsmc28_model_dir),
                          ("<GPDK045>", gpdk045_model_dir),
                          ("<TSMC65_25>", lambda: tsmc65_model_dir("2.5V")),
                          ("<TSMC65_33>", lambda: tsmc65_model_dir("3.3V"))):
        try:
            found.append((label, str(getter())))
        except Exception:  # noqa: BLE001 - an unconfigured delivery is just absent
            pass
    found = [(label, path) for label, path in found if path]
    return sorted(found, key=lambda item: -len(item[1]))


_PATHS: list | None = None


def scrub(message: str) -> str:
    global _PATHS
    if _PATHS is None:
        _PATHS = _local_paths()
    for label, path in _PATHS:
        message = message.replace(path, label)
    return message


def error_payload(exc: BaseException) -> list:
    return ["error", isinstance(exc, ValueError), scrub(str(exc))]


def card_payload(pdk: str, polarity, version, model: dict, instance: dict, meta: dict) -> list:
    fields = []
    for key in META_KEYS[pdk]:
        value = meta[key]
        if key == "card_path":
            value = os.path.basename(os.fspath(value))
        fields.append([key, enc(value)])
    return ["card", enc(polarity), enc(version), params(model, lower=True),
            params(instance, lower=True), fields]


def rust_card_payload(pdk: str, r: dict) -> list:
    from circuitopt.compact_models.bsim4 import Bsim4ModelCard

    built = Bsim4ModelCard(polarity=r["polarity_sign"], parameters=r["model_parameters"],
                           version=r["bsim4_version"])
    return card_payload(pdk, built.polarity, built.version, r["model_parameters"],
                        r["instance_parameters"], {k: r[k] for k in META_KEYS[pdk]})


def macro_payload(values: dict) -> list:
    return ["macro", params(values, lower=False)]


def passive_payload(model, subckt, internal_nodes, resistors, capacitors) -> list:
    def elements(items):
        return [[str(n), str(a), str(b), float(v).hex()] for n, a, b, v in items]

    return ["passive", str(model), str(subckt), [str(n) for n in internal_nodes],
            elements(resistors), elements(capacitors)]


def outcome_payload(outcome) -> list:
    """An expression op outcome ``("ok", value)`` / ``("err", (class, message))``."""
    status, value = outcome
    if status == "err":
        return ["err", value[0], value[1]]
    return ["ok", enc(value)]


def run_outcome(fn):
    try:
        return ("ok", fn())
    except Exception as exc:  # noqa: BLE001 - recorded outcome
        return ("err", (type(exc).__name__, str(exc)))


def expr_ops(scope_factory, spec: dict, *, rust: bool):
    """Replay one fuzz case on a fresh scope; yields each op's outcome."""
    scope = scope_factory(dict(spec["values"]))
    for name, expression in spec["defines"]:
        scope.define(name, expression)
    for name, formals, expression in spec["functions"]:
        scope.define_function(name, list(formals) if rust else tuple(formals), expression)
    for name, value in spec["late_values"]:
        scope.set_value(name, value)
    for op, arg in spec["ops"]:
        if op == "evaluate":
            yield run_outcome(lambda a=arg: scope.evaluate(a))
        elif op == "resolve":
            yield run_outcome(lambda a=arg: scope.resolve_symbol(a))
        else:
            yield run_outcome(lambda: dict(scope.evaluate_all()))


# ==========================================================================
# The Rust side
# ==========================================================================

_RUST: dict = {}


def _rust(target: str) -> dict:
    found = _RUST.get(target)
    if found is not None:
        return found
    import circuitopt_core as cc

    from circuitopt.pdk.compiled import sky130_card_dirs
    from circuitopt.toolchain import (
        gpdk045_model_dir,
        pdk_root,
        tsmc28_model_dir,
        tsmc65_model_dir,
    )

    state: dict = {}
    if target == "freepdk45":
        pdk = cc.CompiledPdk("freepdk45", pdk_root())
        state["card"] = lambda c: pdk.device_card(c["pol"], corner=c["extra"], **c["kw"])
    elif target == "sky130":
        pdk = cc.CompiledPdk("sky130", search_dirs=[str(p) for p in sky130_card_dirs()])
        state["card"] = lambda c: pdk.device_card(c["pol"], **c["kw"])
    elif target == "tsmc28":
        pdk = cc.CompiledPdk("tsmc28", tsmc28_model_dir())
        state["card"] = lambda c: pdk.device_card(c["pol"], **c["kw"])
        state["macro"] = lambda c: pdk.macro_parameters(c["pol"], **c["kw"])
    elif target == "tsmc65":
        dirs = {v: tsmc65_model_dir(v) for v in ("2.5V", "3.3V")}
        pdk = cc.CompiledPdk("tsmc65", voltage_dirs=dirs)
        state["card"] = lambda c: pdk.device_card(c["pol"], voltage=c["extra"], **c["kw"])
    elif target == "gpdk045":
        pdk = cc.CompiledPdk("gpdk045", gpdk045_model_dir())
        state["card"] = lambda c: pdk.device_card(c["pol"], **c["kw"])
        state["passive"] = lambda c: pdk.expand_passive(
            c["pol"], c["extra"][0], c["extra"][1], **c["kw"])
    elif target == "spice":
        state["scope"] = cc.SpiceScope
    else:
        raise ValueError(target)
    _RUST[target] = state
    return state


def rust_payload(target: str, case: dict) -> list:
    """The canonical payload of one case's Rust outcome."""
    state = _rust(target)
    kind = case["kind"]
    if kind == "expr":
        return ["expr", [outcome_payload(o)
                         for o in expr_ops(state["scope"], case["kw"], rust=True)]]
    try:
        result = state[kind](case)
    except Exception as exc:  # noqa: BLE001 - recorded outcome
        return error_payload(exc)
    if kind == "card":
        return rust_card_payload(target, result)
    if kind == "macro":
        return macro_payload(result)
    if kind == "passive":
        return passive_payload(result["model"], result["subckt"], result["internal_nodes"],
                               result["resistors"], result["capacitors"])
    raise ValueError(kind)


def check_chunk(target: str, cases: list[dict], digests: list[str]) -> dict:
    """Compare one chunk; never raises on a mismatch (records index + kind)."""
    out = {"ok": 0, "errors": 0, "mismatches": [], "kinds": {}}
    for case in cases:
        index = case["index"]
        try:
            payload = rust_payload(target, case)
        except Exception as exc:  # noqa: BLE001 - harness failure; type only (D12)
            out["mismatches"].append((index, f"{case['kind']}: harness {type(exc).__name__}"))
            continue
        ok_kind = out["kinds"].setdefault(case["kind"], [0, 0])
        if digest(payload) != digests[index]:
            out["mismatches"].append((index, f"{case['kind']}/{case['group']}"))
            continue
        is_error = payload[0] == "error" or (
            payload[0] == "expr" and any(o[0] == "err" for o in payload[1]))
        out["errors" if is_error else "ok"] += 1
        ok_kind[1 if is_error else 0] += 1
    return out


# ==========================================================================
# Driver
# ==========================================================================


def _delivery_dir(kind: str) -> str:
    from circuitopt.pdk.compiled import SKY130_BUNDLED_CARD_DIR
    from circuitopt.toolchain import (
        gpdk045_model_dir,
        pdk_root,
        tsmc28_model_dir,
        tsmc65_model_dir,
    )

    return str({"pdk_root": pdk_root, "tsmc28": tsmc28_model_dir,
                "tsmc65:2.5V": lambda: tsmc65_model_dir("2.5V"),
                "tsmc65:3.3V": lambda: tsmc65_model_dir("3.3V"),
                "gpdk045": gpdk045_model_dir,
                "sky130": lambda: SKY130_BUNDLED_CARD_DIR}[kind]())


def load(target: str):
    """``(meta, cases)`` or ``None`` when the frozen files are absent."""
    meta_path = DIGEST_DIR / f"{target}.json"
    cases_path = DIGEST_DIR / f"{target}.cases.pkl"
    if not meta_path.is_file() or not cases_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("format") != FORMAT:
        raise SystemExit(f"{meta_path}: unsupported format {meta.get('format')!r}")
    with cases_path.open("rb") as handle:
        cases = pickle.load(handle)  # noqa: S301 - local file this tool's baseline wrote
    if len(cases) != len(meta["digests"]):
        raise SystemExit(f"{target}: case/digest count mismatch")
    return meta, cases


def delivery_present(meta: dict) -> bool:
    for kind, filename in meta.get("required_files", ()):
        try:
            if not os.path.isfile(os.path.join(_delivery_dir(kind), filename)):
                return False
        except Exception:  # noqa: BLE001 - unconfigured delivery
            return False
    return True


def check_target(target: str, meta: dict, cases: list[dict], workers: int, chunk: int) -> dict:
    digests = meta["digests"]
    chunks = [cases[i:i + chunk] for i in range(0, len(cases), chunk)]
    total = {"ok": 0, "errors": 0, "mismatches": [], "kinds": {}}

    def merge(part):
        total["ok"] += part["ok"]
        total["errors"] += part["errors"]
        total["mismatches"].extend(part["mismatches"])
        for kind, (ok, err) in part["kinds"].items():
            slot = total["kinds"].setdefault(kind, [0, 0])
            slot[0] += ok
            slot[1] += err

    if workers <= 1:
        for part in chunks:
            merge(check_chunk(target, part, digests))
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(check_chunk, target, part, digests) for part in chunks]
            for future in cf.as_completed(futures):
                merge(future.result())
    total["mismatches"].sort()
    return total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pdk", choices=(*TARGETS, "all"), default="all")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--chunk", type=int, default=400)
    args = parser.parse_args(argv)

    targets = TARGETS if args.pdk == "all" else (args.pdk,)
    failed = False
    checked = 0
    t0 = time.perf_counter()
    for target in targets:
        loaded = load(target)
        if loaded is None:
            print(f"{target}: SKIPPED (no frozen baseline in {DIGEST_DIR})")
            continue
        meta, cases = loaded
        if not delivery_present(meta):
            print(f"{target}: SKIPPED (delivery not present)")
            continue
        t1 = time.perf_counter()
        r = check_target(target, meta, cases, args.workers, args.chunk)
        checked += 1
        kinds = ", ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(r["kinds"].items()))
        print(f"{target}: cases={len(cases)} match={r['ok'] + r['errors']} "
              f"(results={r['ok']} error-outcomes={r['errors']}) "
              f"mismatches={len(r['mismatches'])} [{kinds}] "
              f"time={time.perf_counter() - t1:.1f}s")
        for index, what in r["mismatches"][:_MAX_REPORTED]:
            print(f"   MISMATCH case={index}: {what}")
        if len(r["mismatches"]) > _MAX_REPORTED:
            print(f"   ... {len(r['mismatches']) - _MAX_REPORTED} more")
        failed |= bool(r["mismatches"])
    status = "FAIL" if failed else ("PASS" if checked else "NOTHING CHECKED")
    print(f"TOTAL targets={checked} time={time.perf_counter() - t0:.1f}s {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
