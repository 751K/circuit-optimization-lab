"""GPDK045 resistors and MIM capacitor, expanded into linear R/C networks.

The Spectre deck describes each passive as a subcircuit of ``bsource``
resistors, capacitors and (for the MIM capacitor) series parasitics, e.g. the
high-resistance poly ``g45rnspp``: two contact resistances, four body segments
and five distributed capacitors to the substrate terminal. This module
evaluates one such subcircuit for a corner/temperature/geometry and returns the
primitive elements, so the circuit loader can stamp them as ordinary
``resistors``/``capacitors`` with internal nodes.

Evaluation is at zero bias: every ``v(a,b)`` term in a ``bsource`` expression
is taken as 0, i.e. the resistor's small voltage coefficient is dropped (for the
poly resistors it moves R by well under 0.2 %; see ``docs/gpdk045.md``).
Series inductors (a few pH in the MIM model) are treated as shorts.
"""
from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Mapping

from ...spice.expressions import EvaluationScope, SpiceExpressionError
from ...spice.spectre_models import (
    SpectreModelLibrary,
    SpectreSubckt,
    parse_spectre_model_library,
    split_assignments,
)
from ...toolchain import gpdk045_model_dir
from .library import Gpdk045ModelError, normalize_corner

_TOP_FILE = "gpdk045.scs"
_FILES = {"resistor": "gpdk045_resistor.scs", "mimcap": "gpdk045_mimcap.scs"}
_VOLTAGE_CALL = re.compile(r"\bv\s*\([^()]*\)", re.IGNORECASE)

# Virtuoso library cell -> model subckt, read from the cells' OA schematics.
# The ``_2`` cells are two-pin symbols of the same model.
_CELL_TO_SUBCKT = {
    "resnwsti": "g45rnws", "resnwoxide": "g45rnwo",
    "ressndiff": "g45rsnd", "resspdiff": "g45rspd",
    "ressnpoly": "g45rsnp", "ressppoly": "g45rspp",
    "resnsndiff": "g45rnsnd", "resnspdiff": "g45rnspd",
    "resnsnpoly": "g45rnsnp", "resnsppoly": "g45rnspp",
    **{f"resm{i}": f"g45rm{i}" for i in range(1, 12)},
    "mimcap": "g45cmim",
}
_CELL_TO_SUBCKT.update({f"{cell}_2": subckt for cell, subckt in list(_CELL_TO_SUBCKT.items())
                        if cell.startswith("res") and not cell.startswith("resm")})
# Diffusion and n-well resistors embed bias-dependent junction diodes to the
# body; they are mapped (so the error names the reason) but not expanded.
_DIODE_RESISTORS = frozenset({"g45rnws", "g45rnwo", "g45rsnd", "g45rspd",
                              "g45rnsnd", "g45rnspd"})
PASSIVE_MODELS = tuple(sorted(cell for cell, subckt in _CELL_TO_SUBCKT.items()
                              if subckt not in _DIODE_RESISTORS))


class Gpdk045PassiveError(Gpdk045ModelError):
    """A GPDK045 passive cannot be expanded as requested."""


@dataclass
class ExpandedPassive:
    """Primitive elements of one passive instance.

    Node names are either the caller's terminal nets or ``<name>.<node>``
    internal nodes listed in ``internal_nodes``.
    """

    model: str
    subckt: str
    internal_nodes: list[str] = field(default_factory=list)
    resistors: list[tuple[str, str, str, float]] = field(default_factory=list)
    capacitors: list[tuple[str, str, str, float]] = field(default_factory=list)

    @property
    def terminal_resistance(self) -> float:
        """End-to-end DC resistance between the first two ports."""
        return self._series_resistance()

    @property
    def total_capacitance(self) -> float:
        return sum(value for *_, value in self.capacitors)

    def _series_resistance(self) -> float:
        # The deck's resistor networks are simple chains; walk it.
        if not self.resistors:
            return 0.0
        graph: dict[str, list[tuple[str, float]]] = {}
        for _, a, b, value in self.resistors:
            graph.setdefault(a, []).append((b, value))
            graph.setdefault(b, []).append((a, value))
        ends = [node for node, edges in graph.items() if len(edges) == 1]
        if len(ends) != 2:
            return math.nan
        total, previous, node = 0.0, None, ends[0]
        while node != ends[1]:
            nxt = [(n, v) for n, v in graph[node] if n != previous]
            if len(nxt) != 1:
                return math.nan
            previous, (node, value) = node, nxt[0]
            total += value
        return total


def normalize_passive(model: str) -> tuple[str, str]:
    """Return ``(cell_or_subckt_name, subckt)`` for a binding name."""
    key = str(model).strip().lower()
    subckt = _CELL_TO_SUBCKT.get(key, key if key in set(_CELL_TO_SUBCKT.values()) else None)
    if subckt in _DIODE_RESISTORS:
        raise Gpdk045PassiveError(
            f"GPDK045 passive {model!r} ({subckt}) contains junction diodes to the "
            "body, which this adapter does not model; use a poly or metal resistor")
    if subckt is not None:
        return key, subckt
    raise Gpdk045PassiveError(
        f"unknown GPDK045 passive {model!r}; expected one of {PASSIVE_MODELS}")


def _corner_includes(top: SpectreModelLibrary) -> dict[str, dict[str, list[str]]]:
    """corner -> {file: [sections]} as the top-level ``gpdk045.scs`` wires it."""
    table: dict[str, dict[str, list[str]]] = {}
    for corner in ("tt", "ff", "ss", "fs", "sf", "mc"):
        section = top.sections.get(corner)
        if section is None:
            continue
        per_file: dict[str, list[str]] = {}
        for filename, included in section.includes:
            for key, name in _FILES.items():
                if os.path.basename(filename) == name and included:
                    per_file.setdefault(key, []).append(included)
        table[corner] = per_file
    return table


class Gpdk045PassiveLibrary:
    def __init__(self, model_dir: str | None = None):
        model_dir = os.path.abspath(os.path.expanduser(model_dir or gpdk045_model_dir()))
        paths = {key: os.path.join(model_dir, name) for key, name in
                 {"top": _TOP_FILE, **_FILES}.items()}
        missing = [path for path in paths.values() if not os.path.isfile(path)]
        if missing:
            raise Gpdk045PassiveError(
                f"GPDK045 passive model files not found: {missing}; set GPDK045_MODEL_DIR")
        self.model_dir = model_dir
        self._top = parse_spectre_model_library(paths["top"])
        self._decks = {key: parse_spectre_model_library(paths[key]) for key in _FILES}
        self._corners = _corner_includes(self._top)
        self._scopes: dict[tuple, EvaluationScope] = {}
        self._lock = threading.RLock()
        self.process_variables: frozenset[str] = frozenset(
            name.lower() for deck in self._decks.values()
            for section in deck.sections.values()
            for block in section.statistics for name in block.process)
        self.mismatch_variables: frozenset[str] = frozenset(
            name.lower() for deck in self._decks.values()
            for section in deck.sections.values()
            for block in section.statistics for name in block.mismatch)

    def _load(self, deck: SpectreModelLibrary, scope: EvaluationScope,
              section_name: str, seen: set) -> None:
        if (id(deck), section_name) in seen:
            return
        seen.add((id(deck), section_name))
        section = deck.section(section_name)
        for kind, payload in section.order:
            if kind == "parameters":
                for key, expression in payload.items():
                    scope.define(key, expression)
            elif kind == "include":
                filename, included = payload
                if included and os.path.basename(filename) == os.path.basename(deck.path):
                    self._load(deck, scope, included, seen)

    def _scope(self, corner: str, temperature_c: float,
               process: tuple[tuple[str, float], ...]) -> EvaluationScope:
        key = (corner, temperature_c, process)
        with self._lock:
            scope = self._scopes.get(key)
            if scope is None:
                if corner not in self._corners:
                    raise Gpdk045PassiveError(f"{_TOP_FILE} has no section {corner!r}")
                scope = EvaluationScope(values={"temp": temperature_c})
                seen: set = set()
                for key_file, sections in self._corners[corner].items():
                    for name in sections:
                        self._load(self._decks[key_file], scope, name, seen)
                for name, value in process:
                    scope.set_value(name, value)
                if len(self._scopes) > 64:
                    self._scopes.clear()
                self._scopes[key] = scope
            return scope

    def _subckt(self, subckt_name: str) -> tuple[SpectreSubckt, SpectreModelLibrary]:
        for deck in self._decks.values():
            for section in deck.sections.values():
                if subckt_name in section.subckts:
                    return section.subckts[subckt_name], deck
        raise Gpdk045PassiveError(f"GPDK045 deck has no passive subckt {subckt_name!r}")

    @staticmethod
    def _value(scope: EvaluationScope, expression: str, label: str) -> float:
        try:
            return scope.evaluate(_VOLTAGE_CALL.sub("0", expression))
        except SpiceExpressionError as exc:
            raise Gpdk045PassiveError(f"{label}: {exc}") from exc

    def expand(
        self,
        model: str,
        name: str,
        terminals: Mapping[str, str],
        *,
        width_um: float,
        length_um: float,
        mult: int = 1,
        corner: str = "tt",
        temperature_c: float = 27.0,
        process: Mapping[str, float] | None = None,
        mismatch: Mapping[str, float] | None = None,
    ) -> ExpandedPassive:
        """Expand one passive. ``terminals`` maps the subckt's port order
        (``"p"``, ``"n"``, optional ``"body"``) to circuit nets."""
        cell, subckt_name = normalize_passive(model)
        corner = normalize_corner(corner)
        if width_um <= 0 or length_um <= 0 or not (math.isfinite(width_um)
                                                   and math.isfinite(length_um)):
            raise Gpdk045PassiveError(f"{name}: w and l must be positive")
        if int(mult) != mult or mult < 1:
            raise Gpdk045PassiveError(f"{name}: mult must be a positive integer")
        process_items = tuple(sorted((str(k).lower(), float(v))
                                     for k, v in (process or {}).items()))
        unknown = [k for k, _ in process_items if k not in self.process_variables]
        if unknown:
            raise Gpdk045PassiveError(f"{name}: unknown process variables {unknown}")
        if process_items and corner != "mc":
            raise Gpdk045PassiveError(
                f"{name}: process variables only apply to the 'mc' corner")
        mismatch_items = {str(k).lower(): float(v) for k, v in (mismatch or {}).items()}
        unknown = [k for k in mismatch_items if k not in self.mismatch_variables]
        if unknown:
            raise Gpdk045PassiveError(f"{name}: unknown mismatch variables {unknown}")

        subckt, deck = self._subckt(subckt_name)
        ports = list(subckt.ports)
        wanted = ["p", "n", "body"][:len(ports)]
        missing = [key for key in wanted if key not in terminals]
        if missing:
            raise Gpdk045PassiveError(
                f"{name}: {subckt_name} has ports {ports}; missing terminal(s) {missing}")
        extra = set(terminals) - set(wanted)
        if extra:
            raise Gpdk045PassiveError(
                f"{name}: {subckt_name} has no terminal(s) {sorted(extra)}")
        port_net = {port: str(terminals[key]) for port, key in zip(ports, wanted)}

        scope = EvaluationScope(parent=self._scope(corner, float(temperature_c), process_items))
        for key, expression in subckt.parameters.items():
            scope.define(key, expression)
        scope.set_value("w", width_um * 1e-6)
        scope.set_value("l", length_um * 1e-6)
        scope.set_value("factor", 1.0)
        scope.set_value("mf", 1.0)       # multiplicity applied below, uniformly
        scope.set_value("trise", 0.0)
        for key, value in mismatch_items.items():
            scope.set_value(key, value)
        models = {m.name.lower(): m for m in subckt.models}

        # Union-find over the subckt's nodes so inductors can short them.
        parent: dict[str, str] = {}

        def find(node: str) -> str:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            # Keep a port as the representative so terminals keep their net.
            if rb in port_net and ra not in port_net:
                ra, rb = rb, ra
            parent[rb] = ra

        elements = []
        for inst in subckt.instances:
            master = inst.master.lower()
            if "__raw__" in inst.parameters:
                raise Gpdk045PassiveError(
                    f"{subckt_name}.{inst.name}: cannot parse {inst.parameters['__raw__']!r}")
            if len(inst.nodes) != 2:
                raise Gpdk045PassiveError(
                    f"{subckt_name}.{inst.name}: expected a two-terminal element")
            a, b = inst.nodes
            label = f"{subckt_name}.{inst.name}"
            if master == "inductor":
                union(a, b)
                continue
            if master in {"bsource", "resistor"}:
                value = self._value(scope, inst.parameters["r"], label)
                elements.append(("R", inst.name, a, b, value))
            elif master == "capacitor" or (
                    master in models and models[master].kind.lower() == "capacitor"):
                value = self._value(scope, inst.parameters["c"], label)
                if master in models:
                    card = models[master].bins[0].parameters
                    dt = float(temperature_c) - (
                        self._value(scope, card["tnom"], label) if "tnom" in card else 27.0)
                    tc1 = self._value(scope, card["tc1"], label) if "tc1" in card else 0.0
                    tc2 = self._value(scope, card["tc2"], label) if "tc2" in card else 0.0
                    value *= 1.0 + tc1 * dt + tc2 * dt * dt
                elements.append(("C", inst.name, a, b, value))
            else:
                raise Gpdk045PassiveError(
                    f"{label}: unsupported element master {inst.master!r}")

        def net(node: str) -> str:
            root = find(node)
            return port_net.get(root, f"{name}.{root}")

        out = ExpandedPassive(model=cell, subckt=subckt_name)
        for kind, inst_name, a, b, value in elements:
            na, nb = net(a), net(b)
            if na == nb:
                continue
            if not (math.isfinite(value) and value > 0):
                raise Gpdk045PassiveError(
                    f"{name}: {subckt_name}.{inst_name} evaluated to {value!r}; "
                    "geometry outside the model's range?")
            for node in (na, nb):
                if node.startswith(f"{name}.") and node not in out.internal_nodes:
                    out.internal_nodes.append(node)
            element = (f"{name}.{inst_name}", na, nb,
                       value / mult if kind == "R" else value * mult)
            (out.resistors if kind == "R" else out.capacitors).append(element)
        return out


_LIBRARIES: dict[tuple, Gpdk045PassiveLibrary] = {}
_LIBRARIES_LOCK = threading.Lock()


def load_gpdk045_passives(model_dir: str | None = None) -> Gpdk045PassiveLibrary:
    resolved = os.path.abspath(os.path.expanduser(model_dir or gpdk045_model_dir()))
    stamps = tuple(
        (name, os.stat(os.path.join(resolved, name)).st_mtime_ns)
        for name in (_TOP_FILE, *_FILES.values())
        if os.path.isfile(os.path.join(resolved, name)))
    key = (resolved, stamps)
    with _LIBRARIES_LOCK:
        library = _LIBRARIES.get(key)
        if library is None:
            library = Gpdk045PassiveLibrary(resolved)
            _LIBRARIES.clear()
            _LIBRARIES[key] = library
        return library
