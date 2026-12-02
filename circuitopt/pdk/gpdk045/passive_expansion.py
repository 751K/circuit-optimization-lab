"""GPDK045 resistor / MIM-capacitor expansion into primitive R/C elements.

The deck's passive subcircuits are elaborated by ``co-pdk``
(``CompiledPdk.expand_passive``); this module only shapes the result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from .. import compiled as _compiled
from ..errors import Gpdk045PassiveError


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


def expand_passive(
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
    compiled = _compiled.compiled_pdk("gpdk045")
    result = _compiled.call(
        Gpdk045PassiveError, compiled.expand_passive,
        str(model), str(name), {str(k): str(v) for k, v in terminals.items()},
        width_um=float(width_um), length_um=float(length_um), mult=float(mult),
        corner=str(corner), temperature_c=float(temperature_c),
        process=None if process is None else dict(process),
        mismatch=None if mismatch is None else dict(mismatch))
    return ExpandedPassive(
        model=result["model"],
        subckt=result["subckt"],
        internal_nodes=list(result["internal_nodes"]),
        resistors=[tuple(r) for r in result["resistors"]],
        capacitors=[tuple(c) for c in result["capacitors"]],
    )


__all__ = ["ExpandedPassive", "expand_passive"]
