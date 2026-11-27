"""Explicit MOS instance-parameter overrides copied from a simulator netlist.

A Virtuoso schematic netlists layout-dependent instance parameters (``sa``,
``sb``, ``sd``, ``spa``, ``as`` ...) computed by the PDK's CDF callbacks. The
model decks only carry reference defaults for them, so a binding may pass the
netlisted values through verbatim.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

from ..spice.expressions import EvaluationScope, SpiceExpressionError

# Geometry the binding already sets through W/L/NF/mult.
RESERVED_INSTANCE_KEYS = frozenset({"w", "l", "nf", "m", "multi", "mult"})


def normalize_instance_overrides(
    values: Mapping[str, float | str] | None,
    *,
    allowed: Iterable[str],
    error: type[Exception],
    where: str,
) -> tuple[tuple[str, float], ...]:
    """Validate and freeze overrides as sorted ``(lower-case name, float)``.

    Values may be numbers or SPICE number strings (``"75.0n"``). Names must be
    parameters of the device macro/wrapper, so a typo fails instead of being
    silently ignored.
    """
    if not values:
        return ()
    if not isinstance(values, Mapping):
        raise error(f"{where}: instance overrides must be a mapping of name -> value")
    allowed = {str(name).lower() for name in allowed}
    items: dict[str, float] = {}
    for raw_name, raw_value in values.items():
        name = str(raw_name).strip().lower()
        if name in RESERVED_INSTANCE_KEYS:
            raise error(f"{where}: instance parameter {name!r} is set through "
                        "the binding's W/L/NF/mult, not overrides")
        if name not in allowed:
            raise error(f"{where}: {name!r} is not a parameter of this device")
        if name in items:
            raise error(f"{where}: instance parameter {name!r} given twice")
        try:
            number = (EvaluationScope().evaluate(raw_value)
                      if isinstance(raw_value, str) else float(raw_value))
        except (SpiceExpressionError, TypeError, ValueError) as exc:
            raise error(f"{where}: instance parameter {name!r}={raw_value!r} "
                        "is not a number") from exc
        if not math.isfinite(number):
            raise error(f"{where}: instance parameter {name!r} must be finite")
        items[name] = float(number)
    return tuple(sorted(items.items()))
