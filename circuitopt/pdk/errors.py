"""Per-PDK model error classes (all :class:`ValueError` subclasses).

The compiled PDK core (``circuitopt_core.CompiledPdk``) raises plain
``ValueError`` with the adapter's message; :mod:`circuitopt.pdk.compiled`
re-raises it as the class of the PDK that was asked, so ``except`` clauses and
``pytest.raises`` written against these classes keep working.
"""
from __future__ import annotations


class Freepdk45ModelError(ValueError):
    """A local FreePDK45 card cannot be loaded as a native BSIM4 device."""


class Sky130ModelError(ValueError):
    """A resolved SKY130 card cannot be loaded as a native BSIM4 device."""


class Tsmc28ModelError(ValueError):
    """The local TSMC28HPC+ delivery cannot produce the requested core MOS."""


class Tsmc65ModelError(ValueError):
    """The local TSMC65N delivery cannot produce the requested core MOS."""


class Gpdk045ModelError(ValueError):
    """The local GPDK045 delivery cannot produce the requested MOS card."""


class Gpdk045PassiveError(Gpdk045ModelError):
    """A GPDK045 passive cannot be expanded as requested."""


__all__ = [
    "Freepdk45ModelError",
    "Gpdk045ModelError",
    "Gpdk045PassiveError",
    "Sky130ModelError",
    "Tsmc28ModelError",
    "Tsmc65ModelError",
]
