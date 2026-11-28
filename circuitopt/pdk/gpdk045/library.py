"""In-process elaboration of the Cadence GPDK045 Spectre MOS model library.

GPDK045 ships each MOS as an ``inline subckt`` (``g45n1svt`` ...) that wraps a
30-bin BSIM4 4.3 card plus a poly gate resistor. Process corners are
``parameters`` sections (``tt``/``ff``/``ss``/``fs``/``sf``/``mc``, suffixed per
flavour) that set the ``dvth0_n``/``tox_n``/... deltas the cards reference, and
statistics come from two places:

* ``process``: 24 global gaussians (``random1`` ... in section ``stat``) that the
  ``mc*`` sections fold into the corner deltas;
* ``mismatch``: two per-instance gaussians that every wrapper names ``misa1``
  and ``misa2`` and turns into Pelgrom-scaled Vth/L/W/tox shifts.

This module evaluates those expressions with the project's sandboxed
expression evaluator and returns one flat numeric BSIM4 card plus its instance
parameters. It never launches a simulator and never writes model data to disk.

Known approximations, all documented in ``docs/gpdk045.md``:

* the cards declare ``version=4.3``; they are evaluated with the bundled
  BSIM4.5 equations (the 4.3 -> 4.5 changes do not touch parameters these cards
  set to non-default values);
* the wrapper's gate resistor ``xrg`` (salicided poly, ~15 ohm/sq, typically
  tens to a few hundred ohms) is omitted, so its thermal noise and the RC it
  forms with Cgg are not modelled;
* Spectre-only card keys (``minr``, ``mbewl``, ``mvtwl``) are dropped;
* the cards set ``wpemod=1``, but well-proximity effect only exists from BSIM4.5
  on and Spectre does not apply it to these 4.3 cards, so ``wpemod`` is forced
  to 0 here.

Instance geometry follows the Virtuoso ``nmos1v``/``pmos1v`` CDF by default
(``layout="virtuoso"``): the CDF netlists its own ``sa``/``sb``/``sd`` and
diffusion areas/perimeters, which override the wrapper's defaults. The wrapper
defaults put ``sa = sb = saref`` (no LOD stress); the CDF's 140 nm diffusion
extension raises Vth of a narrow single-finger NMOS by ~15-20 mV.
``layout="wrapper"`` keeps the deck's own defaults.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, NamedTuple

from ...compact_models.bsim4 import (
    Bsim4CardCache,
    Bsim4CardCacheInfo,
    Bsim4InstanceCard,
    Bsim4ModelCard,
    Bsim4SourceFingerprint,
    make_bsim4_card_cache_key,
)
from ...spice.expressions import (
    EvaluationScope,
    SpiceExpressionError,
    expression_symbols,
)
from ...spice.spectre_models import (
    SpectreModelLibrary,
    SpectreSubckt,
    parse_spectre_model_library,
)
from ...toolchain import gpdk045_model_dir
from ..instance_overrides import normalize_instance_overrides


GPDK045_CORNERS = ("tt", "ff", "ss", "fs", "sf", "mc")
GPDK045_CORE_VDD = 1.1
_MODEL_FILE = "gpdk045_mos.scs"
_BIN_PARAMETERS = ("lmin", "lmax", "wmin", "wmax")
# Keys Spectre's BSIM4 accepts but the Berkeley BSIM4 parameter table does not.
# ``mbewl``/``mvtwl`` only feed Spectre's built-in mismatch model, which every
# GPDK045 card disables with ``mismatchmod=0`` (checked in ``_build``); the
# deck's mismatch is the explicit ``misa1``/``misa2`` expression path instead.
_SPECTRE_ONLY = frozenset({"type", "minr", "mbewl", "mvtwl", "mismatchmod"})
# Symbols ``_build`` sets per device instance; anything depending on them (or
# on an instance override) must be re-evaluated for every geometry.
_INSTANCE_SYMBOLS = frozenset({"w", "l", "nf", "m", "multi", "misa1", "misa2"})


GPDK045_LAYOUTS = ("virtuoso", "wrapper")
# (sa = sb, sd) the Virtuoso CDF netlists, per gate oxide (reference manual,
# section 21 datasheets): 1.1 V devices 140/160 nm, 1.8 V devices 150/180 nm.
_VIRTUOSO_DIFFUSION_M = {"1": (140e-9, 160e-9), "2": (150e-9, 180e-9)}


def normalize_layout(layout: str) -> str:
    key = str(layout).strip().lower()
    if key not in GPDK045_LAYOUTS:
        raise Gpdk045ModelError(
            f"unknown GPDK045 layout {layout!r}; expected one of {GPDK045_LAYOUTS}")
    return key


def virtuoso_diffusion(subckt: str, width_m: float, nf: int) -> dict[str, float]:
    """Instance parameters the Virtuoso MOS CDF netlists for ``subckt``.

    ``sa``/``sb`` are the outer diffusion lengths, ``sd`` the spacing between
    fingers. Areas and perimeters are whole diffusion rectangles (``permod=1``
    counts the gate edge): ``nf=1`` gives ``as = w*sa`` and ``ps = 2*(w+sa)``
    as in the datasheets. With an even ``nf`` the source takes both outer
    diffusions, so the drain has the smaller area, as the manual states.
    ``nrs``/``nrd`` (``sa/w`` on the datasheets) only enter with ``rdsmod``
    or ``rgeomod`` non-zero, which these cards leave at 0.
    """
    sa, sd = _VIRTUOSO_DIFFUSION_M[subckt[4]]
    fw = width_m / nf
    if nf % 2:
        inner = (nf - 1) // 2
        src = drn = (1, inner)
    else:
        src, drn = (2, nf // 2 - 1), (0, nf // 2)

    def area(outer, inner):
        return fw * (outer * sa + inner * sd)

    def perim(outer, inner):
        return 2 * outer * (fw + sa) + 2 * inner * (fw + sd)

    return {
        "sa": sa, "sb": sa, "sd": sd,
        "as": area(*src), "ad": area(*drn),
        "ps": perim(*src), "pd": perim(*drn),
        "nrs": sa / fw, "nrd": sa / fw,
    }


class Gpdk045ModelError(ValueError):
    """The local GPDK045 delivery cannot produce the requested MOS card."""


class Gpdk045Device(NamedTuple):
    """One supported GPDK045 MOS: wrapper subckt, polarity, section suffix."""

    subckt: str
    polarity: str
    suffix: str


# Section suffix -> (nmos wrapper, pmos wrapper). ``None`` = not shipped.
_FLAVOURS: dict[str, tuple[str, str | None, str | None]] = {
    "svt": ("", "g45n1svt", "g45p1svt"),
    "hvt": ("_hvt", "g45n1hvt", "g45p1hvt"),
    "lvt": ("_lvt", "g45n1lvt", "g45p1lvt"),
    "na": ("_na", "g45n1nvt", None),
    "18": ("_18", "g45n2svt", "g45p2svt"),
    "na18": ("_na18", "g45n2nvt", None),
}

# Virtuoso library cell names (what a schematic uses) -> flavour.
_CELL_FLAVOUR = {
    "1v": "svt", "1v_hvt": "hvt", "1v_lvt": "lvt", "1v_nat": "na",
    "2v": "18", "2v_nat": "na18",
}
# Short polarity-style names -> flavour.
_SHORT_FLAVOUR = {
    "": "svt", "_svt": "svt", "_hvt": "hvt", "_lvt": "lvt", "_na": "na",
    "_nat": "na", "_18": "18", "18": "18", "_na18": "na18",
}


def _device_table() -> dict[str, Gpdk045Device]:
    table: dict[str, Gpdk045Device] = {}
    for flavour, (suffix, nsub, psub) in _FLAVOURS.items():
        for polarity, subckt in (("nmos", nsub), ("pmos", psub)):
            if subckt is None:
                continue
            device = Gpdk045Device(subckt, polarity, suffix)
            table[subckt] = device
            for short, short_flavour in _SHORT_FLAVOUR.items():
                if short_flavour == flavour:
                    table[f"{polarity}{short}"] = device
            for cell, cell_flavour in _CELL_FLAVOUR.items():
                if cell_flavour == flavour:
                    table[f"{polarity}{cell}"] = device
    return table


_DEVICES = _device_table()


def supported_models() -> tuple[str, ...]:
    """Every model name a binding may use (short, Virtuoso cell, Spectre subckt)."""
    return tuple(sorted(_DEVICES))


def normalize_model(model: str) -> Gpdk045Device:
    key = str(model).strip().lower()
    key = {"n": "nmos", "nfet": "nmos", "p": "pmos", "pfet": "pmos"}.get(key, key)
    try:
        return _DEVICES[key]
    except KeyError as exc:
        raise Gpdk045ModelError(
            f"unknown GPDK045 model {model!r}; expected one of "
            f"{supported_models()}") from exc


def normalize_corner(corner: str) -> str:
    key = str(corner).strip().lower()
    if key == "nom":
        key = "tt"
    if key not in GPDK045_CORNERS:
        raise Gpdk045ModelError(
            f"unknown GPDK045 corner {corner!r}; expected one of {GPDK045_CORNERS}")
    return key


@dataclass(frozen=True)
class Gpdk045Card:
    """One fully numeric GPDK045 MOS model/instance pair."""

    polarity: str
    subckt: str
    corner: str
    temperature_c: float
    bin_name: str
    model_parameters: Mapping[str, float]
    instance_parameters: Mapping[str, float]

    def to_bsim4_cards(self) -> tuple[Bsim4ModelCard, Bsim4InstanceCard]:
        return (
            Bsim4ModelCard(
                polarity=1 if self.polarity == "nmos" else -1,
                parameters=self.model_parameters,
                version=4.5,
            ),
            Bsim4InstanceCard(self.instance_parameters),
        )


Gpdk045CardCacheInfo = Bsim4CardCacheInfo


def _model_path(path: str | None = None) -> str:
    candidate = path or os.path.join(gpdk045_model_dir(), _MODEL_FILE)
    candidate = os.path.abspath(os.path.expanduser(candidate))
    if not os.path.isfile(candidate):
        raise Gpdk045ModelError(
            f"GPDK045 Spectre model not found: {candidate}; set "
            "GPDK045_MODEL_DIR/GPDK045_PDK_ROOT or link the delivery under PDK/gpdk045")
    return candidate


def _frozen_items(values: Mapping[str, float] | None) -> tuple[tuple[str, float], ...]:
    items = []
    for name, value in (values or {}).items():
        number = float(value)
        if not math.isfinite(number):
            raise Gpdk045ModelError(f"statistical value {name!r} must be finite")
        items.append((str(name).lower(), number))
    return tuple(sorted(items))


class Gpdk045Library:
    """Parsed ``gpdk045_mos.scs`` with cached per-corner global scopes."""

    def __init__(self, path: str | None = None):
        self.path = _model_path(path)
        self._library: SpectreModelLibrary = parse_spectre_model_library(self.path)
        self._source = Bsim4SourceFingerprint.from_path(self.path)
        self._scopes: dict[tuple, EvaluationScope] = {}
        self._lock = threading.RLock()
        # Geometry-independent bin parameters per (global scope, subckt, bin):
        # ~98% of a GPDK045 bin's 280 expressions read only corner/temperature
        # globals, so an optimizer sweeping W/L re-evaluates just the rest.
        self._invariant_values: dict[tuple, dict[str, float]] = {}
        self._instance_dependent: dict[tuple, frozenset[str]] = {}
        self._card_cache = Bsim4CardCache[
            tuple[Gpdk045Card, Bsim4ModelCard, Bsim4InstanceCard]
        ](maxsize=4096)
        stat = self._library.sections.get("stat")
        self.process_variables: tuple[str, ...] = tuple(
            name.lower() for block in (stat.statistics if stat else ())
            for name in block.process)

    # -- elaboration -------------------------------------------------------
    def _load_section(self, scope: EvaluationScope, name: str, seen: set[str]) -> None:
        name = name.lower()
        if name in seen:
            return
        seen.add(name)
        section = self._library.section(name)
        for kind, payload in section.order:
            if kind == "parameters":
                for key, expression in payload.items():
                    scope.define(key, expression)
            elif kind == "include":
                filename, included = payload
                if os.path.basename(filename) != _MODEL_FILE or included is None:
                    continue
                self._load_section(scope, included, seen)

    def _global_scope(
        self,
        corner: str,
        suffix: str,
        temperature_c: float,
        process: tuple[tuple[str, float], ...],
    ) -> EvaluationScope:
        key = (corner, suffix, temperature_c, process)
        with self._lock:
            scope = self._scopes.get(key)
            if scope is None:
                scope = EvaluationScope(values={"temp": temperature_c})
                seen: set[str] = set()
                if "stat" in self._library.sections:
                    self._load_section(scope, "stat", seen)
                try:
                    self._load_section(scope, f"{corner}{suffix}", seen)
                except KeyError as exc:
                    raise Gpdk045ModelError(str(exc)) from exc
                unknown = [name for name, _ in process
                           if name not in self.process_variables]
                if unknown:
                    raise Gpdk045ModelError(
                        f"unknown GPDK045 process variables {unknown}; expected "
                        f"names from {self.process_variables}")
                for name, value in process:
                    scope.set_value(name, value)
                if len(self._scopes) > 256:
                    self._scopes.clear()
                self._scopes[key] = scope
            return scope

    def _subckt(self, device: Gpdk045Device) -> SpectreSubckt:
        for section in self._library.sections.values():
            if device.subckt in section.subckts:
                return section.subckts[device.subckt]
        raise Gpdk045ModelError(f"GPDK045 deck has no subckt {device.subckt!r}")

    def _geometry_dependent_locals(self, subckt: SpectreSubckt,
                                   overrides: frozenset[str]) -> frozenset[str]:
        """Subckt parameters whose value depends on the instance geometry."""
        key = (subckt.name, overrides)
        found = self._instance_dependent.get(key)
        if found is None:
            local = {name.lower(): expr for name, expr in subckt.parameters.items()}
            dependent = set(_INSTANCE_SYMBOLS) | set(overrides)
            changed = True
            while changed:
                changed = False
                for name, expression in local.items():
                    if name in dependent:
                        continue
                    symbols = expression_symbols(expression)
                    if symbols is None or symbols & dependent:
                        dependent.add(name)
                        changed = True
            found = frozenset(dependent)
            self._instance_dependent[key] = found
        return found

    def _bin_parameters(self, subckt: SpectreSubckt, chosen, scope: EvaluationScope,
                        scope_key: tuple, dependent: frozenset[str]) -> dict[str, float]:
        """Evaluate a bin's parameters, reusing the geometry-independent ones.

        An expression is reused only when every free symbol it reads is
        either a global (fixed by ``scope_key``) or a subckt parameter that
        does not depend on the instance, so the cached value is exactly what
        ``scope.evaluate`` would return.
        """
        cache_key = (scope_key, subckt.name, chosen.index, dependent)
        with self._lock:
            invariant = self._invariant_values.get(cache_key)
            fresh = invariant is None
            if fresh:
                invariant = {}
        parameters = {}
        for name, expression in chosen.parameters.items():
            key = name.lower()
            if key in _SPECTRE_ONLY and key != "mismatchmod":
                continue
            value = invariant.get(key)
            if value is None:
                value = scope.evaluate(expression)
                if fresh:
                    symbols = expression_symbols(expression)
                    if symbols is not None and not symbols & dependent:
                        invariant[key] = value
            if key == "mismatchmod":
                if value != 0:
                    raise Gpdk045ModelError(
                        f"{subckt.name} enables Spectre's built-in mismatchmod, "
                        "which the Berkeley BSIM4 backend does not implement")
                continue
            parameters[key] = value
        if fresh:
            with self._lock:
                if len(self._invariant_values) > 4096:
                    self._invariant_values.clear()
                self._invariant_values.setdefault(cache_key, invariant)
        return parameters

    @staticmethod
    def _select_bin(subckt: SpectreSubckt, scope: EvaluationScope,
                    width_m: float, length_m: float):
        if len(subckt.models) != 1:
            raise Gpdk045ModelError(
                f"{subckt.name} must define exactly one binned model")
        model = subckt.models[0]
        half_open, inclusive = [], []
        # Bounds are evaluated lazily, in the order a miss is most likely
        # (lmin, lmax, wmin, wmax), and a bin is dropped at its first failing
        # bound: most of the ~30 bins fail on L, so this evaluates a fraction
        # of the 4x30 bound expressions per geometry. A bin is accepted only
        # after all four bounds evaluate and pass, as before.
        for model_bin in model.bins:
            params = model_bin.parameters
            if any(name not in params for name in _BIN_PARAMETERS):
                continue
            lmin = scope.evaluate(params["lmin"])
            if length_m < lmin:
                continue
            lmax = scope.evaluate(params["lmax"])
            if length_m > lmax:
                continue
            wmin = scope.evaluate(params["wmin"])
            if width_m < wmin:
                continue
            wmax = scope.evaluate(params["wmax"])
            if width_m > wmax:
                continue
            inclusive.append(model_bin)
            if length_m < lmax and width_m < wmax:
                half_open.append(model_bin)
        chosen = half_open or inclusive
        if len(chosen) != 1:
            raise Gpdk045ModelError(
                f"{subckt.name}: W={width_m:g} m L={length_m:g} m selects "
                f"{len(chosen)} bins; expected exactly one (outside the model's "
                "geometry range?)")
        return model, chosen[0]

    def _build(
        self,
        device: Gpdk045Device,
        *,
        width_um: float,
        length_um: float,
        nf: int,
        mult: int,
        corner: str,
        temperature_c: float,
        mismatch: tuple[float, float],
        process: tuple[tuple[str, float], ...],
        layout: str = "virtuoso",
        overrides: tuple[tuple[str, float], ...] = (),
    ) -> Gpdk045Card:
        subckt = self._subckt(device)
        parent = self._global_scope(corner, device.suffix, temperature_c, process)
        scope = EvaluationScope(parent=parent)
        for name, expression in subckt.parameters.items():
            scope.define(name, expression)
        scope.set_value("w", width_um * 1e-6)
        scope.set_value("l", length_um * 1e-6)
        scope.set_value("nf", nf)
        # Spectre's subckt multiplicity: replicates the device and enters the
        # Pelgrom area factor ``geo_fac = 1/sqrt(m*nf*L*W)``.
        scope.set_value("m", mult)
        scope.set_value("multi", mult)
        scope.set_value("misa1", mismatch[0])
        scope.set_value("misa2", mismatch[1])
        for name, value in overrides:
            scope.set_value(name, value)

        mos = [inst for inst in subckt.instances
               if any(inst.master.lower() == model.name.lower() for model in subckt.models)]
        if len(mos) != 1:
            raise Gpdk045ModelError(
                f"{subckt.name} must instantiate exactly one MOS model")
        try:
            instance = {name.lower(): scope.evaluate(expression)
                        for name, expression in mos[0].parameters.items()}
            if layout == "virtuoso":
                overridden = {name for name, _ in overrides}
                instance.update({
                    key: value for key, value in virtuoso_diffusion(
                        subckt.name, instance["w"], int(instance["nf"])).items()
                    if key not in overridden})
            model, chosen = self._select_bin(
                subckt, scope, instance["w"] / instance["nf"], instance["l"])
            dependent = self._geometry_dependent_locals(
                subckt, frozenset(name.lower() for name, _ in overrides))
            parameters = self._bin_parameters(
                subckt, chosen, scope,
                (corner, device.suffix, temperature_c, process), dependent)
            # WPE is a BSIM4.5 feature; Spectre does not apply it to these
            # version-4.3 cards, while the 4.5 backend would.
            if "wpemod" in parameters:
                parameters["wpemod"] = 0.0
        except SpiceExpressionError as exc:
            raise Gpdk045ModelError(f"{subckt.name}: {exc}") from exc
        model_type = chosen.parameters.get("type", "").strip().lower()
        expected = "n" if device.polarity == "nmos" else "p"
        if model_type != expected:
            raise Gpdk045ModelError(
                f"{subckt.name} bin {chosen.index} is type {model_type!r}, "
                f"expected {expected!r}")
        return Gpdk045Card(
            polarity=device.polarity,
            subckt=subckt.name,
            corner=corner,
            temperature_c=temperature_c,
            bin_name=f"{model.name}.{chosen.index}",
            model_parameters=MappingProxyType(parameters),
            instance_parameters=MappingProxyType(instance),
        )

    # -- public API --------------------------------------------------------
    def device_cards(
        self,
        polarity: str,
        *,
        pdk: str = "gpdk045",
        model: str | None = None,
        section: str | None = None,
        bin_selector: str = "auto",
        width_um: float,
        length_um: float,
        nf: int = 1,
        mult: int = 1,
        corner: str = "tt",
        temperature_c: float = 27.0,
        mismatch: tuple[float, float] = (0.0, 0.0),
        process: Mapping[str, float] | None = None,
        layout: str = "virtuoso",
        instance: Mapping[str, float | str] | None = None,
    ) -> tuple[Gpdk045Card, Bsim4ModelCard, Bsim4InstanceCard]:
        pdk = str(pdk).strip().lower()
        if pdk != "gpdk045":
            raise Gpdk045ModelError(f"GPDK045 card cannot serve PDK {pdk!r}")
        device = normalize_model(model or polarity)
        if device.polarity != str(polarity).lower():
            raise Gpdk045ModelError(
                f"binding model {model!r} is {device.polarity}, which conflicts "
                f"with polarity {polarity!r}")
        corner = normalize_corner(corner)
        layout = normalize_layout(layout)
        overrides = normalize_instance_overrides(
            instance,
            allowed=self._subckt(device).parameters,
            error=Gpdk045ModelError,
            where=device.subckt)
        section = str(section if section is not None else corner).strip().lower()
        if section != "inherit" and normalize_corner(section) != corner:
            raise Gpdk045ModelError(
                f"binding section {section!r} conflicts with corner {corner!r}")
        bin_selector = str(bin_selector).strip() or "auto"
        width_um, length_um = float(width_um), float(length_um)
        nf, mult = int(nf), int(mult)
        temperature_c = float(temperature_c)
        if not (math.isfinite(width_um) and math.isfinite(length_um)) \
                or width_um <= 0 or length_um <= 0:
            raise Gpdk045ModelError("GPDK045 width and length must be positive")
        if nf < 1 or mult < 1:
            raise Gpdk045ModelError("GPDK045 nf and mult must be positive integers")
        mismatch = (float(mismatch[0]), float(mismatch[1]))
        if not all(math.isfinite(value) for value in mismatch):
            raise Gpdk045ModelError("GPDK045 mismatch values must be finite")
        process_items = _frozen_items(process)
        if process_items and corner != "mc":
            raise Gpdk045ModelError(
                "GPDK045 process variables only apply to the 'mc' corner")

        key = make_bsim4_card_cache_key(
            source=self._source,
            pdk=pdk,
            model=device.subckt,
            section=section,
            bin_selector=bin_selector,
            width_um=width_um,
            length_um=length_um,
            nf=nf,
            mult=mult,
            temperature_c=temperature_c,
            corner=corner,
            extra={"misa1": mismatch[0], "misa2": mismatch[1],
                   "layout": layout, **dict(process_items),
                   **{f"inst.{name}": value for name, value in overrides}},
        )

        def build():
            card = self._build(
                device,
                width_um=width_um,
                length_um=length_um,
                nf=nf,
                mult=mult,
                corner=corner,
                temperature_c=temperature_c,
                mismatch=mismatch,
                process=process_items,
                layout=layout,
                overrides=overrides,
            )
            if key.bin != "auto" and card.bin_name.lower() != key.bin:
                raise Gpdk045ModelError(
                    f"requested bin {bin_selector!r}, resolved {card.bin_name!r}")
            return (card, *card.to_bsim4_cards())

        return self._card_cache.get_or_create(key, build)

    def card_cache_info(self) -> Gpdk045CardCacheInfo:
        return self._card_cache.cache_info()

    def clear_card_cache(self) -> None:
        self._card_cache.clear()


_LIBRARIES: dict[tuple[str, int, int], Gpdk045Library] = {}
_LIBRARIES_LOCK = threading.Lock()


def load_gpdk045_library(path: str | None = None) -> Gpdk045Library:
    """Load/cache the local library by absolute path, mtime, and size."""
    resolved = _model_path(path)
    stat = os.stat(resolved)
    key = (resolved, stat.st_mtime_ns, stat.st_size)
    with _LIBRARIES_LOCK:
        library = _LIBRARIES.get(key)
        if library is None:
            library = Gpdk045Library(resolved)
            _LIBRARIES.clear()
            _LIBRARIES[key] = library
        return library
