"""In-process elaboration of the licensed TSMC65N MOS model library.

The adapter reads the local HSPICE delivery and returns one flat numeric
BSIM4.5 card plus its numeric instance parameters. It never launches ngspice and
never writes foundry parameter data to disk.
"""
from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, NamedTuple

from ...compact_models.bsim4 import (
    Bsim4CardCache,
    Bsim4CardCacheInfo,
    Bsim4SourceFingerprint,
    make_bsim4_card_cache_key,
)
from ...spice import (
    ElaboratedLibrary,
    SpiceElaborationError,
    Statement,
    elaborate_library,
)
from ...spice.expressions import UnknownSymbolError
from ...spice.parser import parse_spice_library_text
from ...spice.cache import load_cached_spice_library
from ...toolchain import tsmc65_model_dir


TSMC65_CORNERS = ("tt", "ss", "ff", "sf", "fs")
TSMC65_VOLTAGES = ("2.5V", "3.3V")
_MODEL_FILE = {
    "2.5V": "crn65lp_2d5_lk_v1d7.l",
    "3.3V": "crn65lp_3d3_lk_v1d5.l",
}
_COMMON_SECTIONS = ("setup", "mos")
_MODEL_TYPE = {"nmos": "nmos", "pmos": "pmos"}
_POLARITIES = frozenset(_MODEL_TYPE)

# Threshold/oxide flavours the deck ships as `nch<flavour>_mac` macro subcircuits.
# The bare `.MODEL` of the same name (``nch_hvt``) is what a Cadence netlist
# instantiates, and the macro is the foundry's supported wrapper around it, so
# both spellings resolve to the same macro here.
TSMC65_MOS_FLAVOURS = (
    "", "_hvt", "_lvt", "_mlvt", "_18", "_25", "_33", "_25od33", "_25ud18",
)
_MACRO_SUFFIX = "_mac"
_DEFAULT_FLAVOUR = ""
_POLARITY_PREFIX = {"nmos": "nch", "pmos": "pch"}
_PREFIX_POLARITY = {prefix: pol for pol, prefix in _POLARITY_PREFIX.items()}
_BIN_PARAMETERS = ("lmin", "lmax", "wmin", "wmax")
_UNKNOWN_SYMBOL = re.compile(r"unknown HSPICE symbol '([^']+)'")


class Tsmc65ModelError(ValueError):
    """The local delivery cannot produce the requested TSMC65 MOS card."""


@dataclass(frozen=True)
class Tsmc65CoreCard:
    """One fully numeric TSMC65 MOS model/instance pair."""

    polarity: str
    voltage: str
    corner: str
    temperature_c: float
    macro_name: str
    bin_name: str
    model_type: str
    model_parameters: Mapping[str, float]
    instance_parameters: Mapping[str, float]

    @property
    def width_m(self) -> float:
        return self.instance_parameters["w"]

    @property
    def length_m(self) -> float:
        return self.instance_parameters["l"]

    def to_bsim4_cards(self):
        from ...compact_models.bsim4 import Bsim4InstanceCard, Bsim4ModelCard

        model_parameters = dict(self.model_parameters)
        instance_parameters = dict(self.instance_parameters)
        mobility_multiplier = instance_parameters.pop("mulu0", 1.0)
        if mobility_multiplier != 1.0:
            if "u0" not in model_parameters:
                raise Tsmc65ModelError(
                    "mulu0 is non-unity but the selected BSIM4 card has no u0")
            model_parameters["u0"] *= mobility_multiplier
        return (
            Bsim4ModelCard(
                polarity=1 if self.polarity == "nmos" else -1,
                parameters=model_parameters,
                version=4.5,
            ),
            Bsim4InstanceCard(instance_parameters),
        )


Tsmc65CardCacheInfo = Bsim4CardCacheInfo


def normalize_voltage(voltage: str = "2.5V") -> str:
    key = str(voltage).strip().lower().replace(" ", "")
    aliases = {
        "2.5": "2.5V",
        "2.5v": "2.5V",
        "2d5": "2.5V",
        "3.3": "3.3V",
        "3.3v": "3.3V",
        "3d3": "3.3V",
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise Tsmc65ModelError(
            f"unknown TSMC65 voltage {voltage!r}; expected one of "
            f"{TSMC65_VOLTAGES}") from exc


def normalize_corner(corner: str) -> str:
    key = str(corner).lower()
    if key == "nom":
        key = "tt"
    if key not in TSMC65_CORNERS:
        raise Tsmc65ModelError(
            f"unknown TSMC65 corner {corner!r}; expected one of {TSMC65_CORNERS}")
    return key


def normalize_polarity(polarity: str) -> str:
    key = str(polarity).lower()
    aliases = {"n": "nmos", "nfet": "nmos", "p": "pmos", "pfet": "pmos"}
    key = aliases.get(key, key)
    if key not in _POLARITIES:
        raise Tsmc65ModelError(
            f"unknown TSMC65 polarity {polarity!r}; expected nmos or pmos")
    return key


def supported_models() -> tuple[str, ...]:
    """Every model name a binding may name, both bare and ``_mac`` spellings."""
    names = list(_POLARITIES)
    for polarity, prefix in _POLARITY_PREFIX.items():
        for flavour in TSMC65_MOS_FLAVOURS:
            names.append(f"{prefix}{flavour}")
            names.append(f"{prefix}{flavour}{_MACRO_SUFFIX}")
    return tuple(sorted(set(names)))


class Tsmc65ModelName(NamedTuple):
    """A resolved binding: which macro, which polarity, which deck flavour."""

    macro: str
    polarity: str
    flavour: str


def normalize_model(model: str) -> Tsmc65ModelName:
    """Resolve a model binding to ``(macro_name, polarity)``.

    Three spellings reach this function and all three are legitimate:

    ``nmos`` / ``pmos``
        A plain polarity, as the inverter example and every pre-flavour caller
        writes it.  Resolves to the standard-Vt macro.
    ``nch_hvt``
        What a Cadence netlist instantiates — the *bare* binned ``.MODEL``.
    ``nch_hvt_mac``
        The foundry's macro subcircuit wrapping that model.

    The bare and ``_mac`` spellings deliberately land on the same macro. The
    macro is the wrapper TSMC supports for circuit use, and it is what the
    elaboration path here is built around; resolving a bare name to it keeps one
    tested code path instead of two. That does mean an imported ``nch_hvt``
    device is simulated through ``nch_hvt_mac``, which is the foundry's intent
    but is not bit-identical to Spectre instantiating the bare card.
    """
    key = str(model).strip().lower()
    if not key:
        raise Tsmc65ModelError("TSMC65 model binding must be non-empty")

    aliases = {"n": "nmos", "nfet": "nmos", "p": "pmos", "pfet": "pmos"}
    key = aliases.get(key, key)
    if key in _POLARITIES:
        prefix = _POLARITY_PREFIX[key]
        return Tsmc65ModelName(
            f"{prefix}{_DEFAULT_FLAVOUR}{_MACRO_SUFFIX}", key, _DEFAULT_FLAVOUR)

    base = key[: -len(_MACRO_SUFFIX)] if key.endswith(_MACRO_SUFFIX) else key
    prefix, flavour = base[:3], base[3:]
    polarity = _PREFIX_POLARITY.get(prefix)
    if polarity is None or flavour not in TSMC65_MOS_FLAVOURS:
        raise Tsmc65ModelError(
            f"unknown TSMC65 model {model!r}; expected a polarity or one of "
            f"{supported_models()}")
    return Tsmc65ModelName(f"{base}{_MACRO_SUFFIX}", polarity, flavour)


def _flavour_of(macro_name: str) -> str:
    """The flavour suffix of a resolved macro (``nch_hvt_mac`` -> ``_hvt``)."""
    return macro_name[len("nch"): -len(_MACRO_SUFFIX)]


def _model_path(path: str | None = None, *, voltage: str = "2.5V") -> str:
    family = normalize_voltage(voltage)
    candidate = path or os.path.join(tsmc65_model_dir(family), _MODEL_FILE[family])
    candidate = os.path.abspath(os.path.expanduser(candidate))
    if not os.path.isfile(candidate):
        raise Tsmc65ModelError(
            f"TSMC65N HSPICE model not found: {candidate}; set "
            "TSMC65_MODEL_DIR/TSMC65_PDK_ROOT or install the local model")
    return candidate


def _parse_library(path: str):
    # The inspected TSMC65 decks contain non-ASCII copyright/comment bytes.
    # Drop those bytes locally instead of weakening the global parser contract.
    return load_cached_spice_library(
        path,
        parse_spice_library_text,
        parser_id="tsmc65n-hspice-ascii-ignore-v1",
        errors="ignore",
    )


def _numeric_model_nominal_mc(instance, statement: Statement):
    """Evaluate a model card with nominal zero-valued MC perturbation symbols."""
    injected = set()
    while True:
        try:
            return instance.numeric_model(statement)
        except UnknownSymbolError as exc:
            match = _UNKNOWN_SYMBOL.search(str(exc))
            if not match:
                raise
            name = match.group(1)
            key = name.lower()
            nominal = (
                key.endswith("_mc")
                or key.startswith("par")
                or "mc" in key
                or key.startswith(("a1", "a2", "b1", "b2"))
            )
            if not nominal or key in injected:
                raise
            instance.scope.set_value(name, 0.0)
            injected.add(key)


class Tsmc65CoreLibrary:
    """Parsed TSMC65 model delivery with cached per-corner elaboration."""

    def __init__(self, path: str | None = None, *, voltage: str = "2.5V"):
        self.voltage = normalize_voltage(voltage)
        self.path = _model_path(path, voltage=self.voltage)
        self._library = _parse_library(self.path)
        self._programs: dict[tuple[str, float, str], ElaboratedLibrary] = {}
        self._lock = threading.RLock()
        self._source = Bsim4SourceFingerprint.from_path(self.path)
        self._card_cache = Bsim4CardCache[
            tuple[Tsmc65CoreCard, object, object]
        ](maxsize=1024)

    def _program(
        self, corner: str, temperature_c: float, flavour: str = _DEFAULT_FLAVOUR,
    ) -> ElaboratedLibrary:
        """Elaborate the setup/corner/mos sections for one threshold flavour.

        The deck suffixes all three consistently — ``nch_hvt_mac`` lives in
        ``mos_hvt`` and needs ``setup_hvt`` and ``tt_hvt`` alongside it — so a
        flavour is one section triple, cached independently.
        """
        key = (normalize_corner(corner), float(temperature_c), flavour)
        with self._lock:
            program = self._programs.get(key)
            if program is None:
                setup, mos = _COMMON_SECTIONS
                sections = (
                    f"{setup}{flavour}", f"{key[0]}{flavour}", f"{mos}{flavour}")
                try:
                    program = elaborate_library(
                        self._library,
                        sections,
                        initial_values={"temper": key[1]},
                    )
                except SpiceElaborationError as exc:
                    raise Tsmc65ModelError(
                        f"TSMC65 {self.voltage} deck has no {flavour or 'core'} "
                        f"flavour sections {sections}: {exc}") from exc
                self._programs[key] = program
            return program

    def card_cache_info(self) -> Tsmc65CardCacheInfo:
        return self._card_cache.cache_info()

    def clear_card_cache(self) -> None:
        self._card_cache.clear()

    @staticmethod
    def _select_bin(instance, width_m: float, length_m: float) -> Statement:
        candidates = []
        inclusive_candidates = []
        for statement in instance.model_statements:
            bounds = instance.numeric_model(
                statement, names=_BIN_PARAMETERS).parameters
            half_open = (
                bounds["lmin"] <= length_m < bounds["lmax"]
                and bounds["wmin"] <= width_m < bounds["wmax"]
            )
            inclusive = (
                bounds["lmin"] <= length_m <= bounds["lmax"]
                and bounds["wmin"] <= width_m <= bounds["wmax"]
            )
            if half_open:
                candidates.append(statement)
            if inclusive:
                inclusive_candidates.append(statement)
        if not candidates and len(inclusive_candidates) == 1:
            candidates = inclusive_candidates
        if len(candidates) != 1:
            names = [statement.name for statement in candidates]
            raise Tsmc65ModelError(
                f"geometry W={width_m:g} m L={length_m:g} m selects "
                f"{len(candidates)} bins ({names}); expected exactly one")
        return candidates[0]

    def core_card(
        self,
        polarity: str,
        *,
        pdk: str = "tsmc65n",
        model: str | None = None,
        section: str | None = None,
        bin_selector: str = "auto",
        width_um: float,
        length_um: float,
        nf: int = 1,
        mult: int = 1,
        corner: str = "tt",
        temperature_c: float = 27.0,
        mismatch_v: float = 0.0,
    ) -> Tsmc65CoreCard:
        return self.device_cards(
            polarity,
            pdk=pdk,
            model=model,
            section=section,
            bin_selector=bin_selector,
            width_um=width_um,
            length_um=length_um,
            nf=nf,
            mult=mult,
            corner=corner,
            temperature_c=temperature_c,
            mismatch_v=mismatch_v,
        )[0]

    def device_cards(
        self,
        polarity: str,
        *,
        pdk: str = "tsmc65n",
        model: str | None = None,
        section: str | None = None,
        bin_selector: str = "auto",
        width_um: float,
        length_um: float,
        nf: int = 1,
        mult: int = 1,
        corner: str = "tt",
        temperature_c: float = 27.0,
        mismatch_v: float = 0.0,
    ):
        polarity = normalize_polarity(polarity)
        pdk = str(pdk).strip().lower()
        if pdk != "tsmc65n":
            raise Tsmc65ModelError(f"TSMC65 card cannot serve PDK {pdk!r}")
        resolved = normalize_model(model or polarity)
        macro_name = resolved.macro
        if resolved.polarity != polarity:
            raise Tsmc65ModelError(
                f"binding model {model!r} is {resolved.polarity}, which conflicts "
                f"with polarity {polarity!r}")
        # The cache keys on the resolved macro, so `nch_hvt` and `nch_hvt_mac`
        # share one entry rather than elaborating the same card twice.
        model = macro_name
        corner = normalize_corner(corner)
        section = str(section if section is not None else corner).strip().lower()
        if not section:
            raise Tsmc65ModelError("TSMC65 section binding must be non-empty")
        if section != "inherit" and normalize_corner(section) != corner:
            raise Tsmc65ModelError(
                f"binding section {section!r} conflicts with corner {corner!r}")
        bin_selector = str(bin_selector).strip()
        if not bin_selector:
            raise Tsmc65ModelError("TSMC65 bin binding must be non-empty")
        width_um = float(width_um)
        length_um = float(length_um)
        nf = int(nf)
        mult = int(mult)
        temperature_c = float(temperature_c)
        mismatch_v = float(mismatch_v)
        numeric_values = (width_um, length_um, temperature_c, mismatch_v)
        if not all(math.isfinite(value) for value in numeric_values):
            raise Tsmc65ModelError(
                "TSMC65 geometry, temperature, and mismatch must be finite")
        if width_um <= 0 or length_um <= 0:
            raise Tsmc65ModelError("TSMC65 MOS width and length must be positive")
        if nf < 1 or mult < 1:
            raise Tsmc65ModelError("TSMC65 nf and mult must be positive integers")
        if temperature_c <= -273.15:
            raise Tsmc65ModelError("TSMC65 temperature must be above absolute zero")

        key = make_bsim4_card_cache_key(
            source=self._source,
            pdk=pdk,
            model=model,
            section=f"{self.voltage}:{section}",
            bin_selector=bin_selector,
            width_um=width_um,
            length_um=length_um,
            nf=nf,
            mult=mult,
            temperature_c=temperature_c,
            corner=corner,
            mismatch_v=mismatch_v,
        )

        def build():
            card = self._build_core_card(
                polarity,
                macro_name=macro_name,
                width_um=width_um,
                length_um=length_um,
                nf=nf,
                mult=mult,
                corner=corner,
                temperature_c=temperature_c,
                mismatch_v=mismatch_v,
            )
            if key.bin != "auto" and card.bin_name.lower() != key.bin:
                raise Tsmc65ModelError(
                    f"requested bin {bin_selector!r}, resolved {card.bin_name!r}")
            return (card, *card.to_bsim4_cards())

        return self._card_cache.get_or_create(key, build)

    def _build_core_card(
        self,
        polarity: str,
        *,
        macro_name: str,
        width_um: float,
        length_um: float,
        nf: int,
        mult: int,
        corner: str,
        temperature_c: float,
        mismatch_v: float,
    ) -> Tsmc65CoreCard:
        program = self._program(corner, temperature_c, _flavour_of(macro_name))
        try:
            instance = program.instantiate(
                macro_name,
                {
                    "w": width_um * 1e-6,
                    "l": length_um * 1e-6,
                    "nf": nf,
                    "multi": mult,
                    "_delvto": float(mismatch_v),
                },
            )
        except SpiceElaborationError as exc:
            raise Tsmc65ModelError(str(exc)) from exc

        mos_elements = [statement for statement in instance.elements if statement.kind == "m"]
        unsupported = [statement.kind for statement in instance.elements if statement.kind != "m"]
        if len(mos_elements) != 1 or unsupported:
            raise Tsmc65ModelError(
                f"{macro_name} must expand to exactly one MOS and no other active "
                f"elements; mos={len(mos_elements)}, unsupported={unsupported}")
        element = mos_elements[0]
        instance_parameters = instance.numeric_parameters(element)
        selected = self._select_bin(
            instance,
            instance_parameters["w"] / instance_parameters["nf"],
            instance_parameters["l"],
        )
        numeric = _numeric_model_nominal_mc(instance, selected)
        if numeric.model_type.lower() != _MODEL_TYPE[polarity]:
            raise Tsmc65ModelError(
                f"{macro_name} selected {numeric.model_type!r}, expected "
                f"{_MODEL_TYPE[polarity]!r}")
        if int(numeric.parameters.get("level", -1)) != 54:
            raise Tsmc65ModelError(f"{selected.name} is not a BSIM4 level-54 model")
        version = numeric.parameters.get("version")
        if version not in {4.5, 4.50}:
            raise Tsmc65ModelError(
                f"{selected.name} uses unsupported BSIM4 version {version!r}")
        return Tsmc65CoreCard(
            polarity=polarity,
            voltage=self.voltage,
            corner=corner,
            temperature_c=float(temperature_c),
            macro_name=macro_name,
            bin_name=selected.name or "",
            model_type=numeric.model_type.lower(),
            model_parameters=MappingProxyType(dict(numeric.parameters)),
            instance_parameters=MappingProxyType(dict(instance_parameters)),
        )


_LIBRARIES: dict[tuple[str, str, int, int], Tsmc65CoreLibrary] = {}
_LIBRARIES_LOCK = threading.Lock()


def load_tsmc65_core_library(
    path: str | None = None,
    *,
    voltage: str = "2.5V",
) -> Tsmc65CoreLibrary:
    """Load/cache the local library by voltage, absolute path, mtime, and size."""
    family = normalize_voltage(voltage)
    resolved = _model_path(path, voltage=family)
    stat = os.stat(resolved)
    key = (family, resolved, stat.st_mtime_ns, stat.st_size)
    with _LIBRARIES_LOCK:
        library = _LIBRARIES.get(key)
        if library is None:
            library = Tsmc65CoreLibrary(resolved, voltage=family)
            _LIBRARIES.clear()
            _LIBRARIES[key] = library
        return library
