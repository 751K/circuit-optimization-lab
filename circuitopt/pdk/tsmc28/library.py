"""In-process elaboration of the licensed TSMC28HPC+ core MOS library.

The implementation reads the original local HSPICE delivery and returns one
flat numeric BSIM4.5 card plus its numeric instance parameters. It never starts
ngspice and never writes foundry parameter data to disk.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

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
    parse_spice_library_text,
)
from ...spice.cache import load_cached_spice_library
from ...toolchain import tsmc28_model_dir
from ..instance_overrides import normalize_instance_overrides


TSMC28_CORE_CORNERS = ("tt", "ss", "ff", "sf", "fs")
_MODEL_FILE = "cln28hpcp_1d8_elk_v1d0_2p2.l"
_COMMON_SECTIONS = ("setup", "global", "total", "stat")
_MACRO = {"nmos": "nch_mac", "pmos": "pch_mac"}
_MODEL_TYPE = {"nmos": "nmos", "pmos": "pmos"}
_BIN_PARAMETERS = ("lmin", "lmax", "wmin", "wmax")


class Tsmc28ModelError(ValueError):
    """The local delivery cannot produce the requested core-MOS card."""


TSMC28_LAYOUTS = ("macro", "virtuoso")
# Diffusion geometry the TSMC N28 Virtuoso CDF netlists for the core devices:
# outer S/D extension and inner gate spacing (drawn metres).
_VIRTUOSO_SA0_M = 75e-9
_VIRTUOSO_SD_M = 100e-9
# Proximity sentinels the CDF netlists ("no metal nearby").
_VIRTUOSO_CONSTANTS = {
    "spmt": 1e15 / 0.9, "spmb": 1e15 / 0.9, "spomt": 0.0, "spomb": 0.0,
    "spomt1": 1e60 / 0.9, "spomb1": 1e60 / 0.9, "dfm_flag": 0.0,
}
# The CDF writes sapb with a 1 nm guard on (spbvar - spavar), unlike the macro.
_VIRTUOSO_SAPB = "pwr((sa4*scale+1e-9)*pwr(spbvar-spavar+1e-9,3),0.25)/scale"


def normalize_layout(layout: str) -> str:
    key = str(layout).strip().lower()
    if key not in TSMC28_LAYOUTS:
        raise Tsmc28ModelError(
            f"unknown TSMC28 layout {layout!r}; expected one of {TSMC28_LAYOUTS}")
    return key


def _lod_kernels(scale: float, length_m: float):
    """Stress kernels of the macro's ``inv_sa`` ... ``inv_sa3`` and ``sap``
    terms, as functions of a drawn S/D distance."""
    lef = length_m * scale
    return {
        "sa": lambda x: 1.0 / (x * scale + 0.5 * lef),
        "sa1": lambda x: (x * scale + 0.1 * lef) ** -3,
        "sa2": lambda x: math.sqrt((5e-7 / (x * scale + 0.5 * lef)) ** 2 + 1.0),
        "sa3": lambda x: 1.0 / (1.0 + (5e-7 / (x * scale + 0.1 * lef)) ** 3),
        "sa4": lambda x: 1.0 / (x * scale + 1e-9),
    }


def _invert_monotonic(f, target: float, lo: float, hi: float) -> float:
    flo, fhi = f(lo) - target, f(hi) - target
    if flo == 0.0:
        return lo
    if flo * fhi > 0:
        raise Tsmc28ModelError("LOD kernel inversion did not bracket a root")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid) - target
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


def virtuoso_lde(width_m: float, length_m: float, nf: int,
                 scale: float) -> dict[str, float | str]:
    """Layout-dependent instance parameters the Virtuoso CDF netlists.

    Reverse-engineered from TSMC N28 HPC+ schematic netlists (core ``nch_mac``/
    ``pch_mac`` and ulvt, L = 30 nm and 1 um, nf = 1 ... 40): each ``sa_k`` is
    the distance whose macro stress kernel equals the mean kernel over the
    fingers, which sit at ``sa0 + i*(sd + L)`` from the edge (the BSIM4
    multi-finger average generalised to the macro's kernels). Areas and
    perimeters are whole diffusion rectangles; with an even ``nf`` the source
    owns both outer diffusions. ``nrd``/``nrs`` are left to the macro.
    """
    sa0, sd = _VIRTUOSO_SA0_M, _VIRTUOSO_SD_M
    positions = [sa0 + i * (sd + length_m) for i in range(nf)]
    out: dict[str, float | str] = {"sd": sd}
    for name, kernel in _lod_kernels(scale, length_m).items():
        if nf == 1:
            value = sa0
        else:
            target = sum(kernel(x) for x in positions) / nf
            value = _invert_monotonic(kernel, target, positions[0], positions[-1])
        out[name] = value
        if name != "sa4":
            out["sb" + name[2:]] = value
    fw = width_m / nf
    if nf % 2:
        src = drn = (1, (nf - 1) // 2)
    else:
        src, drn = (2, nf // 2 - 1), (0, nf // 2)
    out["as"] = fw * (src[0] * sa0 + src[1] * sd)
    out["ad"] = fw * (drn[0] * sa0 + drn[1] * sd)
    out["ps"] = 2 * src[0] * (fw + sa0) + 2 * src[1] * (fw + sd)
    out["pd"] = 2 * drn[0] * (fw + sa0) + 2 * drn[1] * (fw + sd)
    out.update(_VIRTUOSO_CONSTANTS)
    out["sapb"] = _VIRTUOSO_SAPB
    return out


@dataclass(frozen=True)
class Tsmc28CoreCard:
    """One fully numeric TSMC core-MOS model/instance pair."""

    polarity: str
    corner: str
    temperature_c: float
    macro_name: str
    bin_name: str
    model_type: str
    model_parameters: Mapping[str, float]
    instance_parameters: Mapping[str, float]
    # Macro parameters applied on top of the geometry (layout + instance
    # overrides), in application order; the Rust card path replays them.
    macro_overrides: tuple[tuple[str, float | str], ...] = ()
    layout: str = "virtuoso"
    # The binding's explicit ``instance`` overrides alone (normalized).
    instance_overrides: tuple[tuple[str, float], ...] = ()

    @property
    def width_m(self) -> float:
        return self.instance_parameters["w"]

    @property
    def length_m(self) -> float:
        return self.instance_parameters["l"]

    def to_bsim4_cards(self):
        """Convert to the simulator-neutral BSIM4 ABI cards.

        HSPICE's instance-only ``mulu0`` extension is folded into a private copy
        of the selected model's ``u0`` parameter before the standard BSIM4 card is
        constructed.
        """
        from ...compact_models.bsim4 import Bsim4InstanceCard, Bsim4ModelCard

        model_parameters = dict(self.model_parameters)
        instance_parameters = dict(self.instance_parameters)
        mobility_multiplier = instance_parameters.pop("mulu0", 1.0)
        if mobility_multiplier != 1.0:
            if "u0" not in model_parameters:
                raise Tsmc28ModelError(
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


Tsmc28CardCacheInfo = Bsim4CardCacheInfo


def _normalize_corner(corner: str) -> str:
    key = str(corner).lower()
    if key == "nom":
        key = "tt"
    if key not in TSMC28_CORE_CORNERS:
        raise Tsmc28ModelError(
            f"unknown TSMC28 core corner {corner!r}; expected one of "
            f"{TSMC28_CORE_CORNERS}")
    return key


def _normalize_polarity(polarity: str) -> str:
    key = str(polarity).lower()
    aliases = {"n": "nmos", "nfet": "nmos", "p": "pmos", "pfet": "pmos"}
    key = aliases.get(key, key)
    if key not in _MACRO:
        raise Tsmc28ModelError(
            f"unknown TSMC28 core polarity {polarity!r}; expected nmos or pmos")
    return key


def _model_path(path: str | None) -> str:
    candidate = path or os.path.join(tsmc28_model_dir(), _MODEL_FILE)
    candidate = os.path.abspath(os.path.expanduser(candidate))
    if not os.path.isfile(candidate):
        raise Tsmc28ModelError(
            f"TSMC28HPC+ HSPICE model not found: {candidate}; set "
            "TSMC28_MODEL_DIR/TSMC28_PDK_ROOT or install the local model")
    return candidate


class Tsmc28CoreLibrary:
    """Parsed model delivery with cached per-corner/temperature elaboration."""

    def __init__(self, path: str | None = None):
        self.path = _model_path(path)
        self._library = load_cached_spice_library(
            self.path,
            parse_spice_library_text,
            parser_id="tsmc28hpcp-hspice-ascii-strict-v1",
        )
        self._programs: dict[tuple[str, float], ElaboratedLibrary] = {}
        self._lock = threading.RLock()
        self._source = Bsim4SourceFingerprint.from_path(self.path)
        self._card_cache = Bsim4CardCache[
            tuple[Tsmc28CoreCard, object, object]
        ](maxsize=1024)

    def _program(self, corner: str, temperature_c: float) -> ElaboratedLibrary:
        key = (_normalize_corner(corner), float(temperature_c))
        with self._lock:
            program = self._programs.get(key)
            if program is None:
                sections = (
                    _COMMON_SECTIONS[0],
                    key[0],
                    *_COMMON_SECTIONS[1:],
                )
                program = elaborate_library(
                    self._library,
                    sections,
                    initial_values={"temper": key[1]},
                )
                self._programs[key] = program
            return program

    def card_cache_info(self) -> Tsmc28CardCacheInfo:
        """Return cache statistics without exposing licensed card contents."""
        return self._card_cache.cache_info()

    def clear_card_cache(self) -> None:
        """Drop flattened card bundles while retaining parsed model programs."""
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
            raise Tsmc28ModelError(
                f"geometry W={width_m:g} m L={length_m:g} m selects "
                f"{len(candidates)} bins ({names}); expected exactly one")
        return candidates[0]

    def core_card(
        self,
        polarity: str,
        *,
        pdk: str = "tsmc28hpcp",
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
        instance: Mapping[str, float | str] | None = None,
        layout: str = "virtuoso",
    ) -> Tsmc28CoreCard:
        """Return a cached flat numeric BSIM4.5 card for one core MOS instance."""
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
            instance=instance,
            layout=layout,
        )[0]

    def device_cards(
        self,
        polarity: str,
        *,
        pdk: str = "tsmc28hpcp",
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
        instance: Mapping[str, float | str] | None = None,
        layout: str = "virtuoso",
    ):
        """Return cached core/model/instance cards for an explicit MOS binding.

        ``instance`` overrides the macro's layout-dependent parameters (``sa``,
        ``sd``, ``spa``, ``as`` ...) with the values a Virtuoso netlist passes;
        without it the macro's reference defaults apply (no LOD/LDE shift).
        ``layout="virtuoso"`` generates those values the way the Virtuoso CDF
        does (see :func:`virtuoso_lde`); ``instance`` entries still win.
        """
        layout = normalize_layout(layout)
        polarity = _normalize_polarity(polarity)
        pdk = str(pdk).strip().lower()
        if pdk != "tsmc28hpcp":
            raise Tsmc28ModelError(
                f"TSMC28 core card cannot serve PDK {pdk!r}")
        model = _normalize_polarity(model or polarity)
        if model != polarity:
            raise Tsmc28ModelError(
                f"binding model {model!r} conflicts with polarity {polarity!r}")
        corner = _normalize_corner(corner)
        section = str(section if section is not None else corner).strip().lower()
        if not section:
            raise Tsmc28ModelError("TSMC28 section binding must be non-empty")
        if section != "inherit" and _normalize_corner(section) != corner:
            raise Tsmc28ModelError(
                f"binding section {section!r} conflicts with corner {corner!r}")
        bin_selector = str(bin_selector).strip()
        if not bin_selector:
            raise Tsmc28ModelError("TSMC28 bin binding must be non-empty")
        width_um = float(width_um)
        length_um = float(length_um)
        nf = int(nf)
        mult = int(mult)
        temperature_c = float(temperature_c)
        mismatch_v = float(mismatch_v)
        numeric_values = (width_um, length_um, temperature_c, mismatch_v)
        if not all(math.isfinite(value) for value in numeric_values):
            raise Tsmc28ModelError(
                "TSMC28 geometry, temperature, and mismatch must be finite")
        if width_um <= 0 or length_um <= 0:
            raise Tsmc28ModelError("core MOS width and length must be positive")
        if nf < 1 or mult < 1:
            raise Tsmc28ModelError("core MOS nf and mult must be positive integers")
        if temperature_c <= -273.15:
            raise Tsmc28ModelError(
                "TSMC28 temperature must be above absolute zero")

        overrides = normalize_instance_overrides(
            instance,
            allowed=self._macro_parameter_names(polarity, corner, temperature_c),
            error=Tsmc28ModelError,
            where=_MACRO[polarity])

        key = make_bsim4_card_cache_key(
            source=self._source,
            pdk=pdk,
            model=model,
            section=section,
            bin_selector=bin_selector,
            width_um=width_um,
            length_um=length_um,
            nf=nf,
            mult=mult,
            temperature_c=temperature_c,
            corner=corner,
            mismatch_v=mismatch_v,
            extra={"layout": layout,
                   **{f"inst.{name}": value for name, value in overrides}},
        )

        def build():
            card = self._build_core_card(
                polarity,
                width_um=width_um,
                length_um=length_um,
                nf=nf,
                mult=mult,
                corner=corner,
                temperature_c=temperature_c,
                mismatch_v=mismatch_v,
                overrides=overrides,
                layout=layout,
            )
            if key.bin != "auto" and card.bin_name.lower() != key.bin:
                raise Tsmc28ModelError(
                    f"requested bin {bin_selector!r}, resolved {card.bin_name!r}")
            return (card, *card.to_bsim4_cards())

        return self._card_cache.get_or_create(key, build)

    def macro_parameters(
        self,
        polarity: str,
        *,
        width_um: float,
        length_um: float,
        nf: int = 1,
        corner: str = "tt",
        temperature_c: float = 27.0,
        instance: Mapping[str, float | str] | None = None,
        layout: str = "virtuoso",
    ) -> dict[str, float]:
        """Numeric macro parameters an instance line must pass for this layout.

        The ``layout`` values (:func:`virtuoso_lde` for ``"virtuoso"``, none for
        ``"macro"``) with the binding's ``instance`` overrides on top, each
        evaluated in the macro's scope (``sapb`` is an expression of the macro's
        own ``scale``/``spbvar``/``spavar``). This is what lets an external
        simulator deck (the ngspice oracle) describe the same device the native
        card does; ``w``/``l``/``nf`` are not included.
        """
        layout = normalize_layout(layout)
        if layout == "macro" and not instance:
            return {}                  # nothing to pass; no need to read the deck
        polarity = _normalize_polarity(polarity)
        corner = _normalize_corner(corner)
        overrides = normalize_instance_overrides(
            instance,
            allowed=self._macro_parameter_names(polarity, corner, temperature_c),
            error=Tsmc28ModelError,
            where=_MACRO[polarity])
        program = self._program(corner, temperature_c)
        macro_name = _MACRO[polarity]
        geometry = {"w": width_um * 1e-6, "l": length_um * 1e-6, "nf": int(nf),
                    "multi": 1, "_delvto": 0.0}
        try:
            lde: dict[str, float | str] = {}
            if layout == "virtuoso":
                scale = program.instantiate(macro_name, geometry).scope.evaluate("scale")
                lde = virtuoso_lde(width_um * 1e-6, length_um * 1e-6, int(nf), scale)
            applied = {**lde, **dict(overrides)}
            if not applied:
                return {}
            scope = program.instantiate(macro_name, {**geometry, **applied}).scope
            return {name: float(scope.evaluate(name)) for name in applied}
        except SpiceElaborationError as exc:
            raise Tsmc28ModelError(str(exc)) from exc

    def _macro_parameter_names(self, polarity: str, corner: str,
                               temperature_c: float) -> tuple[str, ...]:
        program = self._program(corner, temperature_c)
        template = program.subcircuits[_MACRO[polarity]]
        return tuple(assignment.name for assignment in template.parameters)

    def _build_core_card(
        self,
        polarity: str,
        *,
        width_um: float,
        length_um: float,
        nf: int,
        mult: int,
        corner: str,
        temperature_c: float,
        mismatch_v: float,
        overrides: tuple[tuple[str, float], ...] = (),
        layout: str = "virtuoso",
    ) -> Tsmc28CoreCard:
        program = self._program(corner, temperature_c)
        macro_name = _MACRO[polarity]
        geometry = {
            "w": width_um * 1e-6,
            "l": length_um * 1e-6,
            "nf": nf,
            "multi": mult,
            "_delvto": float(mismatch_v),
        }
        try:
            lde: dict[str, float | str] = {}
            if layout == "virtuoso":
                scale = program.instantiate(macro_name, geometry).scope.evaluate("scale")
                lde = virtuoso_lde(width_um * 1e-6, length_um * 1e-6, nf, scale)
            applied = {**lde, **dict(overrides)}
            instance = program.instantiate(macro_name, {**geometry, **applied})
        except SpiceElaborationError as exc:
            raise Tsmc28ModelError(str(exc)) from exc

        mos_elements = [statement for statement in instance.elements if statement.kind == "m"]
        unsupported = [statement.kind for statement in instance.elements if statement.kind != "m"]
        if len(mos_elements) != 1 or unsupported:
            raise Tsmc28ModelError(
                f"{macro_name} must expand to exactly one MOS and no other active "
                f"elements; mos={len(mos_elements)}, unsupported={unsupported}")
        element = mos_elements[0]
        instance_parameters = instance.numeric_parameters(element)
        selected = self._select_bin(
            instance,
            # BSIM4 bins on effective width per finger. The instance ``w`` is
            # total width and ``nf`` is carried separately into the compact model.
            instance_parameters["w"] / instance_parameters["nf"],
            instance_parameters["l"],
        )
        numeric = instance.numeric_model(selected)
        if numeric.model_type.lower() != _MODEL_TYPE[polarity]:
            raise Tsmc28ModelError(
                f"{macro_name} selected {numeric.model_type!r}, expected "
                f"{_MODEL_TYPE[polarity]!r}")
        if int(numeric.parameters.get("level", -1)) != 54:
            raise Tsmc28ModelError(
                f"{selected.name} is not a BSIM4 level-54 model")
        version = numeric.parameters.get("version")
        if version not in {4.5, 4.50}:
            raise Tsmc28ModelError(
                f"{selected.name} uses unsupported BSIM4 version {version!r}")
        return Tsmc28CoreCard(
            polarity=polarity,
            corner=corner,
            temperature_c=float(temperature_c),
            macro_name=macro_name,
            bin_name=selected.name or "",
            model_type=numeric.model_type.lower(),
            model_parameters=MappingProxyType(dict(numeric.parameters)),
            instance_parameters=MappingProxyType(dict(instance_parameters)),
            macro_overrides=tuple(applied.items()),
            layout=layout,
            instance_overrides=tuple(overrides),
        )


_LIBRARIES: dict[tuple[str, int, int], Tsmc28CoreLibrary] = {}
_LIBRARIES_LOCK = threading.Lock()


def load_tsmc28_core_library(path: str | None = None) -> Tsmc28CoreLibrary:
    """Load/cache the local library by absolute path, mtime and size."""
    resolved = _model_path(path)
    stat = os.stat(resolved)
    key = (resolved, stat.st_mtime_ns, stat.st_size)
    with _LIBRARIES_LOCK:
        library = _LIBRARIES.get(key)
        if library is None:
            library = Tsmc28CoreLibrary(resolved)
            _LIBRARIES.clear()
            _LIBRARIES[key] = library
        return library
