"""The one native BSIM4 MOS device wrapper shared by every silicon PDK.

A device asks the compiled PDK core for its card
(``circuitopt_core.CompiledPdk.device_card``), builds the
:class:`~circuitopt.compact_models.bsim4.Bsim4ModelCard` /
:class:`~circuitopt.compact_models.bsim4.Bsim4InstanceCard` from the response
(the parameter dicts iterate in the reference's order, which the native setup
is sensitive to), and evaluates through the in-process native BSIM4 backend.

A PDK registers a family subclass that only states what differs: which
``CompiledPdk`` it uses, its defaults, which constructor keywords it accepts
(:meth:`NativeBsim4Fet._request_extras`), and its error class. The compiled
silicon campaign rebuilds the same card at other geometries from
:attr:`NativeBsim4Fet.card_request` through the same ``device_card``.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from types import MappingProxyType
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from ..circuit.device_model import TransistorModel
from ..compact_models.bsim4 import (
    Bsim4Bias,
    Bsim4Evaluation,
    Bsim4InstanceCard,
    Bsim4ModelCard,
    NativeBsim4Backend,
)
from . import compiled as _compiled

_UNSET: Any = object()

# Device cards are pure functions of (compiler, request, card file); building
# the same device twice (a sweep revisiting a geometry, a campaign rebuilding its
# template, the device factory re-binding a circuit) reuses the immutable BSIM
# card pair instead of re-validating a few hundred parameters. A hit is only
# served while the card file keeps the (mtime, size) it had, the same D12 file
# identity the core's own deck cache uses.
_CARD_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_CARD_CACHE_MAX = 4096
_CARD_CACHE_LOCK = threading.Lock()


def _freeze(value):
    """A hashable, order-preserving key for one request value."""
    if isinstance(value, Mapping):
        return ("map", tuple((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_freeze(v) for v in value))
    if isinstance(value, (str, bool, int, float, type(None))):
        return (type(value).__name__, value)
    return ("obj", type(value).__name__, repr(value))


def clear_card_cache() -> None:
    """Drop every cached native device card (e.g. after editing a card file)."""
    with _CARD_CACHE_LOCK:
        _CARD_CACHE.clear()
        _MODEL_CARDS.clear()


class DeviceCardInfo:
    """Read-only card metadata of one device (``device.card``).

    Carries every field of the ``device_card`` response except the parameter
    dicts (those live in ``device.model_card`` / ``device.instance_card``).
    """

    __slots__ = ("_fields",)

    def __init__(self, fields: Mapping[str, Any]):
        object.__setattr__(self, "_fields", MappingProxyType(dict(fields)))

    def __getattr__(self, name: str):
        if name == "_fields":          # not yet set (copy/unpickle in progress)
            raise AttributeError(name)
        try:
            return self._fields[name]
        except KeyError:
            raise AttributeError(name) from None

    def __reduce__(self):
        return (DeviceCardInfo, (dict(self._fields),))

    def __setattr__(self, name, value):
        raise AttributeError("DeviceCardInfo is read-only")

    def as_dict(self) -> dict[str, Any]:
        return dict(self._fields)

    def __repr__(self) -> str:
        keys = ("pdk", "polarity", "corner", "bin_name", "card_path")
        shown = ", ".join(f"{k}={self._fields.get(k)!r}" for k in keys)
        return f"DeviceCardInfo({shown})"


# Many devices share one model card (every geometry in a bin, every mismatch
# draw): validating its few hundred parameters once is the bulk of a cold build.
_MODEL_CARDS: OrderedDict[tuple, Bsim4ModelCard] = OrderedDict()
_MODEL_CARDS_MAX = 1024


def _model_card(response: Mapping[str, Any]) -> Bsim4ModelCard:
    parameters = response["model_parameters"]
    key = (response["polarity_sign"], response["bsim4_version"],
           tuple(parameters.items()))
    with _CARD_CACHE_LOCK:
        card = _MODEL_CARDS.get(key)
        if card is not None:
            _MODEL_CARDS.move_to_end(key)
            return card
    card = Bsim4ModelCard(polarity=response["polarity_sign"], parameters=parameters,
                          version=response["bsim4_version"])
    with _CARD_CACHE_LOCK:
        _MODEL_CARDS[key] = card
        while len(_MODEL_CARDS) > _MODEL_CARDS_MAX:
            _MODEL_CARDS.popitem(last=False)
    return card


def _file_stamp(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _build_cards(compiled, error, request: dict):
    key = (id(compiled), _freeze(request))
    with _CARD_CACHE_LOCK:
        hit = _CARD_CACHE.get(key)
    if (hit is not None and hit[0] is compiled
            and _file_stamp(hit[1].card_path) == hit[4]):
        with _CARD_CACHE_LOCK:
            if key in _CARD_CACHE:
                _CARD_CACHE.move_to_end(key)
        return hit[1:4]
    response = _compiled.call(error, compiled.device_card, **request)
    model_card = _model_card(response)
    instance_card = Bsim4InstanceCard(response["instance_parameters"])
    info = DeviceCardInfo({k: v for k, v in response.items()
                           if k not in ("model_parameters", "instance_parameters")})
    with _CARD_CACHE_LOCK:
        _CARD_CACHE[key] = (compiled, info, model_card, instance_card,
                            _file_stamp(info.card_path))
        while len(_CARD_CACHE) > _CARD_CACHE_MAX:
            _CARD_CACHE.popitem(last=False)
    return info, model_card, instance_card


class NativeBsim4Fet(TransistorModel):
    """One silicon MOS evaluated by the in-process BSIM4 backend.

    ``W``/``L`` are drawn sizes in micrometres, ``NF`` the finger count and
    ``mult`` the multiplicity; ``corner`` is the process corner and
    ``temperature`` the device temperature in kelvin. The PDK family subclass
    decides which further keywords are accepted (mismatch, layout, ...).
    """

    POLARITY = "nmos"
    TYPE = 1
    HAS_TERMINAL_LINEARIZATION = True
    HAS_TERMINAL_NOISE = True
    TRANSIENT_BACKEND = "bsim4_native"
    SUPPORTS_MULTIPLICITY = True
    CONSUMES_BINDING_METADATA = True
    _EVAL_CACHE_MAX = 32

    #: Canonical ``CompiledPdk`` kind (``freepdk45``, ``sky130``, ...).
    PDK = ""
    #: Default binding PDK name (the device-registry name).
    BINDING_PDK = ""
    #: Name used in ``unsupported native <LABEL> instance parameters`` errors.
    LABEL = ""
    DEFAULT_W = 1.0
    DEFAULT_L = 1.0
    DEFAULT_CORNER = "tt"
    #: FreePDK45/SKY130 validate the corner up front (their ``normalize_corner``);
    #: the TSMC/GPDK045 wrappers lower-case it and let the card build validate.
    NORMALIZE_CORNER = False
    #: ``None`` when the section follows the corner (TSMC, GPDK045).
    DEFAULT_SECTION: str | None = None
    _BACKEND: NativeBsim4Backend

    def __init__(
        self,
        W: float = _UNSET,
        L: float = _UNSET,
        NF: int = 1,
        *,
        corner: str = _UNSET,
        vb: float = 0.0,
        temperature: float = 300.15,
        mult: int = 1,
        _binding_pdk: str = _UNSET,
        _binding_model: str | None = None,
        _binding_section: str | None = _UNSET,
        _binding_bin: str = "auto",
        **parameters,
    ):
        extras = self._request_extras(parameters)
        self.W = float(self.DEFAULT_W if W is _UNSET else W)
        self.L = float(self.DEFAULT_L if L is _UNSET else L)
        self.NF = int(NF)
        self.mult = int(mult)
        corner = self.DEFAULT_CORNER if corner is _UNSET else corner
        self.corner = (_compiled.normalize_corner(self.PDK, corner)
                       if self.NORMALIZE_CORNER else str(corner).lower())
        self.vb = float(vb)
        self.temperature = float(temperature)
        self.g_area = self.W * self.L * self.mult
        self.kcl_sign = -1.0 if self.TYPE > 0 else 1.0

        section = self.DEFAULT_SECTION if _binding_section is _UNSET else _binding_section
        if self.DEFAULT_SECTION is None:
            section = section or None
        model = _binding_model or self.POLARITY
        self._check_binding_model(model)
        extras = self._resolve_extras(extras)
        self.compiled_pdk = self._compiled_pdk(extras)
        # The geometry-free request: what the compiled campaign completes with
        # candidate geometry/corner/mismatch to rebuild this card elsewhere.
        self.card_request: dict[str, Any] = {
            "polarity": self.POLARITY,
            "pdk": self.BINDING_PDK if _binding_pdk is _UNSET else _binding_pdk,
            "model": model,
            "section": section,
            "bin_selector": _binding_bin,
            "temperature_c": self.temperature - 273.15,
            **{k: v for k, v in extras.items() if k != "mismatch_v"},
        }
        request = {
            **self.card_request,
            "section": section if section is not None else self.corner,
            "width_um": self.W,
            "length_um": self.L,
            "nf": self.NF,
            "mult": self.mult,
            "corner": self.corner,
        }
        if "mismatch_v" in extras:
            request["mismatch_v"] = extras["mismatch_v"]
        self.card, self.model_card, self.instance_card = _build_cards(
            self.compiled_pdk, _compiled.PDK_ERRORS[self.PDK], request)
        self.card_path = self.card.card_path
        self.model_name = self.card.model_name
        self.bin_name = self.card.bin_name
        self._after_card()
        self._evaluations: OrderedDict[tuple, Bsim4Evaluation] = OrderedDict()

    # -- PDK family hooks ----------------------------------------------------
    def _request_extras(self, parameters: dict) -> dict[str, Any]:
        """Consume the family's own keywords from ``parameters`` and return the
        extra ``device_card`` fields. The default accepts no other keywords."""
        self._reject_unsupported(parameters)
        return {}

    def _reject_unsupported(self, parameters: Mapping[str, Any]) -> None:
        if parameters:
            names = ", ".join(sorted(parameters))
            raise TypeError(
                f"unsupported native {self.LABEL} instance parameters: {names}")

    @staticmethod
    def _pop_delvto(parameters: dict) -> float:
        """``parameters.pop("_delvto", mismatch or delvto)``."""
        mismatch = parameters.pop("mismatch", 0.0)
        delvto = parameters.pop("delvto", 0.0)
        return float(parameters.pop("_delvto", mismatch or delvto))

    def _check_binding_model(self, model: str) -> None:
        """Validate the binding model before the card build (GPDK045)."""

    def _resolve_extras(self, extras: dict[str, Any]) -> dict[str, Any]:
        """Normalize extras once geometry/corner are set (TSMC65 voltage)."""
        return extras

    def _compiled_pdk(self, extras: Mapping[str, Any]):
        return _compiled.compiled_pdk(self.PDK)

    def _after_card(self) -> None:
        """Copy family-specific card metadata onto the device."""

    # -- evaluation ----------------------------------------------------------
    def _evaluate(
        self,
        Vs: float,
        Vd: float,
        Vg: float,
        frequency_hz: float | None = None,
    ) -> Bsim4Evaluation:
        key = (float(Vs), float(Vd), float(Vg), frequency_hz)
        cached = self._evaluations.get(key)
        if cached is not None:
            self._evaluations.move_to_end(key)
            return cached
        result = self._BACKEND.evaluate(
            self.model_card,
            self.instance_card,
            Bsim4Bias(
                drain=Vd,
                gate=Vg,
                source=Vs,
                bulk=self.vb,
                temperature_k=self.temperature,
            ),
            frequency_hz=frequency_hz,
        )
        self._evaluations[key] = result
        while len(self._evaluations) > self._EVAL_CACHE_MAX:
            self._evaluations.popitem(last=False)
        return result

    def get_Idc(self, Vs: float, Vd: float, Vg: float) -> float:
        return float(self._evaluate(Vs, Vd, Vg).terminal_currents[0])

    def get_terminal_currents(self, Vs: float, Vd: float, Vg: float) -> np.ndarray:
        return self._evaluate(Vs, Vd, Vg).terminal_currents

    def get_op(self, Vs: float, Vd: float, Vg: float) -> Tuple:
        self._evaluate(Vs, Vd, Vg)
        return ()

    def get_operating_point(self, Vs: float, Vd: float, Vg: float) -> Dict[str, float]:
        op = dict(self._evaluate(Vs, Vd, Vg).operating_point)
        op.update({"vds": float(Vd - Vs), "vgs": float(Vg - Vs)})
        return op

    def get_ss_params(self, Vs: float, Vd: float, Vg: float) -> Dict[str, float]:
        result = self._evaluate(Vs, Vd, Vg)
        matrix = result.conductance
        capacitance = result.capacitance
        return {
            "gm": max(float(matrix[0, 1]), 0.0),
            "gds": max(float(matrix[0, 0]), 1e-15),
            "gmb": float(matrix[0, 3]),
            "Cgs": max(float(-capacitance[1, 2]), 0.0),
            "Cgd": max(float(-capacitance[1, 0]), 0.0),
            "Ich": abs(float(result.terminal_currents[0])),
        }

    def get_terminal_linearization(self, Vs: float, Vd: float, Vg: float):
        result = self._evaluate(Vs, Vd, Vg)
        return result.conductance, result.capacitance

    def get_terminal_noise(self, Vs: float, Vd: float, Vg: float, frequency: float):
        noise = self._evaluate(Vs, Vd, Vg, float(frequency)).noise
        if noise is None:
            raise RuntimeError("native BSIM4 backend returned no noise data")
        return noise

    def get_capacitances(self, Vs: float, Vd: float, Vg: float):
        params = self.get_ss_params(Vs, Vd, Vg)
        return params["Cgs"], params["Cgd"]

    def get_noise_psd(self, Vs: float, Vd: float, Vg: float, frequency: float):
        noise = self.get_terminal_noise(Vs, Vd, Vg, frequency)
        white = max(float(noise.components["white"][0, 0].real), 0.0)
        flicker = max(float(noise.components["flicker"][0, 0].real), 0.0)
        return white, flicker

    def get_capacitance_charges_from_op(self, *args):
        raise NotImplementedError(
            "native BSIM4 transient uses the four-terminal charge backend")

    def get_capacitance_branch_terms_from_op(self, *args):
        raise NotImplementedError(
            "native BSIM4 transient uses the four-terminal charge backend")

    def get_otft_params(self):
        raise NotImplementedError(
            "native BSIM4 devices do not use the OTFT scalar parameter bundle")

    def get_terminal_charges(self, Vs: float, Vd: float, Vg: float) -> np.ndarray:
        return self._evaluate(Vs, Vd, Vg).terminal_charges

    terminal_charges = get_terminal_charges

    def create_native_solver_handle(self):
        """Return a dedicated mutable C handle for one compiled solver run."""
        return self._BACKEND.create_device(
            self.model_card, self.instance_card, self.temperature)

    def lease_native_solver_handle(self):
        """Pin a reusable native handle for one DC/AC analysis."""
        return self._BACKEND.lease_device(
            self.model_card, self.instance_card, self.temperature)


__all__ = ["DeviceCardInfo", "NativeBsim4Fet", "clear_card_cache"]
