"""CircuitOpt device-model adapter for native Cadence GPDK045 MOS."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Mapping, Tuple

import numpy as np

from ...compact_models.bsim4 import (
    Bsim4Bias,
    Bsim4Evaluation,
    NativeBsim4Backend,
)
from ...circuit.device_model import TransistorModel, register_pdk
from .library import load_gpdk045_library, normalize_model, supported_models


_BACKEND = NativeBsim4Backend()


class _Gpdk045NativeFet(TransistorModel):
    """One GPDK045 MOS evaluated by the in-process BSIM4 backend.

    ``W``/``L`` are drawn sizes in micrometres. ``mismatch`` is the pair of
    standard-normal draws the deck calls ``misa1``/``misa2`` (Pelgrom-scaled
    inside the wrapper); ``process`` maps the deck's global ``random1`` ...
    ``random24`` draws and applies only with ``corner="mc"``. ``layout``
    picks the instance diffusion geometry: ``"virtuoso"`` (default) netlists
    what the Virtuoso CDF does, ``"wrapper"`` keeps the deck's defaults.
    """

    POLARITY = "nmos"
    TYPE = 1
    HAS_TERMINAL_LINEARIZATION = True
    HAS_TERMINAL_NOISE = True
    TRANSIENT_BACKEND = "bsim4_native"
    SUPPORTS_MULTIPLICITY = True
    CONSUMES_BINDING_METADATA = True
    _EVAL_CACHE_MAX = 32

    def __init__(
        self,
        W: float = 1.0,
        L: float = 0.045,
        NF: int = 1,
        *,
        corner: str = "tt",
        vb: float = 0.0,
        temperature: float = 300.15,
        mismatch: tuple[float, float] = (0.0, 0.0),
        process: Mapping[str, float] | None = None,
        mult: int = 1,
        layout: str = "virtuoso",
        instance: Mapping[str, float | str] | None = None,
        _binding_pdk: str = "gpdk045",
        _binding_model: str | None = None,
        _binding_section: str | None = None,
        _binding_bin: str = "auto",
        **parameters,
    ):
        if parameters:
            names = ", ".join(sorted(parameters))
            raise TypeError(f"unsupported native GPDK045 instance parameters: {names}")
        self.W = float(W)
        self.L = float(L)
        self.NF = int(NF)
        self.mult = int(mult)
        self.corner = str(corner).lower()
        self.vb = float(vb)
        self.temperature = float(temperature)
        self.g_area = self.W * self.L * self.mult
        self.kcl_sign = -1.0 if self.TYPE > 0 else 1.0
        model = _binding_model or self.POLARITY
        if normalize_model(model).polarity != self.POLARITY:
            raise ValueError(
                f"GPDK045 model {model!r} is not a {self.POLARITY} device")
        card, self.model_card, self.instance_card = load_gpdk045_library().device_cards(
            self.POLARITY,
            pdk=_binding_pdk,
            model=model,
            section=_binding_section or self.corner,
            bin_selector=_binding_bin,
            width_um=self.W,
            length_um=self.L,
            nf=self.NF,
            mult=self.mult,
            corner=self.corner,
            temperature_c=self.temperature - 273.15,
            mismatch=tuple(mismatch),
            process=process,
            layout=layout,
            instance=instance,
        )
        self.card = card
        self.bin_name = card.bin_name
        self._evaluations: OrderedDict[tuple, Bsim4Evaluation] = OrderedDict()

    def _evaluate(self, Vs: float, Vd: float, Vg: float,
                  frequency_hz: float | None = None) -> Bsim4Evaluation:
        key = (float(Vs), float(Vd), float(Vg), frequency_hz)
        cached = self._evaluations.get(key)
        if cached is not None:
            self._evaluations.move_to_end(key)
            return cached
        result = _BACKEND.evaluate(
            self.model_card,
            self.instance_card,
            Bsim4Bias(drain=Vd, gate=Vg, source=Vs, bulk=self.vb,
                      temperature_k=self.temperature),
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
        return _BACKEND.create_device(
            self.model_card, self.instance_card, self.temperature)

    def lease_native_solver_handle(self):
        return _BACKEND.lease_device(
            self.model_card, self.instance_card, self.temperature)


class Gpdk045NativeNfet(_Gpdk045NativeFet):
    POLARITY = "nmos"
    TYPE = 1


class Gpdk045NativePfet(_Gpdk045NativeFet):
    POLARITY = "pmos"
    TYPE = -1


def _registry() -> dict[str, type]:
    """One key per bindable name: short (``nmos_lvt``), Virtuoso cell
    (``nmos1v_lvt``) and Spectre wrapper (``g45n1lvt``) all resolve to the same
    flavour, so an imported netlist keeps the threshold flavour it used."""
    return {
        name: (Gpdk045NativeNfet if normalize_model(name).polarity == "nmos"
               else Gpdk045NativePfet)
        for name in supported_models()
    }


register_pdk("gpdk045", _registry(), default=False)
