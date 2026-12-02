"""Periodic AC (PAC) around a PSS orbit.

The solver operates on an already-computed PSS orbit. A time-invariant orbit
reduces exactly to ordinary AC; every other orbit is solved on the engine's
own discretization of it (:mod:`circuitopt.analysis.periodic_discrete`): the
steps and integration rows the transient took, with no resampling and no
sideband truncation.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .ac_solver import bw_from_gain, ac_solve
from ..circuit.device_factory import (
    apply_silicon_corner,
    resolve_binding,
)
from ..run_contract import SimulationInvalid
from ..circuit.topology import Topology

if TYPE_CHECKING:
    from ..circuit.device_factory import CircuitBinding


def _merge_sizes_and_nf(sizes, nf, pss_result):
    all_sizes = dict(pss_result.get("all_sizes", sizes))
    all_sizes.update(pss_result.get("switch_sizes", {}))

    if "all_nf" in pss_result and nf is None:
        all_nf = pss_result["all_nf"]
    else:
        if isinstance(nf, dict):
            all_nf = dict(nf)
        elif nf is None:
            all_nf = {}
        else:
            all_nf = {"__global__": nf}
        if "__global__" in all_nf:
            global_nf = all_nf.pop("__global__")
            all_nf = {name: global_nf for name in all_sizes}
        all_nf.update(pss_result.get("switch_nf", {}))
    if not all_nf:
        all_nf = None
    return all_sizes, all_nf


def _is_constant_wave(values, tol=1e-12):
    arr = np.asarray(values, float)
    if arr.size == 0:
        return True
    scale = max(1.0, float(np.max(np.abs(arr))))
    return float(np.max(arr) - np.min(arr)) <= float(tol) * scale


def _drive_norm(input_drives, ac_drives):
    vals = list(ac_drives.values()) if ac_drives else list(input_drives.values())
    if not vals:
        return 1.0
    if len(vals) > 1 and max(vals) > min(vals):
        return float(max(vals) - min(vals))
    return float(max(abs(v) for v in vals) or 1.0)


def _try_lti_ac_fast_path(sizes, bias, freqs, pss_result, input_drive, nf,
                          corner=None,
                          model_types=None, device_kwargs=None):
    """Use ordinary AC when the supplied PSS orbit is time invariant.

    This is an exact reduction for static operating points.  It is deliberately
    conservative: any time-varying orbit/input/current source or complex phased
    drive goes to the discrete orbit operator.
    """
    topo = pss_result["topology"]
    if pss_result.get("current_inputs"):
        return None
    if any(not _is_constant_wave(v) for v in pss_result.get("inputs", {}).values()):
        return None
    if any(not _is_constant_wave(pss_result["nodes"][node]) for node in topo.solved):
        return None
    drives = {str(k): complex(v) for k, v in input_drive.items()}
    if any(abs(v.imag) > 0.0 for v in drives.values()):
        return None

    tbias = dict(pss_result.get("bias", bias))
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})
    input_drives = {}
    ac_drives = {}
    consumed = set()

    for node, key in node_inputs.items():
        if key not in drives:
            continue
        if node not in topo.rails:
            return None
        ref = topo.rails[node]
        dc_val = float(np.asarray(pss_result["inputs"][key], float)[0])
        if isinstance(ref, str):
            tbias[ref] = dc_val
        elif abs(float(ref) - dc_val) > 1e-9 * max(1.0, abs(dc_val)):
            return None
        ac_drives[str(node)] = float(drives[key].real)
        consumed.add(key)

    transient_inputs = dict(getattr(topo, "transient_inputs", {}) or {})
    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in transient_inputs.items():
        if key not in drives:
            continue
        if dev not in dev_by_name:
            return None
        gate = dev_by_name[dev][1]
        if gate in topo.idx or gate not in topo.rails:
            return None
        ref = topo.rails[gate]
        dc_val = float(np.asarray(pss_result["inputs"][key], float)[0])
        if isinstance(ref, str):
            tbias[ref] = dc_val
        elif abs(float(ref) - dc_val) > 1e-9 * max(1.0, abs(dc_val)):
            return None
        input_drives[str(dev)] = float(drives[key].real)
        consumed.add(key)

    if consumed != set(drives):
        return None
    if not input_drives and not ac_drives:
        return None

    fast_topo = Topology(
        solved=topo.solved,
        devices=topo.devices,
        rails=topo.rails,
        outputs=topo.outputs,
        input_drives=input_drives,
        ac_drives=ac_drives,
        load_caps=topo.load_caps,
        dc_guesses=[dict(zip(topo.solved, np.asarray(pss_result["x0"], float)))],
        aliases=topo.aliases,
        transient_inputs=topo.transient_inputs,
        resistors=topo.resistors,
        capacitors=topo.capacitors,
        isources=topo.isources,
        vccs=topo.vccs,
        vsources=topo.vsources,
        vcvs=topo.vcvs,
        cccs=topo.cccs,
        ccvs=topo.ccvs,
        dc_tol=topo.dc_tol,
        require_dc_in_box=topo.require_dc_in_box,
        model_types=getattr(topo, "model_types", None),
        device_kwargs=getattr(topo, "device_kwargs", None),
    )
    ac = ac_solve(
        sizes, tbias, freqs, topo=fast_topo, nf=nf, corner=corner,
        x0_guess=dict(zip(topo.solved, np.asarray(pss_result["x0"], float))),
        model_types=model_types, device_kwargs=device_kwargs,
    )
    if ac is None:
        return None
    norm = _drive_norm(input_drives, ac_drives)
    response = np.asarray(ac["response"], complex) * norm
    gains = np.abs(response)
    return {
        "freqs": np.asarray(freqs, float),
        "response": response,
        "gains": gains,
        "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300))
        if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result,
        "input_drive": input_drive,
        "pacmag": 1.0,
        "pac_cache_enabled": False,
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "lti_ac_fast_path",
        "ac": ac,
    }


def _discrete_pac(all_sizes, tbias, freqs, *, pss_result, input_drive, all_nf,
                  cache=True, pacmag=1.0):
    """PAC on the engine's own discretization of the orbit (see
    :mod:`circuitopt.analysis.periodic_discrete`): no resampling, no cell averaging,
    every drive (rail, vsource or current input) and every bordered system
    through the record's own input couplings."""
    from .periodic_discrete import build_operator, orbit_record

    topo = pss_result["topology"]
    orbit_inputs = pss_result.get("inputs", {}) or {}
    missing = sorted(key for key in input_drive if key not in orbit_inputs)
    if missing:
        raise ValueError(
            f"PAC input_drive key(s) {missing} are not input waveforms of the "
            f"PSS orbit (its inputs are {sorted(orbit_inputs)})")
    t_setup0 = time.perf_counter()
    record = orbit_record(all_sizes, all_nf, tbias, pss_result,
                          input_keys=sorted(input_drive), noise=True,
                          cache=cache)
    op = build_operator(
        record, topo, drive=input_drive, cache=cache,
        cache_store=pss_result.setdefault("_discrete_operator_cache", {}),
        analysis="pac")
    setup_time = time.perf_counter() - t_setup0
    with np.errstate(over="ignore", invalid="ignore"):
        response = op.pac(freqs)
    if not np.all(np.isfinite(response)):
        bad = float(freqs[int(np.argmin(np.isfinite(response)))])
        raise SimulationInvalid(
            "non_finite_result",
            f"PAC response became non-finite at {bad} Hz",
            analysis="pac",
        )
    gains = np.abs(response)
    return {
        "freqs": freqs, "response": response, "gains": gains, "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300)) if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result, "input_drive": input_drive, "pacmag": float(pacmag),
        "pac_cache_enabled": bool(cache),
        "pac_discrete_setup_time_s": float(setup_time),
        "pac_discrete_steps": int(op.M - 1),
        "pac_state_size": int(op.S),
        "pac_discrete_charge_rows": int(len(op.R)),
        "pac_device_internal_states": int(op.n_internal),
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "pss_discrete_orbit",
    }


def pac_solve(sizes: Mapping[str, tuple[float, float]], bias: Mapping[str, float],
              freqs: np.ndarray, *, pss_result: dict,
              input_drive: Mapping[str, complex],
              nf: int | Mapping[str, int] | None = None,
              corner: str | Mapping[str, Any] | None = None,
              pacmag: float = 1.0,
              cache_linearization: bool = True,
              lti_fast_path: bool = True,
              binding: CircuitBinding | None = None) -> dict:
    """Solve sideband-0 PAC around a PSS orbit.

    Parameters
    ----------
    sizes, bias
        Device sizes and bias dictionary for the topology in ``pss_result``.
    freqs
        Baseband PAC frequencies in Hz.
    pss_result
        Result returned by :func:`circuitopt.analysis.pss_solver.pss_solve` or a wrapper that
        preserves its fields. It must contain ``topology``, ``t``, ``nodes``,
        ``x0`` and ``inputs``.
    input_drive
        Mapping ``input_key -> complex amplitude`` for a 1-unit small-signal
        ``exp(j*w*t)`` drive.  For a differential input, use e.g.
        ``{"vip": 0.5, "vin": -0.5}``. Every key must be one of the orbit's
        input waveforms.
    cache_linearization
        Keep the orbit record and its factored operator on ``pss_result`` so
        later PAC/PNoise calls on the same orbit reuse them.
    lti_fast_path
        Reduce a time-invariant orbit to ordinary AC (exact).
    binding
        Optional :class:`CircuitBinding`. Only its ``nf`` and ``corner`` fill in
        for the matching signature kwargs -- ``topo``/``model_types``/
        ``device_kwargs`` travel with ``pss_result`` and are NOT overridden.
        Explicit non-None ``nf``/``corner`` still win, and both still fall back to
        ``pss_result`` after this.

    The response is solved on the engine's own discretization of the orbit --
    its steps and integration rows, no resampling (see
    :mod:`circuitopt.analysis.periodic_discrete`). An orbit whose re-run does
    not converge, or whose operator cannot be built, raises
    :class:`~circuitopt.run_contract.SimulationInvalid`.
    """
    _, nf, corner, _, _, _ = resolve_binding(binding, nf=nf, corner=corner)
    freqs = np.asarray(freqs, float)
    if np.any(freqs < 0.0):
        raise ValueError("PAC frequencies must be non-negative")
    if not input_drive:
        raise ValueError("input_drive must contain at least one driven input key")
    input_drive = dict(input_drive)
    if corner is None:
        corner = pss_result.get("corner")
    # per-device model binding (silicon) travels with the PSS result
    model_types = pss_result.get("model_types")
    device_kwargs = pss_result.get("device_kwargs")
    device_kwargs, corner = apply_silicon_corner(
        model_types, device_kwargs, corner)

    tgrid = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", tgrid[-1] - tgrid[0]))
    if period <= 0.0:
        raise ValueError("PSS result must span one positive period")
    tbias = dict(pss_result.get("bias", bias))
    all_sizes, all_nf = _merge_sizes_and_nf(sizes, nf, pss_result)

    if lti_fast_path:
        fast = _try_lti_ac_fast_path(all_sizes, tbias, freqs, pss_result,
                                     input_drive, all_nf, corner=corner,
                                     model_types=model_types,
                                     device_kwargs=device_kwargs)
        if fast is not None:
            fast["pacmag"] = float(pacmag)
            return fast

    return _discrete_pac(
        all_sizes, tbias, freqs, pss_result=pss_result,
        input_drive=input_drive, all_nf=all_nf,
        cache=cache_linearization, pacmag=pacmag)
