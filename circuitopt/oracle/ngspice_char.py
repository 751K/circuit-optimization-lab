"""Optional ngspice-C device oracle — batch characterization + cache.

The default FreePDK45 backend is the native Berkeley BSIM4 kernel. This module
preserves the historical ngspice characterization grid as an independent
regression oracle for model-card and solver comparisons.

Per-bias ngspice subprocess calls are far too slow for the DC Newton inner loop, and
no ``libngspice`` shared build is present. Instead we exploit that a batch ``.dc``
sweep evaluates thousands of bias points in one process (~0.03 s / 1000 points): one
sweep per ``(model, W, L, corner)`` characterises the whole (Vgs, Vds, Vsb) space into
a grid of Id / gm / gds / Cgs / Cgd, cached to ``data/pdk/freepdk45/*.npz``. Downstream
:class:`circuitopt.oracle.ngspice_device.NgspiceDevice` interpolates that grid (µs / eval), so every
value the solver sees is exact ngspice-C at the grid nodes. gm / gds / caps are read
straight from ngspice op-vars (not differentiated), i.e. true ngspice-C quantities.

The ngspice binary + FreePDK45 cards are resolved from explicit environment variables,
then the project ``.venv``, then legacy/PATH locations. Characterisation is lazy (only
on first use of a geometry), so importing this module needs no toolchain. Override with
``PDK_ROOT`` / ``NGSPICE_BIN``.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..toolchain import ngspice_binary as _resolve_ngspice_binary, pdk_root

_PDK_ROOT = pdk_root()
_FP45_DIR = os.path.join(_PDK_ROOT, "freepdk45")
# The run-ngspice wrapper is vendored in-repo (self-contained); it resolves the
# ngspice binary via NGSPICE_BIN at call time. RUN_NGSPICE can override the
# wrapper path itself (escape hatch for wheel installs).
# Repository root (this module lives at circuitopt/oracle/): the vendored wrapper
# and the characterisation caches are resolved from it, so moving this module
# must not move the cache (data/pdk/<namespace>/*.npz keeps its location).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
_RUN_NGSPICE = os.environ.get(
    "RUN_NGSPICE",
    os.path.abspath(os.path.join(_REPO_ROOT, "tools", "run-ngspice.sh")))
_CACHE_DIR = os.path.join(_REPO_ROOT, "data/pdk/freepdk45")

# op-vars pulled from ngspice at every grid node (order fixed for wrdata parsing)
_OPVARS = ("id", "gm", "gds", "cgs", "cgd")


def _ngspice() -> str:
    if os.path.exists(_RUN_NGSPICE):
        return _RUN_NGSPICE
    return _resolve_ngspice_binary() or "ngspice"


def ngspice_binary() -> "str | None":
    """The ngspice executable the wrapper would run, or ``None`` if unreachable.

    Mirrors ``tools/run-ngspice.sh``: ``$NGSPICE_BIN``, active/project virtual
    environment, then ``PATH``. Returns ``None`` when
    no runnable binary exists, so tests can gate on the *real* ngspice
    dependency rather than on the presence of the (always-vendored) wrapper.
    """
    return _resolve_ngspice_binary()


def ngspice_chain_enabled(override=None) -> bool:
    """Whether same-topology ngspice analyses may be CHAINED into one process.

    The S4 speed lever: foundry macro expansion dominates every ngspice launch
    (~2.9 s per TSMC28 ``nch_mac``/``pch_mac`` instance at parse time), so the
    oracles chain follow-up analyses into the already-parsed process via
    ``alter`` (which never re-expands) instead of paying the parse again.

    Resolution order: an explicit ``override`` (the oracle-level ``chain``
    kwarg) wins when not ``None``; otherwise the environment variable
    ``CIRCUITOPT_NGSPICE_CHAIN`` is read AT CALL TIME (never cached at import)
    — unset or ``"1"`` enables chaining, ``"0"`` disables every lever and
    restores the one-process-per-analysis behaviour byte for byte."""
    if override is not None:
        return bool(override)
    return os.environ.get("CIRCUITOPT_NGSPICE_CHAIN", "1") != "0"


def _run_ngspice(cir: str, out_txt: str, timeout: float, what: str,
                 extra_args=()) -> None:
    """Run one ngspice batch deck, surfacing failures instead of swallowing them.

    ngspice's stderr carries harmless warnings even on a good run, so we key
    failure on the exit code and the output file's existence — never on stderr
    being non-empty. On a non-zero exit, or a silent failure (exit 0 but no
    ``out_txt``), raise :class:`RuntimeError` carrying ``what`` (deck purpose),
    the return code, and the tail of stderr (falling back to stdout) so the
    caller sees what ngspice actually said instead of a downstream
    ``FileNotFoundError`` from :func:`numpy.loadtxt`."""
    proc = subprocess.run([_ngspice(), *extra_args, "-b", cir], capture_output=True,
                          text=True, timeout=timeout)
    tail = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    tail = tail[-800:]
    if proc.returncode != 0:
        raise RuntimeError(
            f"ngspice {what} failed (returncode {proc.returncode}); "
            f"deck={cir}\n--- ngspice output tail ---\n{tail}")
    if not os.path.exists(out_txt):
        raise RuntimeError(
            f"ngspice {what} produced no output {out_txt} (returncode 0, "
            f"silent failure); deck={cir}\n--- ngspice output tail ---\n{tail}")


@dataclass(frozen=True)
class CharGrid:
    """A characterised MOSFET: op-vars on a regular (Vsb, Vds, Vgs) grid.

    ``vgs``/``vds``/``vsb`` are the 1-D axis vectors (device-natural sign: NMOS
    positive, PMOS negative for vgs/vds). ``data`` maps each op-var name to a
    ``(n_vsb, n_vds, n_vgs)`` array. Terminal voltages the solver passes are
    reduced to (Vgs, Vds, Vsb) before lookup by :class:`NgspiceDevice`."""
    vgs: np.ndarray
    vds: np.ndarray
    vsb: np.ndarray
    data: Dict[str, np.ndarray]


# ── grid spec ─────────────────────────────────────────────────────────────────
def _default_grid(polarity: str, vdd: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Vgs, Vds, Vsb) axes for a polarity. FreePDK45 Vdd≈1.0 V; sweep to 1.1×Vdd
    with a small over-range so a solver probing just past the rail stays in-grid."""
    hi = 1.15 * vdd
    vgs = np.round(np.arange(0.0, hi + 1e-9, 0.025), 6)   # 25 mV: gm/gds resolution
    vds = np.round(np.arange(0.0, hi + 1e-9, 0.025), 6)
    vsb = np.round(np.arange(0.0, 0.8 + 1e-9, 0.1), 6)    # 100 mV: body effect
    if polarity == "pmos":                                # natural PMOS sign
        return -vgs, -vds, -vsb
    return vgs, vds, vsb


def _grid_key(model_name, W, L, corner, vgs, vds, vsb, temp_c=27.0,
              suffix="") -> str:
    axes = np.concatenate([vgs, vds, vsb]).tobytes()
    h = hashlib.sha1(axes).hexdigest()[:8]
    tag = "" if abs(temp_c - 27.0) < 1e-9 else f"_T{temp_c:g}"
    return f"{model_name}_{corner}_W{W:g}_L{L:g}_{h}{tag}{suffix}"


def _adapter_cache_dir(adapter) -> str:
    if adapter is None:
        return _CACHE_DIR
    return os.path.join(_REPO_ROOT, "data", "pdk", adapter.cache_namespace)


# ── ngspice batch characterisation ─────────────────────────────────────────────
def _params_suffix(params) -> str:
    """Cache-key tag for extra instance parameters (empty -> legacy key)."""
    if not params:
        return ""
    text = ";".join(f"{k}={float(v):.12g}" for k, v in sorted(params.items()))
    return "_P" + hashlib.sha1(text.encode()).hexdigest()[:8]


def _sweep_one_vsb(card_path, model_name, W, L, vb, vgs, vds, temp_c=27.0,
                   *, polarity="nmos", corner="nom", adapter=None, nf=1, params=None):
    """Run one 2-D ``dc`` sweep (Vgs inner, Vds outer) at a fixed bulk bias → op-vars.

    ``vgs``/``vds`` are the *signed* device-natural axes (NMOS 0→+hi, PMOS 0→−hi);
    ``vb`` is the signed bulk voltage that sets Vsb (NMOS bulk ≤ 0, PMOS bulk ≥ 0,
    source at 0). ``temp_c`` sets the ngspice circuit temperature (°C) so BSIM4's
    temperature equations run at the PVT point. ngspice accepts a negative sweep step
    for the PMOS descent. wrdata flattens the sweep as Vds-blocks of Vgs-rows,
    reshaped to ``(n_vds, n_vgs)``."""
    instance_name = "xchar" if adapter is not None else "mn"
    op_vector = (adapter.op_vector if adapter is not None
                 else lambda name, variable: f"@{name}[{variable}]")
    saves = " ".join(op_vector(instance_name, v) for v in _OPVARS)
    g0, g1, gd = vgs[0], vgs[-1], (vgs[1] - vgs[0])
    d0, d1, dd = vds[0], vds[-1], (vds[1] - vds[0])
    with tempfile.TemporaryDirectory() as td:
        out_txt = os.path.join(td, "out.txt")
        cir = os.path.join(td, "deck.cir")
        if adapter is None:
            title = f"* freepdk45 char {model_name} W={W:g} L={L:g} vb={vb:g} T={temp_c:g}"
            preamble = [f'.include "{card_path}"']
            instance = f"mn d g s b {model_name} w={W:g}u l={L:g}u"
            command_args = ()
        else:
            title = f"* {adapter.name} char {model_name} W={W:g} L={L:g} nf={nf}"
            preamble = adapter.characterization_preamble(corner, polarity, card_path)
            instance = adapter.characterization_instance(
                name=instance_name, polarity=polarity, width_um=W, length_um=L, nf=nf,
                params=params)
            command_args = adapter.command_args
        deck = (title + "\n" + "\n".join(preamble) + "\n"
                f".options temp={temp_c:g}\n"
                f"{instance}\n"
                f"vd d 0 {d0:g}\nvg g 0 {g0:g}\nvs s 0 0\nvb b 0 {vb:g}\n"
                f".control\nset filetype=ascii\nsave {saves}\n"
                f"dc vg {g0:g} {g1:g} {gd:g} vd {d0:g} {d1:g} {dd:g}\n"
                f"wrdata {out_txt} {saves}\n.endc\n.end\n")
        with open(cir, "w") as fh:
            fh.write(deck)
        _run_ngspice(cir, out_txt, timeout=120, what="dc-sweep",
                     extra_args=command_args)
        raw = np.loadtxt(out_txt)
    # wrdata writes (scale, value) column-pairs; values are the even columns.
    vals = raw[:, 1::2]                        # (n_rows, n_opvars)
    n_vgs, n_vds = len(vgs), len(vds)
    if vals.shape[0] != n_vgs * n_vds:
        raise RuntimeError(
            f"freepdk45 char {model_name}: dc sweep returned {vals.shape[0]} rows, "
            f"expected {n_vgs * n_vds} ({n_vds} Vds × {n_vgs} Vgs)")
    out = {}
    for j, name in enumerate(_OPVARS):
        values = vals[:, j].reshape(n_vds, n_vgs)   # (Vds, Vgs)
        out[name] = (adapter.normalize_op_data(name, values)
                     if adapter is not None else values)
    return out


def characterize(card_path, model_name, polarity, W, L, corner, vdd=1.0,
                 temp_c=27.0, *, adapter=None, nf=1, params=None) -> CharGrid:
    """Characterise one FreePDK45 FET into a cached :class:`CharGrid`.

    One ngspice ``dc`` sweep per Vsb slice; the slices stack into
    ``(n_vsb, n_vds, n_vgs)`` op-var arrays. Cached to ``data/pdk/freepdk45/*.npz``
    (so reuse needs no ngspice) and returned. ``vdd`` sets the sweep ceiling;
    ``temp_c`` the device temperature (°C, keyed into the cache for PVT)."""
    vgs, vds, vsb = _default_grid(polarity, vdd)
    cache_dir = _adapter_cache_dir(adapter)
    os.makedirs(cache_dir, exist_ok=True)
    suffix = (f"_NF{int(nf)}{adapter.cache_tag}" if adapter is not None
              else "") + _params_suffix(params)
    cache = os.path.join(cache_dir,
                         _grid_key(model_name, W, L, corner, vgs, vds, vsb,
                                   temp_c, suffix=suffix) + ".npz")
    if os.path.exists(cache):
        d = np.load(cache)
        data = {n: d[f"op_{n}"] for n in _OPVARS}
        return CharGrid(d["vgs"], d["vds"], d["vsb"], data)
    if not os.path.exists(card_path):
        raise RuntimeError(f"FreePDK45 card not found at {card_path}; set PDK_ROOT")
    # Sweep in the device-natural polarity: NMOS vg/vd 0→+hi with bulk ≤ 0; PMOS
    # vg/vd 0→−hi with bulk ≥ 0 (source at 0). Vsb = Vs − Vb, so bulk = −Vsb(nmos) /
    # +|Vsb|(pmos); the signed axis vectors carry the polarity into the sweep.
    stack = {n: [] for n in _OPVARS}
    for sb in np.abs(vsb):
        vb = sb if polarity == "pmos" else -sb
        slc = _sweep_one_vsb(
            card_path, model_name, W, L, vb, vgs, vds, temp_c,
            polarity=polarity, corner=corner, adapter=adapter, nf=nf, params=params)
        for n in _OPVARS:
            stack[n].append(slc[n])
    data = {n: np.stack(stack[n], axis=0) for n in _OPVARS}   # (Vsb, Vds, Vgs)
    np.savez(cache, vgs=vgs, vds=vds, vsb=vsb, **{f"op_{n}": data[n] for n in _OPVARS})
    return CharGrid(vgs, vds, vsb, data)


# ── noise characterisation (exact ngspice-C via .noise) ─────────────────────────
# Noise varies smoothly with bias, so a coarser grid than the DC sweep suffices;
# each point is one ngspice `.noise` (the loop-in-one-process idiom mis-fires on
# per-bias re-solve, so we spawn per point — still cached, first-use only).
def _noise_grid(polarity: str, vdd: float):
    hi = 1.1 * vdd
    # Fine in Vgs: S_flicker varies steeply (orders of magnitude) with Vgs, so a
    # coarse grid + linear interp systematically over-estimates flicker; NgspiceDevice
    # interpolates these in log-space, but a fine axis keeps the residual small too.
    vgs = np.round(np.linspace(0.15 * vdd, hi, 14), 6)    # skip deep subthreshold
    vds = np.round(np.linspace(0.2 * vdd, hi, 5), 6)
    vsb = np.array([0.0, 0.4 * vdd])
    if polarity == "pmos":
        return -vgs, -vds, -vsb
    return vgs, vds, vsb


def _noise_one(card_path, model_name, W, L, vgs, vds, vb, temp_c=27.0, *,
               polarity="nmos", corner="nom", adapter=None, nf=1, params=None):
    """One ngspice ``.noise`` at a bias → (S_thermal, S_flicker@1Hz [A²/Hz], ef).

    An ideal drain source holds Vds so the device's drain-noise current flows
    through it; a 1 Ω CCVS mirrors that current to a node whose output-noise ASD
    equals √S_id. Sweeping 1 Hz→100 GHz and fitting S_id(f)=A+B/f**ef
    (:func:`fit_drain_noise`) splits white channel noise (A) from the flicker
    coefficient (B) and slope (ef) — all exact ngspice-C BSIM4 (tnoimod/fnoimod).
    ``temp_c``
    sets the device temperature (°C)."""
    with tempfile.TemporaryDirectory() as td:
        out_txt = os.path.join(td, "out.txt")
        cir = os.path.join(td, "deck.cir")
        if adapter is None:
            title = f"* fp45 noise {model_name}"
            preamble = [f'.include "{card_path}"']
            instance = f"mn d g s b {model_name} w={W:g}u l={L:g}u"
            command_args = ()
        else:
            title = f"* {adapter.name} noise {model_name}"
            preamble = adapter.characterization_preamble(corner, polarity, card_path)
            instance = adapter.characterization_instance(
                name="xchar", polarity=polarity, width_um=W, length_um=L, nf=nf,
                params=params)
            command_args = adapter.command_args
        deck = (title + "\n" + "\n".join(preamble) + "\n"
                f".options temp={temp_c:g}\n"
                f"{instance}\n"
                f"vd d 0 {vds:g}\nvg g 0 {vgs:g} ac 1\nvs s 0 0\nvb b 0 {vb:g}\n"
                f"hn out 0 vd 1\nrout out 0 1e12\n"
                f".control\nset filetype=ascii\nnoise v(out) vg dec 4 1 1e11\n"
                f"setplot noise1\nwrdata {out_txt} onoise_spectrum\n.endc\n.end\n")
        with open(cir, "w") as fh:
            fh.write(deck)
        _run_ngspice(cir, out_txt, timeout=60, what="noise",
                     extra_args=command_args)
        raw = np.loadtxt(out_txt)
    f, asd = raw[:, 0], raw[:, 1]            # onoise_spectrum is ASD [V/√Hz] = √S_id
    return fit_drain_noise(f, asd ** 2)


_EF_GRID = np.round(np.arange(0.5, 1.5001, 0.005), 6)


def fit_drain_noise(f, s_id):
    """Fit ``S_id(f) = A + B / f**ef`` → ``(A, B, ef)``.

    The fit minimises the RELATIVE error: ``S_id`` spans ~10 decades between 1 Hz
    and the white floor, so an unweighted fit is decided by the lowest
    frequencies alone and dumps any 1/f-slope mismatch into ``A`` (TSMC28's
    ``ef≈0.88`` gave a white floor 10^4-10^5 too high). BSIM4's flicker slope is
    ``ef``, not exactly 1, so it is fitted too (grid over 0.5..1.5, linear
    least squares for ``A, B`` at each).
    """
    f = np.asarray(f, dtype=float)
    s_id = np.asarray(s_id, dtype=float)
    keep = (f > 0) & (s_id > 0) & np.isfinite(s_id)
    f, s_id = f[keep], s_id[keep]
    best = None
    for ef in _EF_GRID:
        basis = np.column_stack([np.ones_like(f), f ** -ef]) / s_id[:, None]
        coef, *_ = np.linalg.lstsq(basis, np.ones_like(f), rcond=None)
        coef = np.maximum(coef, 0.0)
        resid = float(np.sum((basis @ coef - 1.0) ** 2))
        if best is None or resid < best[0]:
            best = (resid, float(coef[0]), float(coef[1]), float(ef))
    return best[1], best[2], best[3]


# v2: relative-error A + B/f**ef fit (the v1 "_noise.npz" fit was unweighted 1/f).
_NOISE_CACHE_SUFFIX = "_noise_v2.npz"


@dataclass(frozen=True)
class NoiseGrid:
    """(S_thermal, S_flicker@1Hz) [A²/Hz] and the flicker slope ``ef`` on a coarse
    (Vsb, Vds, Vgs) grid: S_id(f) = S_thermal + S_flicker@1Hz / f**ef."""
    vgs: np.ndarray
    vds: np.ndarray
    vsb: np.ndarray
    s_thermal: np.ndarray
    s_flicker_1hz: np.ndarray
    flicker_exponent: np.ndarray


def characterize_noise(card_path, model_name, polarity, W, L, corner, vdd=1.0,
                       temp_c=27.0, *, adapter=None, nf=1, params=None) -> NoiseGrid:
    """Characterise drain-noise (S_thermal, S_flicker@1Hz) over a coarse grid, cached.

    Exact ngspice-C BSIM4 noise per bias (:func:`_noise_one`); the grid is coarser
    than the DC sweep because noise is smooth, and cached to ``*_noise.npz`` so IRN
    reuse needs no ngspice. ``temp_c`` sets the device temperature (°C, keyed)."""
    vgs, vds, vsb = _noise_grid(polarity, vdd)
    cache_dir = _adapter_cache_dir(adapter)
    os.makedirs(cache_dir, exist_ok=True)
    suffix = (f"_NF{int(nf)}{adapter.cache_tag}" if adapter is not None
              else "") + _params_suffix(params)
    key = _grid_key(model_name, W, L, corner, vgs, vds, vsb, temp_c, suffix=suffix)
    cache = os.path.join(cache_dir, key + _NOISE_CACHE_SUFFIX)
    if os.path.exists(cache):
        d = np.load(cache)
        return NoiseGrid(d["vgs"], d["vds"], d["vsb"], d["s_thermal"],
                         d["s_flicker_1hz"], d["flicker_exponent"])
    legacy = os.path.join(cache_dir, key + "_noise.npz")
    if adapter is None and os.path.exists(legacy):
        # FreePDK45 grids from the old unweighted A+B/f fit. Its cards have
        # ef=1, where that fit was exact, so existing local caches stay
        # usable with ef=1. Adapter
        # caches (TSMC28, ...) are not reused: their ef!=1 corrupted the fit.
        d = np.load(legacy)
        return NoiseGrid(d["vgs"], d["vds"], d["vsb"], d["s_thermal"],
                         d["s_flicker_1hz"], np.ones_like(d["s_thermal"]))
    if not os.path.exists(card_path):
        raise RuntimeError(f"FreePDK45 card not found at {card_path}; set PDK_ROOT")
    sh = (len(vsb), len(vds), len(vgs))
    s_th = np.zeros(sh)
    s_fl = np.zeros(sh)
    s_ef = np.ones(sh)
    for i, sb in enumerate(vsb):
        vb = -sb                                  # bulk = −Vsb (source at 0); sb signed
        for j, vd in enumerate(vds):
            for k, vg in enumerate(vgs):
                s_th[i, j, k], s_fl[i, j, k], s_ef[i, j, k] = _noise_one(
                    card_path, model_name, W, L, vg, vd, vb, temp_c,
                    polarity=polarity, corner=corner, adapter=adapter, nf=nf,
                    params=params)
    np.savez(cache, vgs=vgs, vds=vds, vsb=vsb, s_thermal=s_th, s_flicker_1hz=s_fl,
             flicker_exponent=s_ef)
    return NoiseGrid(vgs, vds, vsb, s_th, s_fl, s_ef)
