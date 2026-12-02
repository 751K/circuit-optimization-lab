"""
Small-signal NOISE solver for the AFE, built on the same validated MNA used by
ac_solver/ac_mna.

Method (matches what Spectre does):
  1. DC solve -> operating point of every device (reuse ac_solver.ac_solve).
  2. Build the SAME 6-node small-signal Y matrix as the AC analysis. For noise
     the inputs vip/vin carry no signal, so the M7/M8 gates are AC ground; the
     Y matrix is therefore identical to the AC Y (vip/vin only ever sat in the
     AC RHS).
  3. Each transistor's channel produces a drain-source current-noise PSD
     S_id(f) = S_thermal + S_flicker(f)   [A^2/Hz]   (pmos_tft_model.get_noise_psd)
     Inject a unit current between that device's drain and source nodes, solve,
     and read the transimpedance to the differential output:
         Z_k(f) = (vop - von) / i_inject
     The device's output-noise contribution PSD is |Z_k|^2 * S_id_k.
  4. Sum over devices (uncorrelated) -> total differential output noise PSD.
  5. Refer to the amplifier input through the validated gain |H_amp(f)| to get
     the input-referred noise (IRN), the spec quantity.

Ground-truth check (Cadence Spectre, afe_gt/tb_noise.raw/noiseAnal.noise):
  total output 0.05-100 Hz = 2010 uVrms ; IRN = 209.6 uVrms ;
  M12=M13=47%, M14=M15=1.7%, M7=M8=1.1%, M9=M10=0.3%.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from ..circuit.device_model import create_device, get_default_model_type
from .ac_solver import ac_solve
from ..circuit.device_factory import (apply_silicon_corner, build_devices, dev_corner,
                             dev_nf, resolve_binding)
from ..circuit.topology import AFE_TOPO
from ..circuit.compiled_topology import CompiledTopology
from .. import diagnostics
from ..run_contract import ModelEvaluationError, SimulationInvalid, ensure_analysis_valid

if TYPE_CHECKING:
    from ..circuit.device_factory import CircuitBinding


_KB = 1.380649e-23          # Boltzmann constant [J/K]
_TEMP = 300.15              # physical temperature for resistor thermal noise [K]


def _resistor_noise_temperature(devices) -> float:
    """Infer the circuit ambient temperature from explicitly bound MOS models."""
    temperatures = [
        float(device.temperature)
        for device in (devices or {}).values()
        if hasattr(device, "temperature")
    ]
    if not temperatures:
        return _TEMP
    reference = temperatures[0]
    if not np.isfinite(reference) or reference <= 0.0:
        raise SimulationInvalid(
            "invalid_temperature",
            "MOS temperature must be positive finite kelvin",
            analysis="noise",
        )
    if any(not np.isclose(value, reference, rtol=0.0, atol=1e-9)
           for value in temperatures[1:]):
        raise SimulationInvalid(
            "inconsistent_temperature",
            "resistor thermal noise requires one shared circuit temperature",
            analysis="noise",
        )
    return reference


def device_psd(W, L, Vs, Vd, Vg, freqs, corner=None, nf=1, model_type=None,
               device_kwargs=None, dev_inst=None):
    """Drain-current noise PSD A^2/Hz over freqs: S_th + S_fl_1Hz/f."""
    if dev_inst is None:
        kwargs = {
            key: value for key, value in (device_kwargs or {}).items()
            if key not in {"section", "bin"}
            and not str(key).startswith("_binding_")
        }
        t = create_device(model_type or get_default_model_type(), W=W, L=L, NF=nf,
                          **(corner or {}), **kwargs)
    else:
        t = dev_inst
    try:
        S_th, S_fl_1 = t.get_noise_psd(Vs, Vd, Vg, frequency=1.0)
    except Exception as exc:
        raise ModelEvaluationError(
            str(model_type or "device"), "noise PSD evaluation", exc) from exc
    return S_th + S_fl_1 / freqs, S_th, S_fl_1


@dataclass(frozen=True)
class NoiseSource:
    """One uncorrelated group of small-signal noise currents.

    ``ports`` lists ``(p, q)`` node-name pairs; port ``k`` carries a noise
    current flowing from ``p`` to ``q`` (into ``q``). A fixed node (rail, AC
    ground) is ``None``. ``psd`` is the one-sided cross-spectral density of the
    port currents, shape ``(F, k, k)`` in A^2/Hz: a channel or resistor is one
    port with a 1x1 matrix, a terminal-noise compact model is up to three
    correlated ports (drain, gate, source) each injected from ground.
    ``components`` holds named parts of ``psd`` (``white``/``flicker``) when the
    model reports them; ``split`` keeps the legacy ``(S_th, S_fl_1Hz)`` pair of a
    channel source.
    """
    name: str
    kind: str                       # "channel" | "terminal" | "resistor"
    ports: tuple
    psd: np.ndarray
    components: Mapping[str, np.ndarray] | None = None
    split: tuple | None = None


def _node_name(plan, term):
    return plan.solved[term[1]] if term[0] == "n" else None


def _native_terminal_noise(dev_inst, bpts, freqs):
    """Batched BSIM4 terminal-noise matrices ``(total, flicker)`` or ``None``."""
    if not (dev_inst and bpts and all(
        getattr(dev_inst[name], "HAS_TERMINAL_NOISE", False)
        and callable(getattr(dev_inst[name], "create_native_solver_handle", None))
        for name in bpts
    )):
        return None
    from ..compact_models.bsim4 import NativeBsim4Backend

    native_handles = []
    try:
        native_handles = [
            dev_inst[name].create_native_solver_handle() for name in bpts
        ]
        terminals = np.asarray([
            (Vd, Vg, Vs, float(getattr(dev_inst[name], "vb", 0.0)))
            for name, (Vs, Vd, Vg) in bpts.items()
        ], dtype=float)
        NativeBsim4Backend.evaluate_batch(native_handles, terminals)
        # Contiguous, not merely float64: a strided caller array (an ngspice
        # frequency column, say) would otherwise be rejected by the batch ABI
        # and silently demote this to the scalar terminal-noise path.
        return NativeBsim4Backend.noise_batch(
            native_handles, np.ascontiguousarray(freqs, dtype=float))
    except Exception as exc:
        diagnostics.note(
            "model.terminal_noise_batch_fallback", exc,
            detail="BSIM4 noise batch unavailable; using scalar terminal noise",
        )
        return None
    finally:
        for handle in native_handles:
            handle.close()


def _scalar_terminal_noise(name, dev, bias_point, freqs):
    """Per-frequency terminal-noise matrices: total plus named components."""
    Vs, Vd, Vg = bias_point
    total = np.zeros((len(freqs), 4, 4), dtype=complex)
    parts = {"white": None, "flicker": None}
    for fi, frequency in enumerate(freqs):
        try:
            noise = dev.get_terminal_noise(Vs, Vd, Vg, float(frequency))
        except Exception as exc:
            raise ModelEvaluationError(
                name, "terminal-noise evaluation", exc) from exc
        total[fi] = noise.spectral_density
        for component_name in parts:
            matrix = noise.components.get(component_name)
            if matrix is None:
                continue
            if parts[component_name] is None:
                parts[component_name] = np.zeros_like(total)
            parts[component_name][fi] = matrix
    return total, {k: v for k, v in parts.items() if v is not None}


def _noise_context(sizes, bias, freqs, *, corner, x0_guess, topo, nf, ac_result,
                   model_types, device_kwargs, binding):
    topo, nf, corner, model_types, device_kwargs, x0_guess = resolve_binding(
        binding, topo=topo, nf=nf, corner=corner, model_types=model_types,
        device_kwargs=device_kwargs, x0_guess=x0_guess)
    device_kwargs, corner = apply_silicon_corner(
        model_types, device_kwargs, corner)
    if topo is None:
        topo = AFE_TOPO
    # ── 1. DC + small-signal params + gain (reuse the validated AC solver) ──
    ac = ac_result
    if ac is None:
        ac = ac_solve(
            sizes, bias, freqs, corner=corner, x0_guess=x0_guess, topo=topo, nf=nf,
            model_types=model_types, device_kwargs=device_kwargs)
    if ac is None:
        return None
    dc = ac["dc_op"]
    plan = CompiledTopology(topo, bias)
    # per-device bias (Vs,Vd,Vg) + AC terminals — DERIVED from the topology.
    # Noise: inputs carry no signal -> M7/M8 gates are AC ground (drive={}),
    # so the Y matrix equals the AC Y. Only the RHS (injected noise) differs.
    node_vals = {nm: dc[nm] for nm in plan.solved}
    bpts = plan.bias_points(node_vals)
    devs = plan.ac_devices(drive={})
    dev_inst = getattr(ac, "_devices", None)
    if dev_inst is None:
        dev_inst = build_devices(
            sizes, nf=nf, corner=corner, topo=topo,
            model_types=model_types, device_kwargs=device_kwargs,
        )
    return {"ac": ac, "dc": dc, "plan": plan, "bpts": bpts, "devs": devs,
            "dev_inst": dev_inst, "topo": topo, "nf": nf, "corner": corner,
            "model_types": model_types, "device_kwargs": device_kwargs}


def _collect_sources(ctx, sizes, freqs):
    """Every device-channel, terminal-noise and resistor source at the DC op."""
    plan, bpts, devs, dev_inst = ctx["plan"], ctx["bpts"], ctx["devs"], ctx["dev_inst"]
    corner, nf = ctx["corner"], ctx["nf"]
    model_types, device_kwargs = ctx["model_types"], ctx["device_kwargs"]
    terms = {name: (d, g, s) for name, d, g, s in devs}
    native = _native_terminal_noise(dev_inst, bpts, freqs)
    engine_noise = getattr(ctx["ac"], "_device_noise", None) or {}
    sources = []
    for device_index, name in enumerate(bpts):
        dev = dev_inst[name]
        d, g, s = terms[name]
        if getattr(dev, "HAS_TERMINAL_NOISE", False):
            if native is not None:
                total = native[0][device_index]
                flicker = native[1][device_index]
                components = {"white": total - flicker, "flicker": flicker}
            else:
                total, components = _scalar_terminal_noise(
                    name, dev, bpts[name], freqs)
            # Terminal order is (d, g, s, b). A fixed terminal (rail, AC ground,
            # the bulk) cannot move, so its row/column contributes nothing.
            keep = [k for k, term in enumerate((d, g, s)) if term[0] == "n"]
            ports = tuple((None, _node_name(plan, (d, g, s)[k])) for k in keep)
            sel = np.ix_(range(len(freqs)), keep, keep)
            sources.append(NoiseSource(
                name, "terminal", ports, np.asarray(total)[sel],
                {key: np.asarray(m)[sel] for key, m in components.items()}))
            continue
        if name in engine_noise:
            # The device's own noise statements at the engine's operating
            # point (internal nodes included).
            S_th, S_fl1 = engine_noise[name]
            S = S_th + S_fl1 / freqs
        else:
            W, L = sizes[name]
            Vs, Vd, Vg = bpts[name]
            S, S_th, S_fl1 = device_psd(
                W, L, Vs, Vd, Vg, freqs, corner=dev_corner(corner, name),
                nf=dev_nf(nf, name), model_type=(model_types or {}).get(name),
                device_kwargs=(device_kwargs or {}).get(name), dev_inst=dev)
        sources.append(NoiseSource(
            name, "channel", ((_node_name(plan, d), _node_name(plan, s)),),
            np.asarray(S, dtype=complex).reshape(-1, 1, 1),
            split=(S_th, S_fl1)))
    temperature = _resistor_noise_temperature(dev_inst)
    for rname, a, b, R, _ in plan.ac_resistors():   # resistors: 4kT/R
        S_th = 4.0 * _KB * temperature / R
        sources.append(NoiseSource(
            rname, "resistor", ((_node_name(plan, a), _node_name(plan, b)),),
            np.full((len(freqs), 1, 1), S_th, dtype=complex)))
    return sources


def noise_sources(sizes: Mapping[str, tuple[float, float]],
                  bias: Mapping[str, float], freqs: np.ndarray,
                  corner: str | Mapping[str, Any] | None = None,
                  x0_guess: Any = None, topo: Any = None,
                  nf: int | Mapping[str, int] | None = None,
                  ac_result: dict | None = None,
                  model_types: Mapping[str, str] | None = None,
                  device_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
                  *, binding: CircuitBinding | None = None) -> dict | None:
    """The circuit's noise sources at its DC operating point.

    Returns ``{"sources": [NoiseSource, ...], "dc": dc_op, "freqs": freqs}``
    (``None`` if the DC solve fails). These are exactly the sources
    :func:`noise_analysis` propagates; :mod:`circuitopt.analysis.transient_noise`
    synthesizes time-domain currents from them.
    """
    freqs = np.asarray(freqs, dtype=float)
    ctx = _noise_context(
        sizes, bias, freqs, corner=corner, x0_guess=x0_guess, topo=topo, nf=nf,
        ac_result=ac_result, model_types=model_types,
        device_kwargs=device_kwargs, binding=binding)
    if ctx is None:
        return None
    return {"sources": _collect_sources(ctx, sizes, freqs), "dc": ctx["dc"],
            "freqs": freqs, "topo": ctx["topo"]}


def noise_analysis(sizes: Mapping[str, tuple[float, float]],
                   bias: Mapping[str, float], freqs: np.ndarray,
                   corner: str | Mapping[str, Any] | None = None,
                   x0_guess: Any = None, topo: Any = None,
                   nf: int | Mapping[str, int] | None = None,
                   ac_result: dict | None = None,
                   model_types: Mapping[str, str] | None = None,
                   device_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
                   *, binding: CircuitBinding | None = None) -> dict | None:
    """binding: optional :class:`CircuitBinding` supplying defaults for
    topo/nf/corner/model_types/device_kwargs/x0_guess; explicit non-None kwargs
    override it (binding=None reproduces the legacy path exactly)."""
    ctx = _noise_context(
        sizes, bias, freqs, corner=corner, x0_guess=x0_guess, topo=topo, nf=nf,
        ac_result=ac_result, model_types=model_types,
        device_kwargs=device_kwargs, binding=binding)
    if ctx is None:
        return None
    ac, dc, plan = ctx["ac"], ctx["dc"], ctx["plan"]
    Hmag = ac["gains"]                      # |vop-von|/vin_diff at each freq
    sources = _collect_sources(ctx, sizes, freqs)

    # ── 2/3. transimpedance from every node to the output, then z S z^H ──
    from ._rust_lti import build_lti_problem, complex_array

    engine = getattr(ac, "_engine_small_signal", None)
    lti_problem = build_lti_problem(
        plan, ctx["devs"], ctx["dev_inst"], ctx["bpts"], ac["ss"],
        plan.ac_capacitors(), plan.ac_resistors(), plan.ac_vccs(),
        engine=engine)
    sense = np.asarray(plan.output_sense(dtype=float), dtype=float)
    if engine is not None and engine.internal:
        # Device internal unknowns follow the circuit's; none is an output.
        sense = np.concatenate(
            [sense, np.zeros(engine.internal * len(engine.index))])
    tvec = complex_array(lti_problem.solve_transpose(
        np.ascontiguousarray(freqs, dtype=float), np.ascontiguousarray(sense)))

    def port_gain(ports):
        z = np.zeros((len(freqs), len(ports)), dtype=complex)
        for k, (p, q) in enumerate(ports):
            if q is not None:
                z[:, k] += tvec[:, plan.idx[q]]
            if p is not None:
                z[:, k] -= tvec[:, plan.idx[p]]
        return z

    def contribution(z, matrix):
        return np.maximum(
            np.real(np.einsum("fi,fij,fj->f", z, matrix, z.conj())), 0.0)

    out_psd = np.zeros(len(freqs))                       # total output V^2/Hz
    dev_psd = {}                                         # per-source output V^2/Hz
    psd_split = {}
    for src in sources:
        z = port_gain(src.ports)
        contrib = contribution(z, src.psd)
        dev_psd[src.name] = contrib
        out_psd += contrib
        if src.kind == "channel":
            psd_split[src.name] = src.split
        elif src.kind == "terminal":
            psd_split[src.name] = {
                f"{key}_out_psd": (contribution(z, src.components[key])
                                   if key in (src.components or {})
                                   else np.zeros(len(freqs)))
                for key in ("white", "flicker")
            }

    # ── 4/5. integrate + input-refer ──
    result = {
        "freqs": freqs,
        "out_psd": out_psd,          # differential output noise PSD V^2/Hz
        "dev_psd": dev_psd,          # per-device output PSD
        "Hmag": Hmag,                # |amplifier gain|
        "response": ac.get("response"),
        # Floor |H|^2 so a zero-gain frequency (e.g. an AC-coupled response at
        # f->0) yields a large-but-finite input-referred PSD instead of a
        # divide-by-zero inf/nan. Matches pnoise_solver/chopper's convention.
        "irn_psd": out_psd / np.maximum(Hmag ** 2, 1e-300),
        "psd_split": psd_split,
        "dc": dc,
        "rust_lti_solver": True,
    }
    ensure_analysis_valid("noise", result)
    return result


def bpts_order(sizes):
    afe_order = ["M6","M7","M8","M9","M10","M11","M12","M13","M14","M15"]
    ordered = [m for m in afe_order if m in sizes]
    return ordered + [m for m in sizes if m not in ordered]


def band_rms(freqs, psd, f_lo, f_hi):
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.sqrt(np.trapezoid(psd[mask], freqs[mask])))


# ── run + compare to Cadence ground truth ────────────────────────────
if __name__ == "__main__":
    sizes = {
        "M6": (3000, 150), "M7": (25000, 150), "M8": (25000, 150),
        "M9": (12000, 500), "M10": (12000, 500),
        "M11": (300, 100), "M12": (500, 80), "M13": (500, 80),
        "M14": (2000, 500), "M15": (2000, 500),
    }
    bias = {"VDD": 40.0, "VCM": 32.0, "VB": 20.0, "VC": 26.0}
    freqs = np.logspace(-2, 4, 121)   # match Cadence grid (0.01..10k, dec=20)

    r = noise_analysis(sizes, bias, freqs)
    F_LO, F_HI = 0.05, 100.0

    Vout = band_rms(freqs, r["out_psd"], F_LO, F_HI)
    IRN = band_rms(freqs, r["irn_psd"], F_LO, F_HI)
    print(f"Python total OUTPUT noise {F_LO}-{F_HI} Hz = {Vout*1e6:.1f} uVrms  (Cadence 2010)")
    print(f"Python IRN               {F_LO}-{F_HI} Hz = {IRN*1e6:.1f} uVrms  (Cadence 209.6, spec<=44.5)")
    print(f"midband gain |H| = {r['Hmag'].max():.3f}")

    print("\nPer-device contribution (0.05-100 Hz):")
    var = {nm: band_rms(freqs, p, F_LO, F_HI)**2 for nm, p in r["dev_psd"].items()}
    tot = sum(var.values())
    cad = {"M12":47.0,"M13":47.0,"M14":1.7,"M15":1.7,"M7":1.1,"M8":1.1,"M9":0.3,"M10":0.3,"M6":0,"M11":0}
    for nm in sorted(var, key=lambda k:-var[k]):
        print(f"  {nm:<4} {np.sqrt(var[nm])*1e6:8.1f} uVrms  {var[nm]/tot*100:5.1f}%   (Cadence {cad.get(nm,0):.1f}%)")
