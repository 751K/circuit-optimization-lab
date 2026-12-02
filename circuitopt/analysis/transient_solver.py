"""
Public transient entry point.

Every transistor family runs on the one compiled engine
(``circuitopt_core.DeviceTransientProblem``, driven by
:func:`circuitopt.compact_models.bsim4.transient.transient_native`):

- native BSIM4 devices (FreePDK45, SKY130, TSMC28/65, GPDK045) evaluate the
  compiled compact model at their four terminals;
- the AT4000TG OTFT is the Verilog-A model as written (``PDK/veriloga.va``):
  its internal ``d1 s1 gate1`` nodes and the ``ddt(V)`` unknowns of its
  ``C(V) ddt(V)`` parasitic caps are unknowns of the circuit Newton, as in
  Spectre, so nothing is solved inside the device;
- a circuit without transistors uses the same engine with no devices.

The start point is the DC solution at every source's ``t0`` value (unless
``V0`` is given). Fixed grids are refined to ``max_step``; ``adaptive=True``
uses the Gear2 LTE controller. ``ngspice``-bound models keep their external
oracle path.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from ..circuit.topology import AFE_TOPO
from .ac_solver import ac_solve
from ..circuit.device_factory import resolve_binding

if TYPE_CHECKING:
    from ..circuit.device_factory import CircuitBinding


def ngspice_model_names(model_types):
    """Names bound to a direct-ngspice full-charge transient backend."""
    if not model_types:
        return ()
    from ..circuit.device_model import get_model_class
    names = []
    for name, mt in model_types.items():
        cls = get_model_class(mt)
        if cls is not None and getattr(cls, "TRANSIENT_BACKEND", None) == "ngspice":
            names.append(name)
    return tuple(names)


def native_bsim4_model_names(model_types):
    """Names bound to the in-process native BSIM4 charge transient."""
    if not model_types:
        return ()
    from ..circuit.device_model import get_model_class
    return tuple(
        name
        for name, model_type in model_types.items()
        if (
            (model_class := get_model_class(model_type)) is not None
            and getattr(model_class, "TRANSIENT_BACKEND", None) == "bsim4_native"
        )
    )


def freepdk45_model_names(model_types):
    """Compatibility alias for callers that previously queried ngspice routing."""
    return tuple(name for name in ngspice_model_names(model_types)
                 if str(model_types[name]).startswith(
                     ("freepdk45.", "freepdk45_ngspice.")))


def transient(sizes: Mapping[str, tuple[float, float]], bias: Mapping[str, float],
              tgrid: np.ndarray, vip: Any = None, vin: Any = None,
              nf: int | Mapping[str, int] | None = None, V0: Any = None,
              topo: Any = None, inputs: Mapping[str, Any] | None = None,
              node_inputs: Mapping[str, str] | None = None,
              current_inputs: Sequence[Any] | None = None,
              corner: str | Mapping[str, Any] | None = None,
              model_types: Mapping[str, str] | None = None,
              device_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
              max_step: float | None = None, newton_maxit: int = 30,
              newton_step_limit: float = 5.0, newton_vtol: float = 1e-8,
              profile: bool = False, integration_method: str = "be",
              adaptive: bool = False, adaptive_reltol: float = 1e-4,
              adaptive_vabstol: float = 1e-6,
              adaptive_iabstol: float = 1e-12, adaptive_max_steps: int = 200000,
              adaptive_h0: float | None = None, adaptive_config: Any = None,
              bsim_final_load_tolerance: float = 0.0,
              bsim_model_bypass_tolerance: float = 0.0,
              newton_error_fraction: float = 0.0, *,
              binding: CircuitBinding | None = None,
              mismatch: Mapping[str, float] | None = None,
              noise: Any = None,
              linearize: Any = None) -> dict:
    """Backward-Euler (default) or gear2/BDF2 transient.

      integration_method : "be" (backward Euler, the default) or "gear2"
               (variable-step BDF2; a sample whose step more than doubles its
               predecessor drops to backward Euler for that sample).
      tgrid : (N,) time points [s]
      vip,vin : legacy AFE M7/M8 gate waveforms [V]
      inputs : generic mapping {input_key: waveform}; device gates are mapped by
               topo.transient_inputs, e.g. {"M1": "in"}.
      node_inputs : mapping {node_name: input_key} to drive a (rail) NODE with a
               waveform — used for a testbench where the stimulus enters at source
               nodes and propagates through a front-end network, e.g.
               {"VINP": "vip", "VINN": "vin"}.
      current_inputs : time-varying ideal current sources. Each entry can be
               {"p": nplus, "q": nminus, "input": key} or (p, q, key).
               The waveform current flows p -> q, matching topology.isources.
      max_step : optional maximum internal step. Intervals larger than this are
               split linearly between adjacent input samples.
      profile : if true, include transient_profile counters in the result.
      bsim_final_load_tolerance : maximum converged BSIM private-node correction
               [V] whose final model reload may be omitted. The exact default is
               0. Use only for continuous analog settling workloads; regenerative
               comparators and SAR decisions should retain 0.
      bsim_model_bypass_tolerance : absolute BSIM terminal-voltage threshold [V]
               for standard compact-model bypass during Newton. Must not exceed
               newton_vtol. The exact default is 0; enable only after circuit-level
               trajectory and signoff comparison.
      newton_error_fraction : adaptive only. When positive, each node's Newton
               update must fall below this fraction of its own step-error budget
               ``adaptive_reltol*|V| + adaptive_vabstol`` instead of the single
               absolute ``newton_vtol``. Newton then stops once its remaining
               error is negligible against the error the integrator already
               accepts, rather than converging orders of magnitude past it. The
               exact default is 0, which keeps the absolute criterion.
      V0    : optional initial solved-node vector.
      model_types / device_kwargs : optional per-device model binding (silicon).
    Returns dict: t, output, vout, nfail, and per-node arrays. AFE legacy vop/von
    fields are included when those nodes exist.

    binding : optional :class:`CircuitBinding` supplying defaults for
        topo/nf/corner/model_types/device_kwargs; explicit non-None kwargs override
        it. ``dc_seed`` is not consumed here (transient seeds from ``V0``, a
        solved-node vector, not the DC-op dict). binding=None reproduces the legacy
        path exactly.

    mismatch : optional ``{device: delta_vth[V]}`` per-instance threshold-voltage
        offset map. Native BSIM4 devices receive the instance offset in-process;
        model-card ngspice paths render the process-specific parameter
        (``delvto`` for FreePDK45, ``_delvto`` for TSMC28HPC+).
        ``None`` leaves every instance nominal.

    noise : optional transient noise (see :mod:`circuitopt.analysis.transient_noise`),
        a :class:`~circuitopt.analysis.transient_noise.TransientNoise` or a mapping such
        as ``{"fmax": 1e9, "seed": 1}``. Every device and resistor noise source
        of the small-signal ``noise`` analysis is drawn as a random current
        (PSDs frozen at the DC operating point) and injected; the time grid is
        refined to the noise sample step ``1/(2*fmax)``. The result gains a
        ``noise`` entry with the seed, grid and sources used.

    linearize : ``True`` or ``{"noise_frequency": f}`` (native BSIM4, fixed
        grid or adaptive). The result gains ``linearization``: the small-signal
        ``G``/``C`` (``(samples, size, size)``, as
        :class:`~circuitopt.analysis.ltv_noise.PackedMatrices`) the integrator converged
        on at every accepted sample ``t`` (which includes ``max_step`` refinement),
        their row ``labels`` (solved nodes, then ``I(source)`` branch rows), the
        ``devices`` order and, with a frequency, each device's drain-source
        ``noise`` ``white``/``flicker`` PSD (``(samples, devices)``). With
        ``"inputs": [waveform key, ...]`` it also holds ``inputs``: ``G``/``C``
        ``(samples, size, len(inputs))`` = d(KCL residual)/d(input) and
        d(charge)/d(input), so a small input change obeys
        ``(G + sC) dx = -(Gin + s Cin) du``. Feed it to
        :func:`circuitopt.analysis.ltv_noise.LtvNoise.from_transient`; no device is
        re-evaluated.
    """
    if linearize is not None and linearize is not False:
        if linearize is True:
            linearize = {"noise_frequency": None}
        elif not isinstance(linearize, Mapping) or set(linearize) - {"noise_frequency", "inputs"}:
            raise ValueError(
                'linearize must be True or a mapping with "noise_frequency" / "inputs"')
        if noise is not None:
            raise ValueError("linearize and noise cannot be combined")
    else:
        linearize = None
    if noise is not None:
        call = dict(locals())
        from .transient_noise import run_transient_noise

        return run_transient_noise(call, transient)
    topo, nf, corner, model_types, device_kwargs, _ = resolve_binding(
        binding, topo=topo, nf=nf, corner=corner, model_types=model_types,
        device_kwargs=device_kwargs)
    if topo is None:
        topo = AFE_TOPO
    if mismatch:
        mismatch = {str(name): float(offset)
                    for name, offset in mismatch.items()}
        device_names = {item[0] for item in topo.devices}
        unknown_mismatch = sorted(set(mismatch) - device_names)
        if unknown_mismatch:
            raise ValueError(
                "mismatch references unknown devices: "
                + ", ".join(unknown_mismatch))
    if linearize is not None and ngspice_model_names(model_types):
        raise ValueError(
            "linearize needs the native transient engine; the ngspice path has "
            "no per-sample linearization")
    if native_bsim4_model_names(model_types):
        from ..compact_models.bsim4.transient import transient_native
        from ..circuit.device_factory import apply_silicon_corner

        native_kwargs = {
            name: dict(values)
            for name, values in (device_kwargs or {}).items()
        }
        native_kwargs, native_corner = apply_silicon_corner(
            model_types, native_kwargs, corner)
        for name, offset in (mismatch or {}).items():
            native_kwargs.setdefault(name, {})["_delvto"] = float(offset)
        _inputs = inputs
        if _inputs is None:
            _inputs = {}
            if vip is not None:
                _inputs["vip"] = vip
            if vin is not None:
                _inputs["vin"] = vin
        return transient_native(
            sizes,
            bias,
            tgrid,
            topo=topo,
            nf=nf,
            V0=V0,
            inputs=_inputs,
            node_inputs=node_inputs,
            current_inputs=current_inputs,
            corner=native_corner,
            model_types=model_types,
            device_kwargs=native_kwargs,
            integration_method=integration_method,
            newton_maxit=max(int(newton_maxit), 40),
            newton_vtol=newton_vtol,
            newton_step_limit=min(float(newton_step_limit), 0.25),
            max_step=max_step,
            adaptive=adaptive,
            adaptive_reltol=adaptive_reltol,
            adaptive_vabstol=adaptive_vabstol,
            adaptive_iabstol=adaptive_iabstol,
            adaptive_max_steps=adaptive_max_steps,
            adaptive_h0=adaptive_h0,
            adaptive_config=adaptive_config,
            bsim_final_load_tolerance=bsim_final_load_tolerance,
            bsim_model_bypass_tolerance=bsim_model_bypass_tolerance,
            newton_error_fraction=newton_error_fraction,
            profile=profile,
            linearize=linearize,
        )
    if ngspice_model_names(model_types):
        from ..oracle.ngspice_transient import transient_ngspice
        _inputs = inputs
        if _inputs is None:
            _inputs = {}
            if vip is not None:
                _inputs["vip"] = vip
            if vin is not None:
                _inputs["vin"] = vin
        return transient_ngspice(
            sizes, bias, tgrid, topo=topo, nf=nf, V0=V0, inputs=_inputs,
            node_inputs=node_inputs, current_inputs=current_inputs,
            corner=corner, model_types=model_types, device_kwargs=device_kwargs,
            integration_method=integration_method, max_step=max_step,
            mismatch=mismatch,
        )
    if mismatch:
        raise NotImplementedError(
            "per-instance threshold mismatch is only supported on the model-card "
            "ngspice transient path")
    # Verilog-A OTFT: the same native engine as BSIM4, with the device's
    # internal nodes and ddt unknowns solved by the circuit Newton.
    from ..compact_models.bsim4.transient import transient_native

    _inputs = inputs
    if _inputs is None:
        _inputs = {}
        if vip is not None:
            _inputs["vip"] = vip
        if vin is not None:
            _inputs["vin"] = vin
    result = transient_native(
        sizes,
        bias,
        tgrid,
        topo=topo,
        nf=nf,
        V0=V0,
        inputs=_inputs,
        node_inputs=node_inputs,
        current_inputs=current_inputs,
        corner=corner,
        model_types=model_types,
        device_kwargs=device_kwargs,
        integration_method=integration_method,
        newton_maxit=max(int(newton_maxit), 40),
        newton_vtol=newton_vtol,
        newton_step_limit=float(newton_step_limit),
        max_step=max_step,
        adaptive=adaptive,
        adaptive_reltol=adaptive_reltol,
        adaptive_vabstol=adaptive_vabstol,
        adaptive_iabstol=adaptive_iabstol,
        adaptive_max_steps=adaptive_max_steps,
        adaptive_h0=adaptive_h0,
        adaptive_config=adaptive_config,
        newton_error_fraction=newton_error_fraction,
        profile=profile,
        linearize=linearize,
    )
    for name in ("VOP", "VON"):
        if name in result["nodes"]:
            result[name.lower()] = result["nodes"][name]
    result["rust_grid_solver"] = not adaptive
    result["rust_adaptive_solver"] = bool(adaptive)
    return result


# ── self-consistency check vs the validated DC / AC solvers ──
if __name__ == "__main__":
    sizes = {"M6": (2264, 78), "M7": (61365, 61), "M8": (61365, 61),
             "M9": (3175, 468), "M10": (3175, 468), "M11": (465, 66),
             "M12": (894, 85), "M13": (894, 85), "M14": (5224, 46), "M15": (5224, 46)}
    bias = {"VDD": 40.0, "VCM": 30.65, "VB": 9.84, "VC": 16.0}

    # AC reference gain/BW (the transient must reproduce both)
    ac = ac_solve(sizes, bias, np.logspace(0, 4, 80))
    gain = ac["gains"].max(); bw = ac["bw_Hz"]; tau = 1 / (2 * np.pi * bw)
    print(f"AC ref: gain={gain:.4f} ({20*np.log10(gain):.2f} dB), BW={bw:.0f} Hz, tau={tau*1e3:.3f} ms")

    T = 0.004; N = 200; t = np.linspace(0, T, N)        # h≈20 µs (physically fine)
    vcm = np.full(N, bias["VCM"])

    # (1) steady state: hold vip=vin=VCM -> must sit at the DC op (no CM run-away)
    r0 = transient(sizes, bias, t, vcm, vcm)
    print(f"(1) quiescent drift = {r0['vout'][-1]*1e6:+.4f} µV  nfail={r0['nfail']}/{N-1}  (期望 0)")

    # (2) differential step vip-vin=1 mV at 0.5 ms -> settles to the small-signal gain
    dstep = 0.5e-3; ts = 0.5e-3
    vp = vcm + np.where(t >= ts, +dstep, 0.0)
    vn = vcm - np.where(t >= ts, +dstep, 0.0)
    r = transient(sizes, bias, t, vp, vn); vo = r["vout"]; settled = vo[-1]
    post = np.where(t >= ts)[0]; hit = post[np.abs(vo[post]) >= abs(settled) * (1 - np.exp(-1))]
    tau_tr = (t[hit[0]] - ts) if len(hit) else float("nan")
    print(f"(2) step 1mV: settled={settled*1e3:.4f} mV  gain={settled/(2*dstep):+.4f} (AC {gain:.4f})  "
          f"nfail={r['nfail']}/{N-1}")
    print(f"    tau(63%)={tau_tr*1e3:.3f} ms vs AC tau={tau*1e3:.3f} ms (multi-pole, ~order match)")
