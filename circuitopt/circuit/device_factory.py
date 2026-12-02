"""Per-device build/resolve layer: model_types / NF / corner / device_kwargs ->
:class:`TransistorModel` instances.

Turns the per-device inputs each solver already carries (sizes, NF, corner,
model_types, device_kwargs) into concrete device instances, and owns the two
corner mechanisms this project supports: the OTFT continuous-PVT shift data
(:data:`CORNERS`) applied by the solvers, and the silicon discrete-corner
routing (:func:`apply_silicon_corner`) that stamps a corner name onto extracted
silicon device cards. This is a leaf device layer — it depends only on
:mod:`.device_model`, never on any solver or workflow module.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

from .device_model import create_device, get_default_model_type, get_model_class
from ..run_contract import NUMERICAL_FAILURES, ModelBindingError

if TYPE_CHECKING:
    from .device_model import TransistorModel

# Global process corners (pvt0 = -3·0.0753, pbeta0 = -15·0.036 for slow).
# Numbers come from the AT4000TG PDK monte.scs sections.
CORNERS = {
    "typical": {"pvt0": 0.0, "pbeta0": 0.0},
    "slow": {"pvt0": -0.2259, "pbeta0": -0.54},
    "fast": {"pvt0": +0.2259, "pbeta0": +0.54},
}


def dev_corner(corner: str | Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    """Resolve the model-shift dict for one device.

    corner may be:
      - None / {}                              -> nominal (no shift)
      - 'typical' / 'slow' / 'fast'            -> named process corner
      - flat dict {'pvt0':.., 'pbeta0':..}     -> GLOBAL shift, same for all devices
                                                  (process corner)
      - per-device map {'M7':{...}, 'M8':{...}}-> PER-DEVICE shift (mismatch:
                                                  each device its own mvt0/mbeta0)
    """
    if not corner:
        return {}
    if isinstance(corner, str):
        if corner not in CORNERS:
            raise ValueError(f"Unknown process corner {corner!r}; expected one of {sorted(CORNERS)}")
        return CORNERS[corner]
    if any(isinstance(v, dict) for v in corner.values()):     # per-device map
        return corner.get(name, {})
    return corner                                             # global shift


def is_per_device_corner(corner: str | Mapping[str, Any] | None) -> bool:
    if not corner or isinstance(corner, str):
        return False
    return any(isinstance(v, dict) for v in corner.values())


def dev_nf(nf: int | Mapping[str, int] | None, name: str) -> int:
    """Resolve NF (number of fingers) for one device. nf may be None (->1),
    an int (global), or a per-device map {'M7':120,...} (missing -> 1).
    NF doesn't change Idc/gm (current ∝ total W/L) but DOES change the gate
    capacitances (Cgs/Cgd via finger geometry), hence BW and the cap part of noise."""
    if not nf:
        return 1
    if isinstance(nf, dict):
        return int(nf.get(name, 1))
    return int(nf)


def dev_mult(mult: int | Mapping[str, int] | None, name: str) -> int:
    """Resolve device multiplicity M (parallel-instance count) for one device.
    mult may be None (->1), an int (global), or a per-device map {'M0':3,...}
    (missing -> 1).  ngspice's ``m=`` multiplier scales every per-instance
    quantity — Idc/gm, gate and junction caps, noise power — by M, so N identical
    parallel instances render as ONE instance with ``m=N`` at the same operating
    point (verified: i(vd) identical to N discrete clones).  Distinct from
    :func:`dev_nf`, which splits ONE device's width into fingers without changing
    total current."""
    if not mult:
        return 1
    if isinstance(mult, dict):
        return int(mult.get(name, 1))
    return int(mult)


def build_devices(sizes: Mapping[str, tuple[float, float]], *,
                  nf: int | Mapping[str, int] | None = None,
                  corner: str | Mapping[str, Any] | None = None, topo: Any,
                  model_types: Mapping[str, str] | None = None,
                  device_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
                  ) -> dict[str, TransistorModel]:
    """Create ``{name: TransistorModel}`` for every transistor in *topo*.

    Shared factory used by all solvers instead of repeating the same
    device-creation dict comprehension in each file.  Resolves NF per-device
    via :func:`dev_nf` and applies corner shifts via :func:`dev_corner`.

    ``model_types`` maps every device name to a model-registry key (e.g.
    ``"sky130.nmos"``). ``device_kwargs`` must explicitly carry ``section`` and
    ``bin`` for every MOS in addition to constructor kwargs such as ``vb``.
    """
    model_types = model_types if model_types is not None else getattr(
        topo, "model_types", None)
    device_kwargs = device_kwargs if device_kwargs is not None else getattr(
        topo, "device_kwargs", None)
    model_types = model_types or {}
    device_kwargs = device_kwargs or {}
    missing = [name for name, *_ in topo.devices if name not in model_types]
    if missing:
        raise ModelBindingError(
            "Every MOS must have an explicit PDK/model binding; missing: "
            + ", ".join(missing))
    devices = {}
    multiplicity = getattr(topo, "device_mult", {})
    for name, *_ in topo.devices:
        model_type = model_types[name]
        kwargs = {
            **dev_corner(corner, name),
            **device_kwargs.get(name, {}),
        }
        binding_section = str(
            kwargs.pop("section", kwargs.pop("_binding_section", ""))).strip()
        binding_bin = str(
            kwargs.pop("bin", kwargs.pop("_binding_bin", ""))).strip()
        binding_bulk_rail = kwargs.pop("bulk_rail", None)
        if not binding_section or not binding_bin:
            raise ModelBindingError(
                "explicit section/bin binding metadata is missing", device=name)
        try:
            model_class = get_model_class(model_type)
            if (
                model_class is not None
                and getattr(model_class, "CONSUMES_BINDING_METADATA", False)
            ):
                binding_pdk, binding_model = model_type.rsplit(".", 1)
                kwargs.update({
                    "_binding_pdk": binding_pdk,
                    "_binding_model": binding_model,
                    "_binding_section": binding_section,
                    "_binding_bin": binding_bin,
                })
            if (
                model_class is not None
                and getattr(model_class, "SUPPORTS_MULTIPLICITY", False)
            ):
                kwargs.setdefault("mult", int(multiplicity.get(name, 1)))
            device = create_device(
                model_type,
                W=sizes[name][0],
                L=sizes[name][1],
                NF=dev_nf(nf, name),
                **kwargs,
            )
            resolved_bin = getattr(device, "bin_name", None)
            if resolved_bin is None:
                resolved_bin = getattr(device, "model_name", None)
            if binding_bin.lower() != "auto":
                if not resolved_bin:
                    raise ValueError(
                        f"model backend cannot verify explicit bin {binding_bin!r}")
                if str(resolved_bin) != binding_bin:
                    raise ValueError(
                        f"requested bin {binding_bin!r}, resolved {resolved_bin!r}")
            elif hasattr(device, "bin_name") and not resolved_bin:
                raise ValueError("automatic geometry bin selection returned no bin")
            resolved_section = str(getattr(
                device, "corner", binding_section)).strip()
            if (
                binding_section.lower() != "inherit"
                and resolved_section.lower() != binding_section.lower()
            ):
                raise ValueError(
                    f"requested section {binding_section!r}, resolved "
                    f"{resolved_section!r}")
        except ModelBindingError:
            raise
        # TypeError included: an unsupported instance parameter in the circuit's
        # binding reaches the constructor as an unexpected keyword argument.
        except (*NUMERICAL_FAILURES, TypeError) as exc:
            raise ModelBindingError(
                f"explicit model/bin construction failed: "
                f"{type(exc).__name__}: {exc}",
                device=name,
            ) from exc
        device.binding = {
            "pdk": model_type.rsplit(".", 1)[0],
            "model": model_type.rsplit(".", 1)[-1],
            "section": resolved_section,
            "section_selector": binding_section,
            "bin": str(resolved_bin or binding_bin),
            "bin_selector": binding_bin,
            **(
                {"bulk_rail": str(binding_bulk_rail)}
                if binding_bulk_rail is not None else {}
            ),
        }
        devices[name] = device
    return devices


def get_ss_params(W: float, L: float, Vs: float, Vd: float, Vg: float,
                  corner: Mapping[str, Any] | None = None, nf: int = 1,
                  dev_inst: TransistorModel | None = None) -> dict[str, float]:
    """Small-signal parameters at a DC operating point.

    gm/gds are the *terminal* values, extracted by finite-differencing the full
    terminal current get_Idc (which solves the OTFT internal contact nodes).
    The channel gm from _eval_channel is degenerated by the contact resistance;
    Spectre's AC sees the terminal value. Using terminal gm matches Cadence to
    <0.05 dB / <0.1 Hz across the band; channel gm was 0.8 dB / 18 Hz off.

    corner: optional dict of model process shifts, e.g. {'pvt0':.., 'pbeta0':..}.
    dev_inst: optional pre-built :class:`TransistorModel` instance to reuse
        (warm-start cache).

    Thin adapter — delegates to :meth:`TransistorModel.get_ss_params`.
    """
    t = dev_inst if dev_inst is not None else create_device(
        get_default_model_type(), W=W, L=L, NF=nf, **(corner or {}))
    return t.get_ss_params(Vs, Vd, Vg)


# Silicon discrete process corners are baked into the extracted device card (a
# per-device constructor kwarg), a different mechanism from the OTFT continuous PVT
# shift the solvers apply via ``corner=``. :func:`apply_silicon_corner` keeps the two
# separate: a silicon corner name is routed onto silicon devices, an OTFT corner is
# left for the solver shift path. SKY130 and TSMC28HPC+ use tt/ss/ff/sf/fs;
# FreePDK45 also accepts nom (tt == nom; sf/fs mix per-polarity card directories).
SKY130_CORNERS = frozenset({"tt", "ss", "ff", "sf", "fs"})
SILICON_CORNERS = SKY130_CORNERS | {"nom"}
_SILICON_PREFIXES = ("sky130", "freepdk45", "tsmc28hpcp", "tsmc65n", "gpdk045")


def is_silicon_model_types(model_types: Mapping[str, str] | None) -> bool:
    """Whether a complete model map uses one supported native silicon PDK."""
    values = tuple(str(model) for model in (model_types or {}).values())
    if not values:
        return False
    families = {model.split(".", 1)[0] for model in values}
    return len(families) == 1 and families.pop() in _SILICON_PREFIXES


def apply_silicon_corner(
    model_types: Mapping[str, str] | None,
    device_kwargs: Mapping[str, Mapping[str, Any]] | None,
    corner: str | Mapping[str, Any] | None,
) -> tuple[Mapping[str, Mapping[str, Any]] | None, str | Mapping[str, Any] | None]:
    """Route a silicon corner onto silicon devices; leave OTFT corners for the solver.

    Returns ``(device_kwargs, solver_corner)``. When ``corner`` names a silicon corner
    (SKY130/TSMC ``tt/ss/ff/sf/fs`` or FreePDK45 including ``nom``), it is stamped as
    ``corner=<name>`` on every supported silicon device's kwargs and the
    solver corner is cleared (``None``) — silicon ignores the OTFT PVT shift. Otherwise
    (an OTFT corner name / shift-map / ``None``) the device kwargs pass through unchanged
    and ``corner`` is returned for the solver path. A circuit is single-process, so the
    shared ``ss``/``ff`` names route onto whichever silicon family the devices declare.
    Silicon corner names are matched case-insensitively and stamped in canonical
    lowercase (``"SF"`` routes as ``"sf"``), so both silicon device paths see one
    spelling; non-silicon strings pass through unchanged for the OTFT path."""
    key = corner.lower() if isinstance(corner, str) else corner
    if not isinstance(key, str) or key not in SILICON_CORNERS:
        return device_kwargs, corner
    mt = model_types or {}
    dk = {name: dict(kw) for name, kw in (device_kwargs or {}).items()}
    for name, model in mt.items():
        if str(model).startswith(_SILICON_PREFIXES):
            model_kwargs = dk.setdefault(name, {})
            section = str(model_kwargs.get(
                "section", model_kwargs.get("_binding_section", ""))).lower()
            if not section:
                raise ValueError(f"{name}: explicit section binding is missing")
            if section == "inherit":
                model_kwargs["corner"] = key
            elif section != key:
                raise ValueError(
                    f"{name}: fixed section {section!r} conflicts with requested "
                    f"corner {key!r}")
            else:
                model_kwargs["corner"] = section
    return dk, None


@dataclass(frozen=True)
class CircuitBinding:
    """Bundle a circuit's structure + process binding + default DC seed.

    Every solver entry point historically threaded the same six per-circuit
    inputs by hand — ``topo / model_types / device_kwargs / nf / corner /
    x0_guess`` — and dropping ``model_types``/``device_kwargs`` on the way silently
    reverted the circuit to the default OTFT PDK (a bug class that bit this
    project three times). :class:`CircuitBinding` captures those inputs once so a
    caller passes ``binding=`` instead of re-plumbing the cluster, closing that
    gap by construction.

    Fields
    ------
    topo:
        The :class:`~circuitopt.circuit.topology.Topology` (circuit structure). Typed loosely to
        avoid a hard import dependency on the topology module.
    model_types:
        Complete ``{device: model-registry key}`` map (e.g.
        ``freepdk45.nmos``). It may be omitted from the dataclass constructor only
        when ``topo`` already owns the complete explicit map.
    device_kwargs:
        Complete per-device binding metadata (``section`` and ``bin``) plus
        constructor kwargs such as ``vb`` and baked silicon ``corner``.
    nf:
        Finger count: ``None``, a global int, or a per-device map.
    corner:
        Solver-side corner (an OTFT process-corner name / shift-map). Silicon
        discrete corners do NOT live here — route them through :meth:`at_corner`,
        which bakes them onto ``device_kwargs`` instead.
    dc_seed:
        Default DC seed dict (the ``x0_guess`` default a solver would otherwise
        receive inline). ``None`` leaves seeding to the solver's own guesses.

    The dataclass is frozen and its dict fields are treated as immutable by
    convention (no deep copy). :meth:`at_corner` never mutates in place —
    :func:`apply_silicon_corner` copies ``device_kwargs`` before stamping.
    """

    topo: Any
    model_types: Mapping[str, str] | None = None
    device_kwargs: Mapping[str, Mapping[str, Any]] | None = None
    nf: int | Mapping[str, int] | None = None
    corner: str | Mapping[str, Any] | None = None
    dc_seed: Mapping[str, float] | None = None

    def build(self, sizes: Mapping[str, tuple[float, float]]) -> dict[str, TransistorModel]:
        """Build ``{name: TransistorModel}`` for *sizes* under this binding."""
        return build_devices(sizes, nf=self.nf, corner=self.corner, topo=self.topo,
                             model_types=self.model_types,
                             device_kwargs=self.device_kwargs)

    def at_corner(self, corner: str | Mapping[str, Any] | None) -> CircuitBinding:
        """Return a binding routed to *corner*.

        A silicon corner name (``tt/ss/ff/sf/fs`` or ``nom``) is baked onto the
        silicon devices' ``device_kwargs`` and the solver corner cleared; any other
        value (an OTFT corner name / shift-map) is carried through on ``corner``.
        ``None`` returns ``self`` unchanged.
        """
        if corner is None:
            return self
        dk, solver_corner = apply_silicon_corner(self.model_types, self.device_kwargs,
                                                 corner)
        return dataclasses.replace(self, device_kwargs=dk, corner=solver_corner)


def resolve_binding(binding: CircuitBinding | None, *, topo: Any = None,
                    nf: int | Mapping[str, int] | None = None,
                    corner: str | Mapping[str, Any] | None = None,
                    model_types: Mapping[str, str] | None = None,
                    device_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
                    x0_guess: Any = None) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Resolve the six-param cluster from a *binding* + explicit overrides.

    Returns ``(topo, nf, corner, model_types, device_kwargs, x0_guess)``. An
    explicit non-``None`` keyword always wins; otherwise the binding supplies the
    default (``binding.dc_seed`` backs ``x0_guess``). With ``binding=None`` every
    field passes through unchanged, so the legacy kwargs path is byte-identical.
    ``topo`` still defaults to ``None`` here — each solver applies its own module
    default (``AFE_TOPO``) after this returns.
    """
    if binding is None:
        if model_types is None and topo is not None:
            model_types = getattr(topo, "model_types", None)
        if device_kwargs is None and topo is not None:
            device_kwargs = getattr(topo, "device_kwargs", None)
        return topo, nf, corner, model_types, device_kwargs, x0_guess
    if topo is None:
        topo = binding.topo
    if nf is None:
        nf = binding.nf
    if corner is None:
        corner = binding.corner
    if model_types is None:
        model_types = binding.model_types
    if device_kwargs is None:
        device_kwargs = binding.device_kwargs
    if x0_guess is None:
        x0_guess = binding.dc_seed
    return topo, nf, corner, model_types, device_kwargs, x0_guess
