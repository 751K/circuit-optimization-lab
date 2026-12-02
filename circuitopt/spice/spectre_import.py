"""Map a parsed Spectre netlist onto a CircuitOpt circuit dictionary.

Parsing and mapping are separate on purpose.  :func:`parse_spectre_netlist`
reads syntax (the escape-aware reader in the compiled core,
``circuitopt_core.spectre_parse_netlist``) and is free of opinions; the mapping
has to *make choices* — which nets
are supply rails, which parasitics are worth keeping, what a foundry instance
parameter means — and choices belong where a caller can see and override them.

Everything it decides, it reports.  :class:`ImportReport` records how many
parasitics were pruned and how much capacitance that discarded, which foundry
parameters were dropped on the floor, and which instances had no mapping at all.
A post-layout netlist is far too large to eyeball, so an importer that quietly
loses 3% of the devices is worse than one that refuses: read the report.

Not modelled (and reported, never silently ignored):

``ad``/``as``/``pd``/``ps``
    Junction area and perimeter.  The native BSIM4 backend takes W/L/NF/M only,
    so diffusion capacitance comes from the model defaults rather than from the
    extracted geometry.
``sa``/``sb``/``sca``/``scb``/``scc``
    Stress and well-proximity terms.  At 65 nm these shift Vt by tens of mV, so
    an imported circuit is *not* a substitute for the foundry deck in Spectre.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import circuitopt_core

#: A netlist statement could not be read (a ``ValueError``; ``.line`` is the
#: 1-based first physical line of the statement).
SpectreSyntaxError = circuitopt_core.SpectreSyntaxError
parse_spice_number = circuitopt_core.spice_parse_number


# ── statements ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Instance:
    """``name (t1 t2 ...) master p=v ...`` — a device.

    ``name``, ``terminals`` and ``master`` are **unescaped**: the Spectre
    ``CONFIG\\(1\\)`` reaches you as ``CONFIG(1)``.  ``params`` values stay raw
    text, because a value may be a number, a quoted string or an expression and
    only the consumer knows which it wants.
    """

    name: str
    terminals: tuple[str, ...]
    master: str
    params: Mapping[str, str]
    line: int


@dataclass(frozen=True)
class Directive:
    """A parenthesis-free statement: ``simulatorOptions options reltol=1e-3``."""

    name: str
    keyword: str
    params: Mapping[str, str]
    line: int


@dataclass(frozen=True)
class Include:
    """``include "path" section=tt_lib`` (or ``ahdl_include``)."""

    path: str
    section: str | None
    ahdl: bool
    line: int


@dataclass(frozen=True)
class Global:
    """``global 0 vdd!`` — nodes shared by every scope."""

    nodes: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class Language:
    """``simulator lang=spectre``."""

    lang: str
    line: int


@dataclass(frozen=True)
class Unknown:
    """A statement the reader has no shape for. Kept so nothing vanishes."""

    text: str
    line: int


Statement = Instance | Directive | Include | Global | Language | Unknown


@dataclass(frozen=True)
class SpectreNetlist:
    """Every statement of one ``.scs`` file, in source order."""

    statements: tuple[Statement, ...]
    path: str | None = None

    @property
    def instances(self) -> tuple[Instance, ...]:
        return tuple(s for s in self.statements if isinstance(s, Instance))

    @property
    def includes(self) -> tuple[Include, ...]:
        return tuple(s for s in self.statements if isinstance(s, Include))

    @property
    def unknowns(self) -> tuple[Unknown, ...]:
        return tuple(s for s in self.statements if isinstance(s, Unknown))

    @property
    def global_nodes(self) -> tuple[str, ...]:
        out: list[str] = []
        for statement in self.statements:
            if isinstance(statement, Global):
                out.extend(n for n in statement.nodes if n not in out)
        return tuple(out)

    def masters(self) -> dict[str, int]:
        """Instance count per master, most common first — a netlist inventory."""
        counts: dict[str, int] = {}
        for instance in self.instances:
            counts[instance.master] = counts.get(instance.master, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def nodes(self) -> tuple[str, ...]:
        """Every distinct terminal net, in first-seen order."""
        seen: dict[str, None] = {}
        for instance in self.instances:
            for terminal in instance.terminals:
                seen.setdefault(terminal, None)
        return tuple(seen)


_STATEMENT_TYPES = {cls.__name__: cls for cls in
                    (Instance, Directive, Include, Global, Language, Unknown)}


def _statement(record: Mapping) -> Statement:
    fields = dict(record)
    cls = _STATEMENT_TYPES[fields.pop("type")]
    for key in ("terminals", "nodes"):
        if key in fields:
            fields[key] = tuple(fields[key])
    return cls(**fields)


def parse_spectre_netlist(text: str, *, path: str | None = None) -> SpectreNetlist:
    """Read a flat Spectre netlist into a typed statement stream.

    Comments, continuations and Spectre's backslash escapes are resolved by the
    compiled reader; a statement it has no shape for comes back as
    :class:`Unknown`. Hierarchy is *not* elaborated: a ``subckt`` body comes
    back as :class:`Unknown` statements. Malformed syntax raises
    :data:`SpectreSyntaxError`.
    """
    parsed = circuitopt_core.spectre_parse_netlist(text, path)
    return SpectreNetlist(
        statements=tuple(_statement(record) for record in parsed["statements"]),
        path=parsed["path"],
    )


# Foundry instance parameters the native backend has no home for. Listed so the
# report can name them instead of letting them vanish.
_UNMODELLED_MOS_PARAMS = frozenset({
    "ad", "as", "pd", "ps", "nrd", "nrs", "sd",
    "sa", "sb", "sca", "scb", "scc", "sigma",
})

_RAIL_PATTERN = re.compile(
    r"^(?:0|gnd\w*|vss\w*|vdd\w*|vcc\w*|vee\w*|avdd\w*|dvdd\w*|avss\w*|dvss\w*)$",
    re.IGNORECASE,
)

_NMOS_PREFIXES = ("nch", "nmos", "nfet")
_PMOS_PREFIXES = ("pch", "pmos", "pfet")


# An RCX export splits one schematic net into segments and prefixes each with a
# number: `4:I11|I0|net32` is a segment of `I11|I0|net32`.
_RCX_SEGMENT = re.compile(r"^\d+:")
_HIER_SEP = "|"


class SpectreImportError(ValueError):
    """The netlist cannot be expressed as a CircuitOpt circuit."""


def net_path(net: str) -> str:
    """The schematic path of a net, with any RCX segment prefix removed."""
    return _RCX_SEGMENT.sub("", net)


@dataclass(frozen=True)
class BlockSelection:
    """One hierarchical block carved out of a flat extracted netlist."""

    netlist: SpectreNetlist
    prefix: str
    internal_nets: frozenset[str]
    boundary_nets: tuple[str, ...]
    devices: int
    parasitics: int
    straddling_parasitics: int

    def summary(self) -> str:
        return (
            f"block {self.prefix}: {self.devices} devices, "
            f"{self.parasitics} parasitics ({self.straddling_parasitics} "
            f"straddling), {len(self.internal_nets)} internal nets, "
            f"{len(self.boundary_nets)} boundary nets"
        )


def select_block(netlist: SpectreNetlist, prefix: str) -> BlockSelection:
    """Carve one design block out of a flat ``av_extracted`` netlist.

    Cadence flattens the hierarchy but keeps it in the *names*: a device reads
    ``I11|I214|M1`` and its nets read ``I11|I214|D3(5)``.  That is enough to put
    the block back together, and it has to be, because a full-chip netlist is
    not a useful simulation target — 4,936 devices of mostly digital logic have
    no meaningful DC operating point without clocks.

    Membership is decided by *nets*, not by instance names.  Extracted
    parasitics are named flat (``c1``, ``re6558``) however deep the nets they
    connect, so selecting by instance name would take every transistor and not
    one coupling capacitor.

    A parasitic is kept when **either** terminal is inside the block, so the
    loading the block actually sees survives.  That pulls in nets belonging to
    the rest of the chip: those are the block's ports, returned as
    ``boundary_nets``.  They are *not* driven by anything in the selection — a
    caller must pin them (pass them in ``rails``) or the block floats.
    """
    prefix = str(prefix).strip().strip(_HIER_SEP)
    if not prefix:
        raise SpectreImportError("block prefix must be non-empty")
    scope = prefix + _HIER_SEP

    internal = frozenset(
        net for net in netlist.nodes() if net_path(net).startswith(scope))
    if not internal:
        raise SpectreImportError(
            f"no net belongs to block {prefix!r}; check the prefix against "
            "the hierarchy in the instance names")

    kept: list = []
    straddling = 0
    devices = parasitics = 0
    for instance in netlist.instances:
        if instance.master.lower() in {"capacitor", "resistor"}:
            inside = [t in internal for t in instance.terminals]
            if not any(inside):
                continue
            straddling += not all(inside)
            parasitics += 1
        elif instance.name.startswith(scope):
            devices += 1
        else:
            continue
        kept.append(instance)

    if not devices:
        raise SpectreImportError(
            f"block {prefix!r} selected no devices; the prefix names nets but "
            "no instances")

    touched: dict[str, None] = {}
    for instance in kept:
        for terminal in instance.terminals:
            touched.setdefault(terminal, None)
    boundary = tuple(net for net in touched if net not in internal)

    carved = SpectreNetlist(
        statements=tuple(
            s for s in netlist.statements if not isinstance(s, Instance)
        ) + tuple(kept),
        path=netlist.path,
    )
    return BlockSelection(
        netlist=carved,
        prefix=prefix,
        internal_nets=internal,
        boundary_nets=boundary,
        devices=devices,
        parasitics=parasitics,
        straddling_parasitics=straddling,
    )


@dataclass
class ImportReport:
    """What the mapping kept, changed, and could not represent."""

    devices: int = 0
    resistors: int = 0
    capacitors: int = 0
    nodes: int = 0
    rails: tuple[str, ...] = ()
    capacitors_pruned: int = 0
    capacitance_pruned_F: float = 0.0
    capacitance_total_F: float = 0.0
    shorted_capacitors: int = 0
    block: str | None = None
    boundary_nets: tuple[str, ...] = ()
    skipped: dict[str, int] = field(default_factory=dict)
    dropped_params: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """A few lines a human can actually check the import against."""
        lines = [
            f"devices    {self.devices}",
            f"resistors  {self.resistors}",
            f"capacitors {self.capacitors}"
            + (
                f"  (pruned {self.capacitors_pruned}, "
                f"{self.capacitance_pruned_F * 1e12:.3f} pF of "
                f"{self.capacitance_total_F * 1e12:.3f} pF)"
                if self.capacitors_pruned
                else ""
            ),
            f"nodes      {self.nodes} solved + {len(self.rails)} rails",
        ]
        if self.block:
            lines.append(
                f"block      {self.block} "
                f"({len(self.boundary_nets)} boundary nets)")
        if self.shorted_capacitors:
            lines.append(f"shorted caps dropped: {self.shorted_capacitors}")
        if self.skipped:
            listed = ", ".join(f"{k}x{v}" for k, v in sorted(self.skipped.items()))
            lines.append(f"UNMAPPED instances: {listed}")
        if self.dropped_params:
            listed = ", ".join(f"{k}x{v}" for k, v in sorted(self.dropped_params.items()))
            lines.append(f"dropped foundry params: {listed}")
        for warning in self.warnings:
            lines.append(f"warning: {warning}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ImportResult:
    circuit: dict
    report: ImportReport


def infer_rails(netlist: SpectreNetlist) -> tuple[str, ...]:
    """Guess which nets are supplies/ground, by ``global`` and by name.

    A guess, deliberately conservative: it matches ground and ``V(DD|SS|CC|EE)``
    families and nothing else.  ``VREF`` or ``VCM`` are *signals* to a converter
    even though they are quiet, and treating a signal as a fixed rail would hide
    exactly the behaviour a designer wants to see.  Override with ``rails=``.
    """
    found = list(netlist.global_nodes)
    for node in netlist.nodes():
        if node not in found and _RAIL_PATTERN.match(node):
            found.append(node)
    return tuple(found)


def _polarity(master: str) -> str | None:
    lowered = master.lower()
    if lowered.startswith(_NMOS_PREFIXES):
        return "nmos"
    if lowered.startswith(_PMOS_PREFIXES):
        return "pmos"
    return None


def _number(instance: Instance, key: str) -> float:
    try:
        return parse_spice_number(instance.params[key])
    except (KeyError, ValueError) as exc:
        raise SpectreImportError(
            f"{instance.name} (line {instance.line}): "
            f"parameter {key!r} is missing or not numeric"
        ) from exc


def _mult(instance: Instance) -> int:
    """Parallel multiplicity: Spectre spells it ``m``, TSMC macros use ``multi``."""
    raw = instance.params.get("m") or instance.params.get("multi") or "1"
    value = int(round(parse_spice_number(raw)))
    return max(value, 1)


def spectre_to_circuit(
    netlist: SpectreNetlist,
    *,
    name: str,
    rails: Mapping[str, float] | Sequence[str] | None = None,
    supply_v: float = 1.2,
    min_cap: float = 0.0,
    voltage: str = "2.5V",
    corner: str = "tt",
    outputs: Sequence[str] | None = None,
    block: str | None = None,
    boundary_v: float | None = None,
) -> ImportResult:
    """Convert a flat Spectre netlist into a circuit dict plus an import report.

    ``rails`` may be a mapping of net -> volts, or just the net names (ground
    nets get 0 V, everything else ``supply_v``).  When omitted, rails are
    inferred by :func:`infer_rails`; the report says which nets that caught.

    ``min_cap`` drops extracted couplings below the threshold in farads.  On a
    post-layout export this is the difference between a runnable matrix and an
    unusable one, and the report states exactly how much capacitance went away
    so the pruning can be defended rather than assumed.

    ``block`` carves out one hierarchical block first (see :func:`select_block`).
    Its boundary nets have no driver inside the selection; ``boundary_v`` pins
    them all at one voltage as a crude but *stated* boundary condition, and
    anything named in ``rails`` overrides that per net.  Leaving both unset
    keeps them as solved nodes, which will float — the report says so.

    MOS geometry is converted from Spectre metres to the micrometres the PDK
    binding expects.
    """
    report = ImportReport()

    boundary: tuple[str, ...] = ()
    if block is not None:
        selection = select_block(netlist, block)
        netlist = selection.netlist
        boundary = selection.boundary_nets
        report.block = selection.prefix
        report.boundary_nets = boundary

    if rails is None:
        rail_names = infer_rails(netlist)
        rail_values = {
            n: (0.0 if _is_ground(n) else supply_v) for n in rail_names
        }
        if rail_names:
            report.warnings.append(
                "rails were inferred by name ("
                + ", ".join(rail_names)
                + f"); supplies default to {supply_v} V — pass rails= to set them"
            )
    elif isinstance(rails, Mapping):
        rail_values = {str(k): float(v) for k, v in rails.items()}
    else:
        rail_values = {
            str(n): (0.0 if _is_ground(str(n)) else supply_v) for n in rails
        }

    if boundary:
        if boundary_v is None:
            report.warnings.append(
                f"{len(boundary)} boundary nets of block {block!r} have no "
                "driver in the selection and will float; pass boundary_v= or "
                "name them in rails=")
        else:
            pinned = [n for n in boundary if n not in rail_values]
            for net in pinned:
                rail_values[net] = float(boundary_v)
            report.warnings.append(
                f"{len(pinned)} boundary nets pinned at {boundary_v} V")

    report.rails = tuple(rail_values)

    devices: list[dict] = []
    models: dict[str, dict] = {}
    resistors: list[dict] = []
    capacitors: list[dict] = []

    for instance in netlist.instances:
        master = instance.master
        lowered = master.lower()

        if lowered == "capacitor":
            _add_capacitor(instance, capacitors, report, min_cap=min_cap)
            continue

        if lowered == "resistor":
            if len(instance.terminals) != 2:
                report.skipped[master] = report.skipped.get(master, 0) + 1
                continue
            resistors.append({
                "name": instance.name,
                "a": instance.terminals[0],
                "b": instance.terminals[1],
                "R": _number(instance, "r"),
            })
            continue

        polarity = _polarity(master)
        if polarity is None or len(instance.terminals) != 4:
            report.skipped[master] = report.skipped.get(master, 0) + 1
            continue

        drain, gate, source, bulk = instance.terminals
        device: dict = {
            "name": instance.name,
            "drain": drain,
            "gate": gate,
            "source": source,
            "W": _number(instance, "w") * 1e6,
            "L": _number(instance, "l") * 1e6,
        }
        nf = int(round(parse_spice_number(instance.params.get("nf", "1"))))
        if nf > 1:
            device["NF"] = nf
        mult = _mult(instance)
        if mult > 1:
            device["M"] = mult
        devices.append(device)

        binding: dict = {
            "pdk": "tsmc65n",
            "model": master,
            "section": "inherit",
            "bin": "auto",
            "voltage": voltage,
        }
        if bulk in rail_values:
            # `bulk_rail` names the rail and `vb` carries its voltage; the
            # solver cross-checks them, so emitting one without the other is
            # rejected rather than silently biased at 0 V.
            binding["bulk_rail"] = bulk
            binding["vb"] = float(rail_values[bulk])
        else:
            binding["vb"] = 0.0
            report.warnings.append(
                f"{instance.name}: bulk net {bulk!r} is not a rail; "
                "bulk pinned to 0 V"
            )
        models[instance.name] = binding

        for key in instance.params:
            if key in _UNMODELLED_MOS_PARAMS:
                report.dropped_params[key] = report.dropped_params.get(key, 0) + 1

    used = _used_nodes(devices, resistors, capacitors)
    solved = [n for n in used if n not in rail_values]

    report.devices = len(devices)
    report.resistors = len(resistors)
    report.capacitors = len(capacitors)
    report.nodes = len(solved)

    circuit: dict = {
        "name": name,
        "description": (
            f"Imported from {netlist.path or 'a Spectre netlist'} by "
            "circuitopt.spice.spectre_import. Junction and stress parameters "
            "are not carried over; see the import report."
        ),
        "solved": solved,
        "rails": {net: float(v) for net, v in rail_values.items()},
        "devices": devices,
        "models": models,
    }
    if resistors:
        circuit["resistors"] = resistors
    if capacitors:
        circuit["capacitors"] = capacitors
    if outputs:
        circuit["outputs"] = list(outputs)

    if not solved:
        raise SpectreImportError(
            "every net was classified as a rail; nothing left to solve")

    return ImportResult(circuit=circuit, report=report)


def _is_ground(net: str) -> bool:
    return net == "0" or bool(re.match(r"^(?:gnd|vss|dvss|avss|vee)\w*$", net, re.I))


def _add_capacitor(
    instance: Instance,
    out: list[dict],
    report: ImportReport,
    *,
    min_cap: float,
) -> None:
    if len(instance.terminals) != 2:
        report.skipped[instance.master] = report.skipped.get(instance.master, 0) + 1
        return
    a, b = instance.terminals
    value = _number(instance, "c")
    report.capacitance_total_F += value
    if a == b:
        report.shorted_capacitors += 1
        return
    if value < min_cap:
        report.capacitors_pruned += 1
        report.capacitance_pruned_F += value
        return
    out.append({"name": instance.name, "a": a, "b": b, "C": value})


def _used_nodes(
    devices: Sequence[Mapping],
    resistors: Sequence[Mapping],
    capacitors: Sequence[Mapping],
) -> list[str]:
    """Every net the emitted circuit references, in first-seen order."""
    seen: dict[str, None] = {}
    for device in devices:
        for key in ("drain", "gate", "source"):
            seen.setdefault(device[key], None)
    for element in (*resistors, *capacitors):
        seen.setdefault(element["a"], None)
        seen.setdefault(element["b"], None)
    return list(seen)
