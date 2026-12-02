"""JSON circuit description loader.

The loader converts a compact JSON netlist/config into the objects used by the
solvers: Topology, device sizes, bias values, and optional NF data. It is kept
dependency-free so circuit definitions can live outside Python code.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, Any

from .device_model import get_pdk
from .topology import Topology

if TYPE_CHECKING:
    from pathlib import Path

    from .device_factory import CircuitBinding


@dataclass(frozen=True)
class CircuitSpec:
    name: str
    topology: Topology
    sizes: dict
    bias: dict
    nf: dict | int | None = None
    periodic: dict | None = None
    analyses: dict | None = None
    signoff: dict | None = None
    model_types: dict | None = None      # device name -> model-registry key (e.g. "sky130.nmos")
    device_kwargs: dict | None = None    # device name -> extra ctor kwargs (vb, corner, ...)
    adc: dict | None = None              # optional ADC conversion workflow configuration
    passives: dict | None = None         # PDK-bound resistor/capacitor name -> expansion summary

    def binding(self) -> CircuitBinding:
        """Bundle this spec's structure + process binding + default DC seed.

        Returns a :class:`circuitopt.circuit.device_factory.CircuitBinding` capturing ``topo``,
        ``model_types``, ``device_kwargs``, ``nf`` and the default DC seed (the
        first dict ``dc_guess``, matching the inline seed each analysis uses), so a
        caller can pass ``binding=`` instead of threading the whole cluster.
        """
        from .device_factory import CircuitBinding
        dc_seed = next((g for g in self.topology.dc_guesses if isinstance(g, dict)), None)
        return CircuitBinding(
            topo=self.topology, model_types=self.model_types,
            device_kwargs=self.device_kwargs, nf=self.nf, dc_seed=dc_seed,
        )


def _as_number(value, field):
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    return float(value)


def _load_devices(raw_devices):
    devices = []
    sizes = {}
    nf = {}
    mult = {}
    if not isinstance(raw_devices, list):
        raise ValueError("devices must be a list")

    for i, item in enumerate(raw_devices):
        where = f"devices[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                drain = item["drain"]
                gate = item["gate"]
                source = item["source"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
            if "W" in item and "L" in item:
                sizes[name] = (_as_number(item["W"], f"{where}.W"),
                               _as_number(item["L"], f"{where}.L"))
            if "NF" in item:
                nf[name] = int(item["NF"])
            if "M" in item:
                m = int(item["M"])
                if m < 1:
                    raise ValueError(f"{where}.M must be >= 1, got {m}")
                mult[name] = m
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            name, drain, gate, source = item
        else:
            raise ValueError(f"{where} must be a device object or [name, drain, gate, source]")
        devices.append((str(name), str(drain), str(gate), str(source)))
    return devices, sizes, nf, mult


# Per-device constructor kwargs accepted in a ``models`` entry.
# Restricted to a known set so a typo raises instead of being silently dropped by the
# device constructor's ``**kwargs``. ``vb``/``extract_w``/``temperature`` are floats,
# ``corner`` a SKY130 corner name, ``NF`` an integer finger count.
_MODEL_KWARGS = ("vb", "bulk_rail", "extract_w", "temperature", "voltage", "NF",
                 "layout", "instance")
_MODEL_BINDING_KEYS = ("pdk", "model", "section", "bin")


def _load_models(raw_models, devices):
    """Parse the required explicit per-device process/model selection.

    Every MOS must name ``pdk``, ``model``, ``section`` and ``bin``. ``section`` may
    be ``"inherit"`` so a PVT campaign selects it, while ``bin="auto"`` requests the
    PDK's geometry-based unique-bin selection.
    """
    model_types, device_kwargs = {}, {}
    if not devices:
        return model_types, device_kwargs
    if raw_models is None:
        names = ", ".join(name for name, *_ in devices)
        raise ValueError(f"models is required; every MOS must be explicitly bound: {names}")
    if not isinstance(raw_models, dict):
        raise ValueError(
            "models must map each MOS to {pdk, model, section, bin, ...kwargs}")
    dev_names = {name for name, *_ in devices}
    missing = sorted(dev_names - set(raw_models))
    if missing:
        raise ValueError(
            "Missing explicit model binding for MOS device(s): " + ", ".join(missing))
    for name, spec in raw_models.items():
        if name not in dev_names:
            raise ValueError(f"models[{name!r}]: unknown device {name!r}")
        if not isinstance(spec, dict):
            raise ValueError(
                f"models[{name!r}] must contain pdk, model, section and bin")
        if "type" in spec:
            raise ValueError(
                f"models[{name!r}].type is obsolete; use explicit "
                "{pdk, model, section, bin}")
        absent = [key for key in _MODEL_BINDING_KEYS if key not in spec]
        if absent:
            raise ValueError(
                f"models[{name!r}] missing required binding key(s): {', '.join(absent)}")
        pdk = str(spec["pdk"]).strip()
        model = str(spec["model"]).strip()
        section = str(spec["section"]).strip()
        bin_selector = str(spec["bin"]).strip()
        if not all((pdk, model, section, bin_selector)):
            raise ValueError(f"models[{name!r}] binding values must be non-empty strings")
        model_type = get_pdk(pdk).model_type(model)
        model_types[str(name)] = model_type
        kwargs = {}
        for key, value in spec.items():
            if key in _MODEL_BINDING_KEYS:
                continue
            elif key in _MODEL_KWARGS:
                kwargs[key] = int(value) if key == "NF" else value
            else:
                known = (*_MODEL_BINDING_KEYS, *_MODEL_KWARGS)
                raise ValueError(
                    f"models[{name!r}]: unknown key {key!r}; known: "
                    + ", ".join(repr(k) for k in known))
        if section.lower() != "inherit":
            kwargs["corner"] = section
        kwargs["section"] = section
        kwargs["bin"] = bin_selector
        device_kwargs[str(name)] = kwargs
    return model_types, device_kwargs


def models_from_config(
    data: dict,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """``(model_types, device_kwargs)`` from a parsed circuit dict's ``models`` block.

    A thin accessor so CLI drivers (dataset / optimize / explore) can pull the model
    mapping without re-running the full :func:`circuit_from_dict` parse."""
    if not isinstance(data, dict) or "devices" not in data:
        raise ValueError("circuit dict must carry a 'devices' list")
    devices, _, _, _ = _load_devices(data["devices"])
    return _load_models(data.get("models"), devices)


def _load_sizes(raw_sizes, embedded_sizes):
    sizes = dict(embedded_sizes)
    if raw_sizes is None:
        pass
    elif isinstance(raw_sizes, dict):
        for name, value in raw_sizes.items():
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"sizes[{name!r}] must be [W, L]")
            sizes[str(name)] = (_as_number(value[0], f"sizes[{name!r}][0]"),
                                _as_number(value[1], f"sizes[{name!r}][1]"))
    else:
        raise ValueError("sizes must be an object mapping device name to [W, L]")
    return sizes


def _load_load_caps(raw_caps):
    out = []
    for i, item in enumerate(raw_caps or []):
        if isinstance(item, dict):
            try:
                a = item["a"]
                b = item["b"]
                c = item["C"]
            except KeyError as exc:
                raise ValueError(f"load_caps[{i}] missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            a, b, c = item
        else:
            raise ValueError(f"load_caps[{i}] must be {{a,b,C}} or [a,b,C]")
        out.append((str(a), str(b), _as_number(c, f"load_caps[{i}].C")))
    return out


def _load_elements(raw_items, label, term_keys, value_key, positive=False):
    """Parse two-terminal elements into (name, term0, term1, value) tuples.

    Object form: {"name", <term_keys[0]>, <term_keys[1]>, <value_key>}.
    Tuple form:  [name, term0, term1, value]."""
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"{label}[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                t0 = item[term_keys[0]]
                t1 = item[term_keys[1]]
                val = item[value_key]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            name, t0, t1, val = item
        else:
            raise ValueError(f"{where} must be an object or "
                             f"[name, {term_keys[0]}, {term_keys[1]}, {value_key}]")
        value = _as_number(val, f"{where}.{value_key}")
        if positive and value <= 0:
            raise ValueError(f"{where}.{value_key} must be positive")
        out.append((str(name), str(t0), str(t1), value))
    return out


def _load_vccs(raw_items):
    """Parse VCCS elements into (name, p, q, ctrl_p, ctrl_n, gm) tuples.

    Object form: {"name": "G1", "p": "OUT", "q": "GND",
                   "ctrl_p": "IN", "ctrl_n": "GND", "gm": 1e-4}
    Tuple form:  ["G1", "OUT", "GND", "IN", "GND", 1e-4]
    """
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"vccs[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                p = item["p"]
                q = item["q"]
                cp = item["ctrl_p"]
                cn = item["ctrl_n"]
                gm = item["gm"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 6:
            name, p, q, cp, cn, gm = item
        else:
            raise ValueError(f"{where} must be an object or "
                             f"[name, p, q, ctrl_p, ctrl_n, gm]")
        out.append((str(name), str(p), str(q), str(cp), str(cn),
                    _as_number(gm, f"{where}.gm")))
    return out


def _load_vsources(raw_items):
    """Parse ideal voltage sources into (name, p, q, value) tuples.

    `value` is a constant EMF (number) or a transient input-waveform key (string).
    Object form: {"name": "V1", "p": "IN", "q": "GND", "value": 1.0}
    Tuple form:  ["V1", "IN", "GND", 1.0]
    """
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"vsources[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                p = item["p"]
                q = item["q"]
                value = item["value"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            name, p, q, value = item
        else:
            raise ValueError(f"{where} must be an object or [name, p, q, value]")
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{where}.value must be a number (EMF) or a waveform-key string")
        v = float(value) if isinstance(value, (int, float)) else str(value)
        out.append((str(name), str(p), str(q), v))
    return out


def _load_vcvs(raw_items):
    """Parse VCVS elements into (name, p, q, cp, cn, mu) tuples.

    Object form: {"name": "E1", "p": "OUT", "q": "GND",
                   "cp": "INP", "cn": "INN", "mu": 10.0}
    Tuple form:  ["E1", "OUT", "GND", "INP", "INN", 10.0]
    """
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"vcvs[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                p = item["p"]; q = item["q"]
                cp = item["cp"]; cn = item["cn"]
                mu = item["mu"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 6:
            name, p, q, cp, cn, mu = item
        else:
            raise ValueError(f"{where} must be an object or [name, p, q, cp, cn, mu]")
        out.append((str(name), str(p), str(q), str(cp), str(cn),
                    _as_number(mu, f"{where}.mu")))
    return out


def _load_cccs(raw_items):
    """Parse CCCS elements into (name, p, q, ctrl_name, beta) tuples.

    Object form: {"name": "F1", "p": "OUT", "q": "GND",
                   "ctrl_name": "V1", "beta": 2.0}
    Tuple form:  ["F1", "OUT", "GND", "V1", 2.0]
    """
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"cccs[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                p = item["p"]; q = item["q"]
                ctrl_name = item["ctrl_name"]
                beta = item["beta"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 5:
            name, p, q, ctrl_name, beta = item
        else:
            raise ValueError(f"{where} must be an object or [name, p, q, ctrl_name, beta]")
        out.append((str(name), str(p), str(q), str(ctrl_name),
                    _as_number(beta, f"{where}.beta")))
    return out


def _load_ccvs(raw_items):
    """Parse CCVS elements into (name, p, q, ctrl_name, gamma) tuples.

    Object form: {"name": "H1", "p": "OUT", "q": "GND",
                   "ctrl_name": "V1", "gamma": 100.0}
    Tuple form:  ["H1", "OUT", "GND", "V1", 100.0]
    """
    out = []
    for i, item in enumerate(raw_items or []):
        where = f"ccvs[{i}]"
        if isinstance(item, dict):
            try:
                name = item["name"]
                p = item["p"]; q = item["q"]
                ctrl_name = item["ctrl_name"]
                gamma = item["gamma"]
            except KeyError as exc:
                raise ValueError(f"{where} missing {exc.args[0]!r}") from exc
        elif isinstance(item, (list, tuple)) and len(item) == 5:
            name, p, q, ctrl_name, gamma = item
        else:
            raise ValueError(f"{where} must be an object or [name, p, q, ctrl_name, gamma]")
        out.append((str(name), str(p), str(q), str(ctrl_name),
                    _as_number(gamma, f"{where}.gamma")))
    return out


def _validate_nodes(topo):
    known = set(topo.solved) | set(topo.rails)
    for name, d, g, s in topo.devices:
        for node in (d, g, s):
            if node not in known:
                raise ValueError(f"Device {name} references unknown node {node!r}")
    for a, b, _ in topo.load_caps:
        for node in (a, b):
            if node not in known:
                raise ValueError(f"load_caps references unknown node {node!r}")
    for label, elements in (("Resistor", topo.resistors),
                            ("Capacitor", topo.capacitors),
                            ("Current source", topo.isources)):
        for name, x, y, _ in elements:
            for node in (x, y):
                if node not in known:
                    raise ValueError(f"{label} {name} references unknown node {node!r}")
    for name, p, q, cp, cn, _ in topo.vccs:
        for node in (p, q, cp, cn):
            if node not in known:
                raise ValueError(f"VCCS {name} references unknown node {node!r}")
    for name, p, q, _ in topo.vsources:
        for node in (p, q):
            if node not in known:
                raise ValueError(f"Voltage source {name} references unknown node {node!r}")
        if p == q:
            raise ValueError(f"Voltage source {name} has identical terminals {p!r}")
        if p not in topo.idx and q not in topo.idx:
            raise ValueError(f"Voltage source {name} must connect at least one solved node "
                             f"(both {p!r} and {q!r} are rails)")
    for name, p, q, cp, cn, _ in topo.vcvs:
        for node in (p, q, cp, cn):
            if node not in known:
                raise ValueError(f"VCVS {name} references unknown node {node!r}")
        if p == q:
            raise ValueError(f"VCVS {name} has identical output terminals {p!r}")
        if p not in topo.idx and q not in topo.idx:
            raise ValueError(f"VCVS {name} must connect at least one solved node "
                             f"(both {p!r} and {q!r} are rails)")
    for name, p, q, ctrl_name, _ in topo.cccs:
        for node in (p, q):
            if node not in known:
                raise ValueError(f"CCCS {name} references unknown node {node!r}")
        if ctrl_name not in topo.vsource_index:
            raise ValueError(f"CCCS {name} references unknown branch source {ctrl_name!r}")
    for name, p, q, ctrl_name, _ in topo.ccvs:
        for node in (p, q):
            if node not in known:
                raise ValueError(f"CCVS {name} references unknown node {node!r}")
        if p == q:
            raise ValueError(f"CCVS {name} has identical output terminals {p!r}")
        if p not in topo.idx and q not in topo.idx:
            raise ValueError(f"CCVS {name} must connect at least one solved node "
                             f"(both {p!r} and {q!r} are rails)")
        if ctrl_name not in topo.vsource_index:
            raise ValueError(f"CCVS {name} references unknown branch source {ctrl_name!r}")
    for node in topo.outputs:
        if node not in topo.idx:
            raise ValueError(f"Output node {node!r} must be a solved node")
    names = {name for name, *_ in topo.devices}
    for name in topo.input_drives:
        if name not in names:
            raise ValueError(f"input_drives references unknown device {name!r}")
    for node in topo.ac_drives:
        if node not in known and node not in topo.vsource_index:
            raise ValueError(f"ac_drives references unknown node or source {node!r}")
    for name in topo.transient_inputs:
        if name not in names:
            raise ValueError(f"transient_inputs references unknown device {name!r}")


def _dc_max_iterations(value):
    """Validate the optional DC Newton iteration budget."""
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("dc_max_iterations must be a positive integer")
    return value


_PDK_PASSIVE_KEYS = {"name", "a", "b", "body", "pdk", "model", "w", "l", "mult",
                     "section", "temperature", "segments", "connection"}


def _expand_pdk_passives(data, solved):
    """Expand ``resistors``/``capacitors`` entries that carry a ``pdk`` binding.

    Such an entry names a PDK cell (``{"pdk": "gpdk045", "model": "resnsppoly",
    "w": 2, "l": 40, "body": "GND", "section": "tt"}``) instead of a value. It is
    replaced by the deck's own R/C network; internal nodes are appended to the
    solved set. A resistor may set ``segments`` (with ``connection`` ``series``,
    the default, or ``parallel``): like the Virtuoso pcell, that is ``segments``
    complete copies of the cell, each with its own end resistances, chained
    through nodes ``<name>.j1`` ... or placed in parallel. Returns ``(resistors, capacitors, extra_solved, summary)`` where
    the element lists hold the plain entries plus the expanded primitives.
    """
    resistors = list(data.get("resistors") or [])
    capacitors = list(data.get("capacitors") or [])
    plain = {"resistors": [], "capacitors": []}
    extra_solved: list[str] = []
    summary: dict[str, dict] = {}
    for label, items in (("resistors", resistors), ("capacitors", capacitors)):
        for i, item in enumerate(items):
            if not (isinstance(item, dict) and "pdk" in item):
                plain[label].append(item)
                continue
            where = f"{label}[{i}]"
            unknown = sorted(set(item) - _PDK_PASSIVE_KEYS)
            if unknown:
                raise ValueError(f"{where}: unknown key(s) {unknown}; known: "
                                 f"{sorted(_PDK_PASSIVE_KEYS)}")
            missing = [k for k in ("name", "a", "b", "model", "w", "l", "section")
                       if k not in item]
            if missing:
                raise ValueError(f"{where} missing {missing}")
            pdk = str(item["pdk"]).strip().lower()
            if pdk != "gpdk045":
                raise ValueError(f"{where}: PDK-bound passives are only available "
                                 f"for gpdk045, got {pdk!r}")
            section = str(item["section"]).strip().lower()
            if section == "inherit":
                raise ValueError(
                    f"{where}: a PDK passive needs an explicit section; 'inherit' is "
                    "not routed to passives (set it to the corner you run)")
            from ..pdk.gpdk045.passives import load_gpdk045_passives

            name = str(item["name"])
            terminals = {"p": str(item["a"]), "n": str(item["b"])}
            if "body" in item:
                terminals["body"] = str(item["body"])
            segments = item.get("segments", 1)
            if not isinstance(segments, int) or isinstance(segments, bool) \
                    or segments < 1:
                raise ValueError(f"{where}.segments must be a positive integer")
            connection = str(item.get("connection", "series")).strip().lower()
            if connection not in ("series", "parallel"):
                raise ValueError(
                    f"{where}.connection must be 'series' or 'parallel'")
            if label == "capacitors" and ("segments" in item or "connection" in item):
                raise ValueError(f"{where}: segments apply to resistors only")
            mult = int(item.get("mult", 1))
            series = segments if connection == "series" else 1
            if connection == "parallel":
                mult *= segments
            joints = [f"{name}.j{k}" for k in range(1, series)]
            ends = [terminals["p"], *joints, terminals["n"]]
            parts = []
            try:
                for k in range(series):
                    part_terminals = {**terminals, "p": ends[k], "n": ends[k + 1]}
                    parts.append(load_gpdk045_passives().expand(
                        item["model"], name if series == 1 else f"{name}.s{k + 1}",
                        part_terminals,
                        width_um=_as_number(item["w"], f"{where}.w"),
                        length_um=_as_number(item["l"], f"{where}.l"),
                        mult=mult,
                        corner=section,
                        temperature_c=_as_number(item.get("temperature", 300.15),
                                                 f"{where}.temperature") - 273.15,
                    ))
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            internal = [*joints, *(n for part in parts for n in part.internal_nodes)]
            for node in internal:
                if node in solved or node in extra_solved:
                    raise ValueError(f"{where}: internal node {node!r} collides")
                extra_solved.append(node)
            for part in parts:
                plain["resistors"].extend(list(r) for r in part.resistors)
                plain["capacitors"].extend(list(c) for c in part.capacitors)
            entry = {"pdk": pdk, "model": parts[0].model, "subckt": parts[0].subckt,
                     "section": section, "terminals": terminals,
                     "internal_nodes": internal}
            if label == "resistors":
                entry["R"] = sum(part.terminal_resistance for part in parts)
                if segments > 1:
                    entry["segments"], entry["connection"] = segments, connection
            entry["C_parasitic" if label == "resistors" else "C_total"] = \
                sum(part.total_capacitance for part in parts)
            summary[name] = entry
    return plain["resistors"], plain["capacitors"], extra_solved, summary


def _guess_internal_nodes(guesses, summary, rails, bias):
    """Seed passive internal nodes halfway between their two terminals."""
    if not summary:
        return guesses

    def known(guess, node):
        if node in guess:
            return guess[node]
        rail = rails.get(node)
        if isinstance(rail, (int, float)):
            return float(rail)
        if isinstance(rail, str) and rail in bias:
            return float(bias[rail])
        return None

    out = []
    for guess in guesses:
        guess = dict(guess)
        for entry in summary.values():
            a = known(guess, entry["terminals"]["p"])
            b = known(guess, entry["terminals"]["n"])
            if a is None or b is None:
                continue
            for node in entry["internal_nodes"]:
                guess.setdefault(node, 0.5 * (a + b))
        out.append(guess)
    return out


def circuit_from_dict(data):
    """Build CircuitSpec from a parsed JSON object."""
    if not isinstance(data, dict):
        raise ValueError("Circuit JSON root must be an object")
    name = str(data.get("name", "unnamed"))
    try:
        solved = data["solved"]
        rails = data["rails"]
        raw_devices = data["devices"]
    except KeyError as exc:
        raise ValueError(f"Circuit JSON missing required field {exc.args[0]!r}") from exc
    if not isinstance(rails, dict):
        raise ValueError("rails must be an object")

    devices, embedded_sizes, embedded_nf, embedded_mult = _load_devices(raw_devices)
    sizes = _load_sizes(data.get("sizes"), embedded_sizes)
    missing_sizes = [dev for dev, *_ in devices if dev not in sizes]
    if missing_sizes:
        raise ValueError(f"Missing W/L sizes for devices: {', '.join(missing_sizes)}")

    nf = data.get("nf")
    if nf is None:
        nf = embedded_nf or None
    elif isinstance(nf, dict):
        merged = dict(embedded_nf)
        merged.update({str(k): int(v) for k, v in nf.items()})
        nf = merged
    else:
        nf = int(nf)

    solved = [str(x) for x in solved]
    raw_resistors, raw_capacitors, passive_nodes, passive_summary = \
        _expand_pdk_passives(data, solved)
    solved = solved + passive_nodes
    raw_bias = {str(k): v for k, v in data.get("bias", {}).items()}
    dc_guesses = _guess_internal_nodes(
        [{str(k): float(v) for k, v in guess.items()}
         for guess in data.get("dc_guesses", [])],
        passive_summary, rails, raw_bias)

    topo = Topology(
        solved=solved,
        devices=devices,
        rails={str(k): v for k, v in rails.items()},
        outputs=tuple(str(x) for x in data.get("outputs", ())),
        input_drives={str(k): float(v) for k, v in data.get("input_drives", {}).items()},
        ac_drives={str(k): float(v) for k, v in data.get("ac_drives", {}).items()},
        load_caps=_load_load_caps(data.get("load_caps")),
        dc_guesses=dc_guesses,
        aliases={str(k): str(v) for k, v in data.get("aliases", {}).items()},
        transient_inputs={str(k): str(v) for k, v in data.get("transient_inputs", {}).items()},
        resistors=_load_elements(raw_resistors, "resistors", ("a", "b"), "R",
                                 positive=True),
        capacitors=_load_elements(raw_capacitors, "capacitors", ("a", "b"), "C",
                                  positive=True),
        isources=_load_elements(data.get("current_sources"), "current_sources",
                                ("nplus", "nminus"), "I"),
        vccs=_load_vccs(data.get("vccs")),
        vsources=_load_vsources(data.get("vsources")),
        vcvs=_load_vcvs(data.get("vcvs")),
        cccs=_load_cccs(data.get("cccs")),
        ccvs=_load_ccvs(data.get("ccvs")),
        device_mult=embedded_mult,
        dc_max_iterations=_dc_max_iterations(data.get("dc_max_iterations")),
    )
    _validate_nodes(topo)
    model_types, device_kwargs = _load_models(data.get("models"), devices)
    topo.model_types = dict(model_types)
    topo.device_kwargs = {
        str(dev): dict(kwargs) for dev, kwargs in device_kwargs.items()
    }
    bias = {str(k): float(v) for k, v in data.get("bias", {}).items()}
    periodic = data.get("periodic")
    if periodic is not None and not isinstance(periodic, dict):
        raise ValueError("periodic must be an object")
    analyses = data.get("analyses")
    if analyses is not None and not isinstance(analyses, dict):
        raise ValueError("analyses must be an object")
    signoff = data.get("signoff")
    if signoff is not None and not isinstance(signoff, dict):
        raise ValueError("signoff must be an object")
    adc = data.get("adc")
    if adc is not None and not isinstance(adc, dict):
        raise ValueError("adc must be an object")
    return CircuitSpec(
        name=name, topology=topo, sizes=sizes, bias=bias, nf=nf,
        periodic=dict(periodic) if periodic is not None else None,
        analyses=dict(analyses) if analyses is not None else None,
        signoff=dict(signoff) if signoff is not None else None,
        model_types=model_types or None, device_kwargs=device_kwargs or None,
        adc=dict(adc) if adc is not None else None,
        passives=passive_summary or None,
    )


def load_circuit_json(path: str | Path) -> CircuitSpec:
    """Load a circuit JSON file and return CircuitSpec."""
    with open(path, "r", encoding="utf-8") as f:
        return circuit_from_dict(json.load(f))
