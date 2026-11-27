"""Structural parser for Spectre model libraries (``library``/``section`` files).

Foundry Spectre decks such as Cadence GPDK045 are not netlists: they are model
libraries made of ``section`` blocks holding ``parameters`` statements,
``statistics`` blocks, ``include ... section=`` references, ``inline subckt``
device wrappers and binned ``model NAME bsim4 { 1: ... 2: ... }`` cards. This
module turns that text into plain data. It evaluates nothing: every value is
kept as its expression string, so a PDK adapter can evaluate it in a scope of
its choosing with :class:`circuitopt.spice.expressions.EvaluationScope`.

Only the constructs needed for model elaboration are interpreted; anything
else inside a section (behavioural sources, analyses) is recorded verbatim as
an ``other`` statement so it cannot be silently mistaken for a parameter.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

_ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_.$]*)\s*=(?!=)")
_BIN_PREFIX = re.compile(r"^(\d+)\s*:\s*(.*)$")
_INSTANCE = re.compile(
    r"^([A-Za-z_][\w.$]*)\s*\(([^)]*)\)\s*([A-Za-z_][\w.$]*)\s*(.*)$")
_SUBCKT = re.compile(
    r"^(inline\s+)?subckt\s+([A-Za-z_][\w.$]*)\s*\(?([^)]*)\)?\s*$", re.IGNORECASE)
_MODEL = re.compile(
    r"^model\s+([A-Za-z_][\w.$]*)\s+([A-Za-z_][\w]*)\s*(\{)?\s*(.*)$", re.IGNORECASE)
_INCLUDE = re.compile(
    r'^include\s+"([^"]+)"(?:\s+section\s*=\s*([A-Za-z_][\w.$]*))?\s*$', re.IGNORECASE)


class SpectreModelSyntaxError(ValueError):
    """The model library uses a construct this parser does not understand."""


def split_assignments(text: str) -> dict[str, str]:
    """Split ``a=1 b = c+d e=f(x)`` into an ordered ``{name: expression}``.

    Expressions in model decks carry no internal whitespace around ``=``, so the
    start of each ``name=`` marks the end of the previous expression.
    """
    matches = list(_ASSIGNMENT.finditer(text))
    if not matches and text.strip():
        raise SpectreModelSyntaxError(f"expected name=value assignments: {text!r}")
    if matches and text[:matches[0].start()].strip():
        raise SpectreModelSyntaxError(
            f"unexpected text before assignment: {text[:matches[0].start()]!r}")
    result: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        expression = text[match.end():end].strip()
        if not expression:
            raise SpectreModelSyntaxError(
                f"empty expression for {match.group(1)!r} in {text!r}")
        result[match.group(1)] = expression
    return result


@dataclass
class ModelBin:
    index: int
    parameters: dict[str, str]


@dataclass
class SpectreModel:
    name: str
    kind: str
    bins: list[ModelBin]


@dataclass
class SpectreInstance:
    name: str
    nodes: tuple[str, ...]
    master: str
    parameters: dict[str, str]


@dataclass
class SpectreSubckt:
    name: str
    ports: tuple[str, ...]
    inline: bool
    parameters: dict[str, str] = field(default_factory=dict)
    instances: list[SpectreInstance] = field(default_factory=list)
    models: list[SpectreModel] = field(default_factory=list)
    includes: list[tuple[str, str | None]] = field(default_factory=list)


@dataclass
class SpectreStatistics:
    process: dict[str, str]
    mismatch: dict[str, str]


@dataclass
class SpectreSection:
    name: str
    parameters: dict[str, str] = field(default_factory=dict)
    includes: list[tuple[str, str | None]] = field(default_factory=list)
    subckts: dict[str, SpectreSubckt] = field(default_factory=dict)
    models: dict[str, SpectreModel] = field(default_factory=dict)
    statistics: list[SpectreStatistics] = field(default_factory=list)
    other: list[str] = field(default_factory=list)
    order: list[tuple[str, object]] = field(default_factory=list)


@dataclass
class SpectreModelLibrary:
    path: str
    sections: dict[str, SpectreSection]

    def section(self, name: str) -> SpectreSection:
        try:
            return self.sections[name.lower()]
        except KeyError as exc:
            raise KeyError(
                f"{os.path.basename(self.path)} has no section {name!r}") from exc


def _logical_lines(text: str) -> list[str]:
    """Strip ``//`` comments and join ``+`` continuation lines."""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("*"):
            continue
        if stripped.startswith("+"):
            if not lines:
                raise SpectreModelSyntaxError("continuation line before any statement")
            lines[-1] = f"{lines[-1]} {stripped[1:].strip()}"
            continue
        lines.append(stripped)
    return lines


def _parse_statistics(lines: list[str], start: int) -> tuple[SpectreStatistics, int]:
    """Consume a ``statistics { process {...} mismatch {...} }`` block."""
    depth = 0
    block = None
    stats = SpectreStatistics(process={}, mismatch={})
    index = start
    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("process"):
            block = "process"
        elif lower.startswith("mismatch"):
            block = "mismatch"
        elif lower.startswith("vary"):
            words = line.split()
            if len(words) < 2 or block is None:
                raise SpectreModelSyntaxError(f"bad vary statement: {line!r}")
            target = stats.process if block == "process" else stats.mismatch
            rest = " ".join(words[2:])
            target[words[1]] = rest
        depth += line.count("{") - line.count("}")
        index += 1
        if depth <= 0:
            return stats, index
    raise SpectreModelSyntaxError("unterminated statistics block")


def _parse_model(lines: list[str], start: int) -> tuple[SpectreModel, int]:
    match = _MODEL.match(lines[start])
    name, kind, brace, rest = match.groups()
    if not brace:
        return SpectreModel(name, kind, [ModelBin(0, split_assignments(rest))]), start + 1
    bins: list[ModelBin] = []
    index = start + 1
    pending = rest.strip()
    current: ModelBin | None = None

    def consume(text: str) -> None:
        nonlocal current
        text = text.strip()
        if not text:
            return
        bin_match = _BIN_PREFIX.match(text)
        if bin_match:
            current = ModelBin(int(bin_match.group(1)), {})
            bins.append(current)
            text = bin_match.group(2)
        if current is None:
            current = ModelBin(0, {})
            bins.append(current)
        current.parameters.update(split_assignments(text))

    consume(pending)
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith("}"):
            consume(line[1:])
            return SpectreModel(name, kind, bins), index
        if "}" in line:
            head, tail = line.split("}", 1)
            consume(head)
            if tail.strip():
                raise SpectreModelSyntaxError(f"text after model brace: {tail!r}")
            return SpectreModel(name, kind, bins), index
        consume(line)
    raise SpectreModelSyntaxError(f"unterminated model {name!r}")


def _parse_subckt(lines: list[str], start: int) -> tuple[SpectreSubckt, int]:
    match = _SUBCKT.match(lines[start])
    inline, name, ports = match.groups()
    subckt = SpectreSubckt(
        name=name, ports=tuple(ports.split()), inline=bool(inline))
    index = start + 1
    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("ends"):
            return subckt, index + 1
        if lower.startswith("parameters"):
            subckt.parameters.update(split_assignments(line[len("parameters"):]))
            index += 1
        elif lower.startswith("model "):
            model, index = _parse_model(lines, index)
            subckt.models.append(model)
        elif lower.startswith("include"):
            include = _INCLUDE.match(line)
            if not include:
                raise SpectreModelSyntaxError(f"bad include: {line!r}")
            subckt.includes.append((include.group(1), include.group(2)))
            index += 1
        else:
            instance = _INSTANCE.match(line)
            if not instance:
                raise SpectreModelSyntaxError(
                    f"unrecognised statement in subckt {name!r}: {line!r}")
            inst_name, nodes, master, rest = instance.groups()
            try:
                params = split_assignments(rest)
            except SpectreModelSyntaxError:
                params = {"__raw__": rest}
            subckt.instances.append(SpectreInstance(
                inst_name, tuple(nodes.split()), master, params))
            index += 1
    raise SpectreModelSyntaxError(f"unterminated subckt {name!r}")


def parse_spectre_model_library_text(text: str, path: str = "<text>") -> SpectreModelLibrary:
    lines = _logical_lines(text)
    sections: dict[str, SpectreSection] = {}
    top = SpectreSection("")
    sections[""] = top
    current = top
    index = 0
    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        words = lower.split()
        head = words[0]
        if head in {"simulator", "library", "endlibrary"}:
            index += 1
        elif head == "section":
            current = SpectreSection(line.split()[1].lower())
            if current.name in sections:
                raise SpectreModelSyntaxError(f"duplicate section {current.name!r}")
            sections[current.name] = current
            index += 1
        elif head == "endsection":
            current = top
            index += 1
        elif head == "parameters":
            assignments = split_assignments(line[len("parameters"):])
            current.parameters.update(assignments)
            current.order.append(("parameters", assignments))
            index += 1
        elif head.startswith("statistics"):
            stats, index = _parse_statistics(lines, index)
            current.statistics.append(stats)
        elif head == "include":
            include = _INCLUDE.match(line)
            if not include:
                raise SpectreModelSyntaxError(f"bad include: {line!r}")
            entry = (include.group(1), include.group(2).lower() if include.group(2) else None)
            current.includes.append(entry)
            current.order.append(("include", entry))
            index += 1
        elif head in {"subckt", "inline"}:
            subckt, index = _parse_subckt(lines, index)
            current.subckts[subckt.name.lower()] = subckt
        elif head == "model":
            model, index = _parse_model(lines, index)
            current.models.setdefault(model.name.lower(), model)
        else:
            current.other.append(line)
            index += 1
    return SpectreModelLibrary(path, sections)


def parse_spectre_model_library(path: str) -> SpectreModelLibrary:
    with open(path, encoding="utf-8", errors="ignore") as handle:
        return parse_spectre_model_library_text(handle.read(), path)
