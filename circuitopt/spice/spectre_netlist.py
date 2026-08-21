"""Escape-aware reader for flat Spectre circuit netlists (``.scs``).

This is deliberately *not* :mod:`circuitopt.spice.parser`.  That module reads
HSPICE **model libraries** — ``.model`` cards, ``.lib`` sections, foundry
parameter expressions.  This one reads a **circuit**: the instance statements a
Cadence ``av_extracted`` export emits.  The two grammars share almost nothing
beyond number suffixes, so they stay separate.

Why an explicit lexer instead of a regex
----------------------------------------
Extracted netlists name nets after layout hierarchy, and Spectre escapes every
character that would otherwise be syntax::

    I10\\|I0\\(0\\)\\|M1 (VDDE \\9\\:I10\\|net1\\(12\\) EVTFLAG VDDE) pch_hvt l=6e-08 \\
            w=6e-07 m=1 nf=1

The instance name, three of the four terminals, and the master all contain
``\\(``, ``\\)``, ``\\|`` or ``\\:``.  A naive ``\\((.*?)\\)`` terminal match
latches onto the *escaped* parenthesis inside the first net name and mis-reads
the statement — on a real 58k-line export that silently turns net names into
device masters.  So scanning is character-by-character with one rule: a
backslash makes the next character a literal part of the current token, never
syntax.

The reader stops at syntax.  It resolves continuations, comments, escapes and
statement shapes, and hands back a typed statement stream; mapping that stream
onto a CircuitOpt circuit is a separate job, because the mapping needs choices
(what is a rail, which parasitics survive) that parsing must not make.

Nothing is dropped silently: a statement this module does not recognise is
still returned, as :class:`Unknown`, carrying its source line.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence


class SpectreSyntaxError(ValueError):
    """A netlist statement could not be read."""

    def __init__(self, message: str, *, line: int) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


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
    """A statement this reader has no shape for. Kept so nothing vanishes."""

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


# ── lexing ──────────────────────────────────────────────────────────────────

def unescape(token: str) -> str:
    """Drop Spectre's backslash escapes: ``CONFIG\\(1\\)`` -> ``CONFIG(1)``.

    A trailing lone backslash is kept as-is rather than eating the terminator,
    so a malformed token round-trips instead of silently losing a character.
    """
    if "\\" not in token:
        return token
    out: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        char = token[i]
        if char == "\\" and i + 1 < n:
            out.append(token[i + 1])
            i += 2
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _strip_comments(line: str, *, in_block: bool) -> tuple[str, bool]:
    """Remove ``//`` and ``/* */`` comments, honouring escapes and quotes."""
    out: list[str] = []
    i = 0
    n = len(line)
    quoted = False
    while i < n:
        char = line[i]
        if in_block:
            if char == "*" and i + 1 < n and line[i + 1] == "/":
                in_block = False
                i += 2
                continue
            i += 1
            continue
        if char == "\\" and i + 1 < n:
            out.append(line[i:i + 2])
            i += 2
            continue
        if char == '"':
            quoted = not quoted
            out.append(char)
            i += 1
            continue
        if not quoted and char == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                break
            if nxt == "*":
                in_block = True
                i += 2
                continue
        out.append(char)
        i += 1
    return "".join(out), in_block


def _continues(line: str) -> bool:
    """True when ``line`` ends in an unescaped backslash (a continuation)."""
    if not line.endswith("\\"):
        return False
    trailing = len(line) - len(line.rstrip("\\"))
    return trailing % 2 == 1


def logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(line_number, statement)`` with comments and continuations resolved.

    ``line_number`` is 1-based and points at the *first* physical line of the
    statement, which is what a diagnostic should cite.
    """
    buffer: list[str] = []
    start = 0
    in_block = False
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped, in_block = _strip_comments(raw, in_block=in_block)
        if _continues(stripped):
            piece = stripped[:-1]
            if not buffer:
                start = number
            buffer.append(piece.strip() if buffer else piece.rstrip())
            continue
        if buffer:
            buffer.append(stripped.strip())
            statement = " ".join(part for part in buffer if part)
            buffer = []
            if statement.strip():
                yield start, statement.strip()
            continue
        if stripped.strip():
            yield number, stripped.strip()
    if buffer:
        statement = " ".join(part for part in buffer if part).strip()
        if statement:
            yield start, statement


def tokenize(line: str) -> list[str]:
    """Split one logical line into tokens, treating ``\\x`` as a literal ``x``.

    Unescaped parentheses come back as their own ``"("``/``")"`` tokens; escaped
    ones stay inside the token they belong to.  Tokens are returned *still
    escaped* so a caller can tell ``\\(`` from ``(``; use :func:`unescape` on
    the pieces it keeps.
    """
    tokens: list[str] = []
    current: list[str] = []
    i = 0
    n = len(line)

    def flush() -> None:
        if current:
            tokens.append("".join(current))
            current.clear()

    while i < n:
        char = line[i]
        if char == "\\" and i + 1 < n:
            current.append(line[i:i + 2])
            i += 2
            continue
        if char == '"':
            j = i + 1
            while j < n and line[j] != '"':
                j += 2 if line[j] == "\\" else 1
            current.append(line[i:min(j + 1, n)])
            i = j + 1
            continue
        if char in "()":
            flush()
            tokens.append(char)
            i += 1
            continue
        if char.isspace():
            flush()
            i += 1
            continue
        current.append(char)
        i += 1
    flush()
    return tokens


# ── statement shapes ────────────────────────────────────────────────────────

_DIRECTIVE_KEYWORDS = frozenset({
    "options", "info", "statistics", "save", "shell", "check", "checklimit",
})


def _split_assignment(token: str) -> tuple[str, str] | None:
    """Split ``k=v`` at the first *unescaped* ``=``; ``None`` when there is none."""
    i = 0
    n = len(token)
    while i < n:
        if token[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if token[i] == "=":
            return token[:i], token[i + 1:]
        i += 1
    return None


def _needs_value(token: str) -> bool:
    """True for a dangling ``k=`` whose value is the next token."""
    split = _split_assignment(token)
    return split is not None and split[1] == ""


def _merge_assignments(tokens: Sequence[str]) -> list[str]:
    """Glue ``k = v`` and ``k= v`` back into single ``k=v`` tokens.

    Spectre allows whitespace around ``=``; the lexer splits on whitespace, so
    the pieces have to be rejoined before they can be read as parameters.
    """
    out: list[str] = []
    for token in tokens:
        if out and _needs_value(out[-1]):
            out[-1] = out[-1] + token
            continue
        split = _split_assignment(token)
        if (
            split is not None
            and split[0] == ""
            and out
            and _split_assignment(out[-1]) is None
        ):
            out[-1] = out[-1] + token
            continue
        out.append(token)
    return out


def _parse_params(tokens: Sequence[str], *, line: int) -> dict[str, str]:
    """Read ``k=v`` pairs, tolerating whitespace around the ``=``."""
    params: dict[str, str] = {}
    for token in _merge_assignments(tokens):
        split = _split_assignment(token)
        if split is None:
            # A bare word among parameters: a flag-style value. Keep it truthy
            # rather than discarding, so nothing about the statement is lost.
            params.setdefault(unescape(token), "")
            continue
        key, value = split
        if key == "":
            raise SpectreSyntaxError("stray '=' in parameter list", line=line)
        if value == "":
            raise SpectreSyntaxError(
                f"parameter {unescape(key)!r} has no value", line=line)
        params[unescape(key)] = unescape(value.strip('"'))
    return params


def _parse_instance(tokens: Sequence[str], *, line: int) -> Instance:
    try:
        close = tokens.index(")")
    except ValueError:
        raise SpectreSyntaxError("instance terminals are not closed", line=line) from None
    terminals = tuple(unescape(t) for t in tokens[2:close])
    rest = tokens[close + 1:]
    if not rest:
        raise SpectreSyntaxError("instance has no master", line=line)
    master = unescape(rest[0])
    if master in {"(", ")"}:
        raise SpectreSyntaxError("instance has no master", line=line)
    return Instance(
        name=unescape(tokens[0]),
        terminals=terminals,
        master=master,
        params=_parse_params(rest[1:], line=line),
        line=line,
    )


def parse_statement(text: str, *, line: int) -> Statement:
    """Classify one logical line."""
    tokens = tokenize(text)
    if not tokens:
        return Unknown(text=text, line=line)

    head = unescape(tokens[0])

    if head == "simulator":
        params = _parse_params(tokens[1:], line=line)
        return Language(lang=params.get("lang", ""), line=line)

    if head == "global":
        return Global(nodes=tuple(unescape(t) for t in tokens[1:]), line=line)

    if head in {"include", "ahdl_include"}:
        if len(tokens) < 2:
            raise SpectreSyntaxError(f"{head} has no path", line=line)
        params = _parse_params(tokens[2:], line=line)
        return Include(
            path=unescape(tokens[1]).strip('"'),
            section=params.get("section"),
            ahdl=head == "ahdl_include",
            line=line,
        )

    if len(tokens) >= 2 and tokens[1] == "(":
        return _parse_instance(tokens, line=line)

    if len(tokens) >= 2:
        keyword = unescape(tokens[1])
        if keyword in _DIRECTIVE_KEYWORDS:
            return Directive(
                name=head,
                keyword=keyword,
                params=_parse_params(tokens[2:], line=line),
                line=line,
            )

    return Unknown(text=text, line=line)


def parse_spectre_netlist(text: str, *, path: str | None = None) -> SpectreNetlist:
    """Read a flat Spectre netlist into a typed statement stream.

    Hierarchy is *not* elaborated: a ``subckt`` body comes back as
    :class:`Unknown` statements.  Cadence ``av_extracted`` exports are flat, and
    guessing at hierarchy would be worse than saying it is unsupported.
    """
    statements = [
        parse_statement(statement, line=line)
        for line, statement in logical_lines(text)
    ]
    return SpectreNetlist(statements=tuple(statements), path=path)


def read_spectre_netlist(path: str | Path) -> SpectreNetlist:
    """Parse a ``.scs`` file from disk."""
    resolved = Path(path)
    text = resolved.read_text(errors="replace")
    return parse_spectre_netlist(text, path=str(resolved))
