"""Reading flat Spectre circuit netlists, escapes and all."""
from __future__ import annotations

import pytest

from circuitopt.spice.spectre_netlist import (
    Directive,
    Global,
    Include,
    Instance,
    Language,
    SpectreSyntaxError,
    Unknown,
    logical_lines,
    parse_spectre_netlist,
    parse_statement,
    tokenize,
    unescape,
)


def test_unescape_strips_backslashes_from_layout_net_names():
    assert unescape(r"CONFIG\(1\)") == "CONFIG(1)"
    assert unescape(r"I11\|I214\|D3\(5\)") == "I11|I214|D3(5)"
    assert unescape(r"\4\:I11\|I0\|net32") == "4:I11|I0|net32"
    assert unescape("plain_net") == "plain_net"


def test_unescape_keeps_a_dangling_backslash_rather_than_eating_the_terminator():
    assert unescape("odd\\") == "odd\\"


def test_tokenize_keeps_escaped_parens_inside_the_name():
    # The whole point: an escaped ')' must not close the terminal list.
    tokens = tokenize(r"c1 (CONFIG\(1\) CONFIG\(0\)) capacitor c=4.95068e-15")
    assert tokens == [
        "c1", "(", r"CONFIG\(1\)", r"CONFIG\(0\)", ")",
        "capacitor", "c=4.95068e-15",
    ]


def test_tokenize_treats_a_quoted_path_as_one_token():
    tokens = tokenize('include "/pdk/a b/toplevel.scs" section=tt_lib')
    assert tokens == ["include", '"/pdk/a b/toplevel.scs"', "section=tt_lib"]


def test_logical_lines_joins_continuations_and_reports_the_first_line():
    text = (
        "// header\n"
        "c23 (\\4\\:I11\\|I0\\|net32 I11\\|I0\\|I8\\|net28) capacitor \\\n"
        "        c=5.44149e-17\n"
        "c24 (a b) capacitor c=1e-15\n"
    )
    lines = list(logical_lines(text))
    assert [n for n, _ in lines] == [2, 4]
    assert lines[0][1].endswith("capacitor c=5.44149e-17")


def test_logical_lines_drops_line_and_block_comments():
    text = "a (n1 n2) capacitor c=1e-15 // trailing\n/* gone\nalso gone */\nb (n2 0) resistor r=5\n"
    assert [t for _, t in logical_lines(text)] == [
        "a (n1 n2) capacitor c=1e-15",
        "b (n2 0) resistor r=5",
    ]


def test_a_comment_marker_inside_a_quoted_path_survives():
    statement = parse_statement('include "/pdk//odd/toplevel.scs"', line=1)
    assert isinstance(statement, Include)
    assert statement.path == "/pdk//odd/toplevel.scs"


def test_parse_instance_unescapes_name_terminals_and_master():
    statement = parse_statement(
        r"I10\|I0\(0\)\|M1 (VDDE \9\:I10\|net1\(12\) EVTFLAG VDDE) pch_hvt l=6e-08 w=6e-07 nf=1",
        line=7,
    )
    assert isinstance(statement, Instance)
    assert statement.name == "I10|I0(0)|M1"
    assert statement.terminals == ("VDDE", "9:I10|net1(12)", "EVTFLAG", "VDDE")
    assert statement.master == "pch_hvt"
    assert statement.params == {"l": "6e-08", "w": "6e-07", "nf": "1"}
    assert statement.line == 7


def test_parse_directives_globals_and_language():
    assert parse_statement("simulator lang=spectre", line=1) == Language(lang="spectre", line=1)
    assert parse_statement("global 0 vdd!", line=2) == Global(nodes=("0", "vdd!"), line=2)

    include = parse_statement('include "/pdk/toplevel.scs" section=tt_lib', line=3)
    assert include == Include(path="/pdk/toplevel.scs", section="tt_lib", ahdl=False, line=3)

    options = parse_statement("simulatorOptions options reltol=1e-3 temp=27", line=4)
    assert isinstance(options, Directive)
    assert options.name == "simulatorOptions"
    assert options.keyword == "options"
    assert options.params == {"reltol": "1e-3", "temp": "27"}


def test_parameters_may_be_spaced_around_the_equals_sign():
    statement = parse_statement("r1 (a b) resistor r = 189.924 w= 1.73e-07", line=1)
    assert isinstance(statement, Instance)
    assert statement.params == {"r": "189.924", "w": "1.73e-07"}


def test_an_unrecognised_statement_is_kept_not_dropped():
    statement = parse_statement("something entirely unexpected here", line=9)
    assert isinstance(statement, Unknown)
    assert statement.text == "something entirely unexpected here"


def test_unterminated_terminal_list_is_an_error_citing_the_line():
    with pytest.raises(SpectreSyntaxError, match="line 12: instance terminals are not closed"):
        parse_statement("m1 (a b c d nch_hvt l=6e-08", line=12)


def test_instance_without_a_master_is_an_error():
    with pytest.raises(SpectreSyntaxError, match="instance has no master"):
        parse_statement("m1 (a b c d)", line=3)


def test_netlist_inventory_counts_masters_and_collects_nodes():
    text = (
        "simulator lang=spectre\n"
        "global 0\n"
        "c1 (a b) capacitor c=1e-15\n"
        "c2 (b 0) capacitor c=2e-15\n"
        "m1 (d g s 0) nch_hvt l=6e-08 w=1e-06\n"
    )
    netlist = parse_spectre_netlist(text, path="x.scs")
    assert netlist.masters() == {"capacitor": 2, "nch_hvt": 1}
    assert netlist.nodes() == ("a", "b", "0", "d", "g", "s")
    assert netlist.global_nodes == ("0",)
    assert netlist.unknowns == ()
    assert netlist.path == "x.scs"
