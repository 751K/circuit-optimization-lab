"""Persistent SPICE AST cache semantics."""
from __future__ import annotations

from circuitopt.spice.cache import load_cached_spice_library
from circuitopt.spice.parser import parse_spice_library_text


def test_spice_ast_cache_reuses_and_invalidates_by_content(tmp_path, monkeypatch):
    source = tmp_path / "model.l"
    source.write_text(".lib tt\n.param a=1\n.endl tt\n", encoding="ascii")
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CIRCUITOPT_SPICE_CACHE_DIR", str(cache_dir))

    calls = []

    def parser(text, *, path):
        calls.append((text, path))
        return parse_spice_library_text(text, path=path)

    first = load_cached_spice_library(source, parser, parser_id="test-v1")
    second = load_cached_spice_library(source, parser, parser_id="test-v1")
    assert first.sections.keys() == second.sections.keys()
    assert len(calls) == 1
    assert list(cache_dir.glob("*.pickle"))

    source.write_text(".lib tt\n.param a=2\n.endl tt\n", encoding="ascii")
    third = load_cached_spice_library(source, parser, parser_id="test-v1")
    assert len(calls) == 2
    assert third.sections["tt"].statements[0].parameters[0].expression == "2"


def test_spice_ast_cache_can_be_disabled(tmp_path, monkeypatch):
    source = tmp_path / "model.l"
    source.write_text(".lib tt\n.param a=1\n.endl tt\n", encoding="ascii")
    monkeypatch.setenv("CIRCUITOPT_SPICE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIRCUITOPT_SPICE_CACHE", "0")
    calls = []

    def parser(text, *, path):
        calls.append(path)
        return parse_spice_library_text(text, path=path)

    load_cached_spice_library(source, parser, parser_id="test-v1")
    load_cached_spice_library(source, parser, parser_id="test-v1")
    assert len(calls) == 2
    assert not (tmp_path / "cache").exists()
