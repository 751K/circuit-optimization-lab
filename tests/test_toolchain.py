from circuitopt import toolchain


def _executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return str(path)


def test_explicit_pdk_root_has_priority(tmp_path, monkeypatch):
    configured = tmp_path / "custom-pdk"
    monkeypatch.setenv("PDK_ROOT", str(configured))
    assert toolchain.pdk_root() == str(configured)


def test_active_venv_pdk_is_discovered(tmp_path, monkeypatch):
    monkeypatch.delenv("PDK_ROOT", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    (tmp_path / "pdk").mkdir()
    assert toolchain.pdk_root() == str(tmp_path / "pdk")


def test_ngspice_resolution_order(tmp_path, monkeypatch):
    explicit = _executable(tmp_path / "explicit" / "ngspice")
    local = _executable(tmp_path / "venv" / "ngspice" / "bin" / "ngspice")
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "venv"))
    monkeypatch.setenv("NGSPICE_BIN", explicit)
    assert toolchain.ngspice_binary() == explicit
    monkeypatch.delenv("NGSPICE_BIN")
    assert toolchain.ngspice_binary() == local


def test_gpdk045_model_dir_memo_follows_environment_and_disk(tmp_path, monkeypatch):
    monkeypatch.delenv("GPDK045_MODEL_DIR", raising=False)
    first, second = tmp_path / "a", tmp_path / "b"
    for root in (first, second):
        spectre = root / "gpdk045_v_6_0" / "models" / "spectre"
        spectre.mkdir(parents=True)
        (spectre / "gpdk045_mos.scs").write_text("")
    monkeypatch.setenv("GPDK045_PDK_ROOT", str(first))
    found = toolchain.gpdk045_model_dir()
    assert found == str(first / "gpdk045_v_6_0" / "models" / "spectre")
    assert toolchain.gpdk045_model_dir() == found          # memoized hit
    monkeypatch.setenv("GPDK045_PDK_ROOT", str(second))    # new context, new answer
    assert toolchain.gpdk045_model_dir().startswith(str(second))
    monkeypatch.setenv("GPDK045_PDK_ROOT", str(first))
    (first / "gpdk045_v_6_0" / "models" / "spectre" / "gpdk045_mos.scs").unlink()
    assert toolchain.gpdk045_model_dir() == str(first)     # stale memo is re-resolved
