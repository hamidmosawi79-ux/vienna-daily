"""The local check-toml pre-commit hook (replaces the upstream launcher blocked by Smart App
Control)."""

import runpy
import sys
from pathlib import Path

import pytest

from vienna_daily.devtools import check_toml


def test_valid_and_invalid_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.toml"
    good.write_text('[a]\nb = "c"\n', encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text("[a\nb = ", encoding="utf-8")
    assert check_toml.main([str(good)]) == 0
    assert check_toml.main([str(good), str(bad), str(tmp_path / "missing.toml")]) == 1
    err = capsys.readouterr().err
    assert "bad.toml" in err and "missing.toml" in err


def test_the_project_files_parse() -> None:
    root = Path(__file__).resolve().parents[1]
    assert check_toml.main([str(path) for path in root.glob("*.toml")]) == 0


def test_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["check_toml"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.check_toml", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.check_toml", run_name="__main__")
    assert exit_info.value.code == 0
