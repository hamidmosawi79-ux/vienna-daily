"""Stage 5.5 item 3: move_store moves fact data from work_dir to store_dir, dry run first."""

from pathlib import Path
from typing import Any

import pytest

from vienna_daily.content import daily_fact
from vienna_daily.content.store import StoreError
from vienna_daily.core import Config, ConfigError, build_paths
from vienna_daily.core.safe_files import sha256
from vienna_daily.devtools import move_store


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = tmp_path / "proj"
    config = Config(
        project_root=root,
        data_dir=root / "data",
        work_dir=root / "data" / "work",
        store_dir=root / "data" / "store",
        output_dir=root / "data" / "output",
        timezone="Europe/Vienna",
    )
    work = config.work_dir
    (work / "content" / "sub").mkdir(parents=True)
    (work / "content.db").write_bytes(b"db" * 100)
    (work / "content.db-wal").write_bytes(b"wal")
    (work / "content" / "2026-12-02_daily_fact.json").write_text("{}", encoding="utf-8")
    (work / "content" / "sub" / "x.json").write_text("[]", encoding="utf-8")
    (work / "clips.db").write_bytes(b"clips")  # rebuildable: stays in work
    monkeypatch.setattr(move_store, "load_config", lambda: config)
    return {"config": config, "root": root, "backups": tmp_path / "proj-backups"}


def test_plan_lists_only_fact_files(project: dict[str, Any]) -> None:
    paths = build_paths(project["config"], create=False)
    names = sorted(
        t.relative_to(paths.store_dir).as_posix() for _, t in move_store.plan_moves(paths)
    )
    assert names == [
        "content.db",
        "content.db-wal",
        "content/2026-12-02_daily_fact.json",
        "content/sub/x.json",
    ]


def test_dry_run_changes_nothing(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(p for p in project["root"].rglob("*"))
    assert move_store.main([]) == 0
    assert sorted(p for p in project["root"].rglob("*")) == before
    assert not project["backups"].exists()
    out = capsys.readouterr().out
    assert "would move" in out and "Dry run: nothing changed" in out


def test_apply_moves_with_backup(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    work = project["config"].work_dir
    store = project["config"].store_dir
    digest = sha256(work / "content.db")
    assert move_store.main(["--apply"]) == 0
    assert sha256(store / "content.db") == digest
    assert (store / "content" / "sub" / "x.json").read_text() == "[]"
    assert not (work / "content").exists()  # emptied folders removed
    assert not (work / "content.db").exists()
    assert (work / "clips.db").exists()
    backups = list(project["backups"].iterdir())
    assert len(backups) == 1
    assert (backups[0] / "data" / "work" / "content.db").read_bytes() == b"db" * 100
    out = capsys.readouterr().out
    assert "4 files moved and verified" in out and digest in out
    # Second run: nothing left to move.
    assert move_store.main(["--apply"]) == 0
    assert "Nothing to move" in capsys.readouterr().out


def test_apply_refuses_to_overwrite_the_store(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    store = project["config"].store_dir
    store.mkdir(parents=True)
    (store / "content.db").write_bytes(b"newer")
    assert move_store.main(["--apply", "--backup-root", str(project["backups"])]) == 1
    assert "already exists; nothing was changed" in capsys.readouterr().err
    assert (store / "content.db").read_bytes() == b"newer"


def test_config_error_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> Config:
        raise ConfigError("bad settings")

    monkeypatch.setattr(move_store, "load_config", broken)
    assert move_store.main([]) == 1
    assert "bad settings" in capsys.readouterr().err


def test_content_refuses_to_run_while_facts_are_in_work(tmp_path: Path) -> None:
    (tmp_path / "content.db").write_bytes(b"x")
    with pytest.raises(StoreError, match="old place"):
        daily_fact.check_old_location(tmp_path)
    daily_fact.check_old_location(tmp_path / "empty")  # nothing there: fine


def test_only_the_database_to_move(project: dict[str, Any]) -> None:
    """No content/ folder in work: only the database files move."""
    work = project["config"].work_dir
    for path in sorted((work / "content").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    (work / "content").rmdir()
    assert move_store.main(["--apply"]) == 0
    assert (project["config"].store_dir / "content.db").exists()


def test_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["move_store", "--help"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.move_store", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.move_store", run_name="__main__")
    assert exit_info.value.code == 0
