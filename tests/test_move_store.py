"""Stage 5.5 item 3: move_store moves fact data from work_dir to store_dir, dry run first."""

import runpy
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.content import daily_fact
from vienna_daily.content.store import StoreError
from vienna_daily.core import Config, ConfigError, build_paths
from vienna_daily.core.safe_files import sha256
from vienna_daily.devtools import move_store


def make_db(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE facts (date TEXT, status TEXT)")
        connection.execute("INSERT INTO facts VALUES ('2026-12-02', 'approved')")
    connection.close()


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
    make_db(work / "content.db")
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
    assert names == ["content.db", "content/2026-12-02_daily_fact.json", "content/sub/x.json"]


def test_dry_run_changes_nothing(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    before = sorted(project["root"].rglob("*"))
    assert move_store.main([]) == 0
    assert sorted(project["root"].rglob("*")) == before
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
    with sqlite3.connect(store / "content.db") as connection:
        assert connection.execute("SELECT status FROM facts").fetchall() == [("approved",)]
    connection.close()
    assert (store / "content" / "sub" / "x.json").read_text() == "[]"
    assert not (work / "content").exists()  # emptied folders removed
    assert not (work / "content.db").exists()
    assert (work / "clips.db").exists()
    backups = list(project["backups"].iterdir())
    assert len(backups) == 1
    assert sha256(backups[0] / "data" / "work" / "content.db") == digest
    out = capsys.readouterr().out
    assert "3 files moved and verified" in out and digest in out
    assert move_store.main(["--apply"]) == 0
    assert "Nothing to move" in capsys.readouterr().out
    assert move_store.main([]) == 0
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


@pytest.mark.parametrize("sidecar", move_store.SIDECARS)
def test_apply_refuses_an_open_or_unclean_database(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str], sidecar: str
) -> None:
    """Qodo #2: a -wal / -shm / -journal file means the database is open or was not closed."""
    (project["config"].work_dir / sidecar).write_bytes(b"x")
    assert move_store.main(["--apply"]) == 1
    assert "open or was not closed cleanly" in capsys.readouterr().err
    assert not project["backups"].exists()


def test_apply_refuses_a_database_held_by_another_process(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Qodo #2: a writer holding the database lock stops the move before anything changes."""
    db = project["config"].work_dir / "content.db"
    writer = sqlite3.connect(db, isolation_level=None)
    writer.execute("PRAGMA journal_mode=MEMORY")  # no -journal file: only the lock shows it
    writer.execute("BEGIN EXCLUSIVE")
    try:
        assert move_store.main(["--apply"]) == 1
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert "is in use or unreadable" in capsys.readouterr().err
    assert db.exists()
    assert not project["backups"].exists()


def test_an_empty_old_content_folder_is_removed_and_does_not_block(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Qodo #4: an empty data/work/content folder neither blocks the content CLI nor stays."""
    work = project["config"].work_dir
    assert move_store.main(["--apply"]) == 0
    (work / "content" / "sub").mkdir(parents=True)
    daily_fact.check_old_location(work)  # empty folders: no fact data, no refusal
    capsys.readouterr()
    assert move_store.main(["--apply"]) == 0
    assert not (work / "content").exists()
    assert "Nothing to move" in capsys.readouterr().out


def test_an_os_error_is_reported(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("drive gone")

    monkeypatch.setattr(move_store, "move_verified", broken)
    assert move_store.main(["--apply"]) == 1
    assert "drive gone" in capsys.readouterr().err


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
    (tmp_path / "content.db").unlink()
    (tmp_path / "content").mkdir()
    (tmp_path / "content" / "f.json").write_text("{}")
    with pytest.raises(StoreError, match="old place"):
        daily_fact.check_old_location(tmp_path)
    daily_fact.check_old_location(tmp_path / "empty")  # nothing there: fine


def test_only_the_database_to_move(project: dict[str, Any]) -> None:
    """No content/ folder in work: only the database moves."""
    work = project["config"].work_dir
    for path in sorted((work / "content").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    (work / "content").rmdir()
    assert move_store.main(["--apply"]) == 0
    assert (project["config"].store_dir / "content.db").exists()


def test_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["move_store", "--help"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.move_store", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.move_store", run_name="__main__")
    assert exit_info.value.code == 0


def test_only_content_files_to_move(project: dict[str, Any]) -> None:
    """No content.db in work: only the content/ files move."""
    (project["config"].work_dir / "content.db").unlink()
    assert move_store.main(["--apply"]) == 0
    assert (project["config"].store_dir / "content" / "sub" / "x.json").exists()
    assert not (project["config"].store_dir / "content.db").exists()
