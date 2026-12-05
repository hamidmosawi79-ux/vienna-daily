"""Stage 5.5 item 4: migrate_db dry run (copies only) and --apply (backup first)."""

import runpy
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core import Config, ConfigError
from vienna_daily.core.migrations import MigrationError
from vienna_daily.core.safe_files import sha256
from vienna_daily.devtools import migrate_db
from vienna_daily.ingest.index import DATABASE as CLIPS_DB


def legacy_db(path: Path, database: Any, rows: list[str]) -> None:
    """A pre-migration database (user_version 0) with the version-1 tables and some rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(database.migrations[0].sql)
    for sql in rows:
        conn.execute(sql)
    conn.commit()
    conn.close()


FACT = (
    "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
    " VALUES ('2026-12-02', 't', 'Fact.', 'فکت', '[]', 'approved', 'now')"
)
CLIP = (
    "INSERT INTO clips (path, name, size, mtime_ns, fingerprint, status, indexed_at)"
    " VALUES ('p', 'a.mp4', 1, 2, 'fp', 'ok', 'now')"
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    root = tmp_path / "proj"
    config = Config(
        project_root=root,
        data_dir=root / "data",
        work_dir=root / "data" / "work",
        store_dir=root / "data" / "store",
        output_dir=root / "data" / "output",
        timezone="Europe/Vienna",
        backup_dir=tmp_path / "backups",
    )
    legacy_db(config.store_dir / "content.db", CONTENT_DB, [FACT])
    legacy_db(config.work_dir / "clips.db", CLIPS_DB, [CLIP])
    monkeypatch.setattr(migrate_db, "load_config", lambda: config)
    return config


def versions(config: Config) -> list[int]:
    result = []
    for path in (config.store_dir / "content.db", config.work_dir / "clips.db"):
        conn = sqlite3.connect(path)
        result.append(conn.execute("PRAGMA user_version").fetchone()[0])
        conn.close()
    return result


def test_dry_run_migrates_copies_only(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    files = (project.store_dir / "content.db", project.work_dir / "clips.db")
    before = [sha256(f) for f in files]
    assert migrate_db.main([]) == 0
    assert [sha256(f) for f in files] == before
    assert versions(project) == [0, 0]
    assert not project.backup_dir or not project.backup_dir.exists()
    out = capsys.readouterr().out
    assert f"schema version 0 -> {CONTENT_DB.latest}" in out
    assert f"schema version 0 -> {CLIPS_DB.latest}" in out
    assert "facts: 1 rows" in out and "clips: 1 rows" in out
    assert out.count("data: UNCHANGED") == 2
    assert "the real databases were not changed" in out


def test_apply_migrates_with_a_backup(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    assert migrate_db.main(["--apply"]) == 0
    assert versions(project) == [CONTENT_DB.latest, CLIPS_DB.latest]
    assert project.backup_dir is not None
    assert sorted(p.name.split("-v")[0] for p in project.backup_dir.iterdir()) == [
        "clips",
        "content",
    ]
    out = capsys.readouterr().out
    assert out.count("APPLIED") == 2 and out.count("data: UNCHANGED") == 2
    assert migrate_db.main(["--apply"]) == 0  # already at the latest version: no new backup
    assert len(list(project.backup_dir.iterdir())) == 2


def test_missing_databases_are_reported(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    (project.work_dir / "clips.db").unlink()
    assert migrate_db.main([]) == 0
    assert "clips.db: not present" in capsys.readouterr().out


def test_an_unknown_schema_fails(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    conn = sqlite3.connect(project.work_dir / "clips.db")
    conn.execute("ALTER TABLE clips ADD COLUMN surprise TEXT")
    conn.commit()
    conn.close()
    assert migrate_db.main(["--apply"]) == 1
    assert "not the version-1 baseline" in capsys.readouterr().err
    assert versions(project) == [CONTENT_DB.latest, 0]  # content migrated, clips refused


def test_changed_data_fails(
    project: Config, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = getattr(migrate_db, "table_checksums")  # noqa: B009 - re-exported name, not public
    calls = {"n": 0}

    def drift(*args: Any) -> Any:
        calls["n"] += 1
        sums = real(*args)
        return {**sums, "facts": (99, "x")} if calls["n"] == 2 else sums

    monkeypatch.setattr(migrate_db, "table_checksums", drift)
    assert migrate_db.main([]) == 1
    assert "CHANGED" in capsys.readouterr().out


def test_a_corrupt_database_is_refused(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    (project.work_dir / "clips.db").write_bytes(b"not a database at all" * 100)
    assert migrate_db.main([]) == 1
    assert "clips.db" in capsys.readouterr().err


def test_integrity_failure_is_refused(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "x.db")

    class Bad:
        def execute(self, sql: str) -> Any:
            return conn.execute("SELECT 'bad'")

    with pytest.raises(MigrationError, match="integrity check"):
        bad = cast("sqlite3.Connection", Bad())  # only execute() is used before the check
        migrate_db._run(bad, tmp_path / "x.db", CLIPS_DB, tmp_path, datetime.now)
    conn.close()


def test_original_changing_during_the_dry_run_is_an_error(
    project: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sums = iter(["a", "b"])
    monkeypatch.setattr(migrate_db, "sha256", lambda path: next(sums))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(MigrationError, match="changed during the dry run"):
        migrate_db.dry_run(project.work_dir / "clips.db", CLIPS_DB, scratch)


def test_apply_needs_a_backup_folder(
    project: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace

    monkeypatch.setattr(migrate_db, "load_config", lambda: replace(project, backup_dir=None))
    assert migrate_db.main(["--apply"]) == 1
    assert "no paths.backup_dir" in capsys.readouterr().err


def test_config_error_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> Config:
        raise ConfigError("bad settings")

    monkeypatch.setattr(migrate_db, "load_config", broken)
    assert migrate_db.main([]) == 1
    assert "bad settings" in capsys.readouterr().err


def test_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["migrate_db", "--help"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.migrate_db", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.migrate_db", run_name="__main__")
    assert exit_info.value.code == 0


def test_a_wal_commit_during_the_dry_run_is_detected(
    project: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Qodo #5: a commit that lands in the -wal file leaves the main file's hash unchanged;
    the database content is compared too."""
    path = project.work_dir / "clips.db"
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode = WAL")
    writer.execute("PRAGMA wal_autocheckpoint = 0")
    real_run = migrate_db._run

    def run_and_write(*args: Any) -> Any:
        result = real_run(*args)
        writer.execute("UPDATE clips SET status = 'missing'")
        writer.commit()  # into the -wal file only (no checkpoint)
        return result

    monkeypatch.setattr(migrate_db, "_run", run_and_write)
    file_hash = sha256(path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    try:
        with pytest.raises(MigrationError, match="changed during the dry run"):
            migrate_db.dry_run(path, CLIPS_DB, scratch)
        assert sha256(path) == file_hash  # the main file alone would not have shown it
    finally:
        writer.close()
