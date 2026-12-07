"""devtools.backup_db: verified, read-only database backups to paths.backup_dir."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from vienna_daily.core.config import ConfigError
from vienna_daily.core.migrations import MigrationError, backup_database, table_checksums
from vienna_daily.core.safe_files import SUMS_FILE, sha256
from vienna_daily.devtools import backup_db
from vienna_daily.devtools.restore_db import restore

NOW = datetime(2026, 12, 7, 9, 0, 0)


def make_db(path: Path, rows: int = 3, journal: str = "delete") -> Path:
    """The project's databases use SQLite's default rollback journal ("delete")."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA journal_mode={journal}")
    conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, text TEXT)")
    conn.executemany("INSERT INTO facts (text) VALUES (?)", [(f"f{i}",) for i in range(rows)])
    conn.commit()
    conn.close()
    return path


def checksums(path: Path) -> dict[str, tuple[int, str]]:
    conn = sqlite3.connect(path)
    try:
        return table_checksums(conn)
    finally:
        conn.close()


def test_a_backup_is_verified_restorable_and_leaves_the_source_alone(tmp_path: Path) -> None:
    source = make_db(tmp_path / "store" / "content.db")
    before = sha256(source)
    saved = backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)
    assert saved.backup == tmp_path / "backups" / "db-content-20261207-090000" / "content.db"
    assert saved.checksums["facts"][0] == 3
    assert (saved.backup.parent / SUMS_FILE).read_text().startswith(sha256(saved.backup))
    assert sha256(source) == before
    restored = restore(saved.backup, tmp_path / "new" / "content.db", compare=source)
    assert restored.differs == []
    assert checksums(restored.path) == checksums(source)


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_a_write_during_the_backup_never_mixes_into_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str
) -> None:
    """The whole backup reads one snapshot: a concurrent commit either waits (rollback journal)
    or lands after the snapshot (WAL); the file and the printed checksums agree."""
    source = make_db(tmp_path / "content.db", journal=journal)
    real = backup_database
    outcome: list[str] = []

    def write_then_backup(conn: sqlite3.Connection, *args: object) -> Path:
        writer = sqlite3.connect(source, timeout=0)
        try:
            writer.execute("INSERT INTO facts (text) VALUES ('late')")
            writer.commit()
            outcome.append("committed")
        except sqlite3.OperationalError:  # the backup's read lock: the writer must wait
            outcome.append("waits")
        finally:
            writer.close()
        return real(conn, *args)  # type: ignore[arg-type]  # reason: passes the real args through

    monkeypatch.setattr("vienna_daily.devtools.backup_db.backup_database", write_then_backup)
    saved = backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)
    assert outcome == (["waits"] if journal == "delete" else ["committed"])
    assert checksums(saved.backup) == saved.checksums
    assert saved.checksums["facts"][0] == 3  # the snapshot from before the write
    sidecars = {p.name for p in tmp_path.iterdir()} - {"content.db", "backups"}
    assert sidecars <= ({"content.db-wal", "content.db-shm"} if journal == "wal" else set())


def test_a_second_backup_in_the_same_second_is_refused(tmp_path: Path) -> None:
    source = make_db(tmp_path / "content.db")
    backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)
    with pytest.raises(backup_db.BackupError, match="already exists"):
        backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)


def test_a_damaged_database_is_not_backed_up(tmp_path: Path) -> None:
    broken = tmp_path / "content.db"
    broken.write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        backup_db.backup_one(broken, tmp_path / "backups", lambda: NOW)
    assert not (tmp_path / "backups").exists()


def test_a_copy_that_fails_its_checks_is_reported_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_db(tmp_path / "content.db")

    def fails(*args: object) -> Path:
        cause = ValueError("the backup copy fails its integrity check")
        raise MigrationError("Backup before migrating failed (...)") from cause

    monkeypatch.setattr("vienna_daily.devtools.backup_db.backup_database", fails)
    with pytest.raises(backup_db.BackupError, match=r"^content.db: the backup copy fails its"):
        backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)


def test_main_backs_up_every_database_that_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, work = tmp_path / "data" / "store", tmp_path / "data" / "work"
    make_db(store / "content.db")
    make_db(work / "clips.db", rows=5)
    monkeypatch.setattr(backup_db, "load_config", lambda: Config(tmp_path))
    monkeypatch.setattr(backup_db, "build_paths", lambda config, create: Paths(store, work))
    real = backup_db.backup_one  # a fixed clock: both runs in the "same second" on any runner
    monkeypatch.setattr(
        backup_db, "backup_one", lambda path, folder: real(path, folder, lambda: NOW)
    )
    assert backup_db.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("BACKED UP (verified, SHA256SUMS next to it)") == 2
    assert "publish.db: not present" in out and "facts: 5 rows" in out
    assert len(list((tmp_path / "backups").glob("db-*"))) == 2
    assert backup_db.main([]) == 1  # same second: both refused, nothing overwritten
    assert "already exists" in capsys.readouterr().err


def test_main_refuses_missing_data_folders_or_no_database_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, work = tmp_path / "data" / "store", tmp_path / "data" / "work"
    monkeypatch.setattr(backup_db, "load_config", lambda: Config(tmp_path))
    monkeypatch.setattr(backup_db, "build_paths", lambda config, create: Paths(store, work))
    assert backup_db.main([]) == 1  # e.g. a drive that is not there
    assert "data folder not found" in capsys.readouterr().err
    store.mkdir(parents=True)
    work.mkdir(parents=True)
    assert backup_db.main([]) == 1
    assert "no database was found, so nothing was backed up" in capsys.readouterr().err


def test_main_needs_a_backup_folder_and_a_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(backup_db, "load_config", lambda: Config(None))
    assert backup_db.main([]) == 1
    assert "no paths.backup_dir" in capsys.readouterr().err

    def broken() -> Config:
        raise ConfigError("settings.yaml is broken")

    monkeypatch.setattr(backup_db, "load_config", broken)
    assert backup_db.main([]) == 1
    assert "settings.yaml is broken" in capsys.readouterr().err


class Config:
    def __init__(self, root: Path | None) -> None:
        self.backup_dir = None if root is None else root / "backups"


class Paths:
    def __init__(self, store_dir: Path, work_dir: Path) -> None:
        self.store_dir, self.work_dir = store_dir, work_dir
