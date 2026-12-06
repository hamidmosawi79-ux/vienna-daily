"""devtools.backup_db: verified, read-only database backups to paths.backup_dir."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from vienna_daily.core.config import ConfigError
from vienna_daily.core.migrations import table_checksums
from vienna_daily.core.safe_files import SUMS_FILE, sha256
from vienna_daily.devtools import backup_db
from vienna_daily.devtools.restore_db import restore

NOW = datetime(2026, 12, 7, 9, 0, 0)


def make_db(path: Path, rows: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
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


def test_a_failed_integrity_check_stops_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_db(tmp_path / "content.db")

    class Conn:
        def __init__(self, real: sqlite3.Connection) -> None:
            self.real = real

        def execute(self, sql: str) -> sqlite3.Cursor:
            return self.real.execute("SELECT 'bad'" if "integrity" in sql else sql)

        def close(self) -> None:
            self.real.close()

    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: Conn(real_connect(*a, **k)))
    with pytest.raises(backup_db.BackupError, match="fails its integrity check"):
        backup_db.backup_one(source, tmp_path / "backups", lambda: NOW)


def test_main_backs_up_every_database_that_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, work = tmp_path / "data" / "store", tmp_path / "data" / "work"
    make_db(store / "content.db")
    make_db(work / "clips.db", rows=5)
    monkeypatch.setattr(backup_db, "load_config", lambda: Config(tmp_path))
    monkeypatch.setattr(backup_db, "build_paths", lambda config, create: Paths(store, work))
    assert backup_db.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("BACKED UP (verified, SHA256SUMS next to it)") == 2
    assert "publish.db: not present" in out and "facts: 5 rows" in out
    assert len(list((tmp_path / "backups").glob("db-*"))) == 2
    assert backup_db.main([]) == 1  # same second: both refused, nothing overwritten
    assert "already exists" in capsys.readouterr().err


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
