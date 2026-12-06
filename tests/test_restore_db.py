"""Item 4 (lead's condition 2): restore a migration backup to a copy and verify it."""

import runpy
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pytest

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core.migrations import migrate, table_checksums
from vienna_daily.core.safe_files import SafeFilesError, sha256
from vienna_daily.devtools import restore_db

CLOCK = lambda: datetime(2026, 12, 2, 16, 0, 0)  # noqa: E731 - a fixed clock for names
FACT = (
    "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
    " VALUES ('2026-12-01', 't', 'Approved fact.', 'فکت', '[]', 'approved', 'now')"
)


@pytest.fixture
def migrated(tmp_path: Path) -> tuple[Path, Path]:
    """(the migration's backup file, a copy of the database before the migration)."""
    db = tmp_path / "live" / "content.db"
    db.parent.mkdir()
    conn = sqlite3.connect(db)
    conn.executescript(CONTENT_DB.migrations[0].sql)  # pre-migration: user_version 0
    conn.execute(FACT)
    conn.commit()
    conn.close()
    before = tmp_path / "before.db"
    shutil.copyfile(db, before)
    conn = sqlite3.connect(db)
    report = migrate(conn, CONTENT_DB, tmp_path / "backups", CLOCK, explicit=True)
    conn.close()
    assert report.backup is not None
    return report.backup, before


def test_restore_drill_matches_the_state_before_migrating(
    migrated: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backup, before = migrated
    dest = tmp_path / "restore" / "content.db"
    assert restore_db.main([str(backup), str(dest), "--compare", str(before)]) == 0
    out = capsys.readouterr().out
    assert "schema version 0, integrity ok" in out and "facts: 1 rows" in out
    assert "identical to" in out
    conn = sqlite3.connect(dest)
    assert conn.execute("SELECT english, status FROM facts").fetchall() == [
        ("Approved fact.", "approved")
    ]
    conn.close()
    ref = sqlite3.connect(before)
    restored = sqlite3.connect(dest)
    assert table_checksums(restored) == table_checksums(ref)
    ref.close()
    restored.close()


def test_a_difference_from_the_reference_fails(
    migrated: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backup, before = migrated
    conn = sqlite3.connect(before)
    conn.execute("UPDATE facts SET english = 'edited'")
    conn.commit()
    conn.close()
    assert restore_db.main([str(backup), str(tmp_path / "r.db"), "--compare", str(before)]) == 1
    assert "DIFFERS from" in capsys.readouterr().out


def test_an_extra_table_in_the_reference_differs(
    migrated: tuple[Path, Path], tmp_path: Path
) -> None:
    backup, before = migrated
    conn = sqlite3.connect(before)
    conn.execute("CREATE TABLE extra (a)")
    conn.commit()
    conn.close()
    assert restore_db.restore(backup, tmp_path / "r.db", before).differs == ["extra"]


def test_without_compare_it_only_verifies(
    migrated: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert restore_db.main([str(migrated[0]), str(tmp_path / "r.db")]) == 0
    assert "identical" not in capsys.readouterr().out


@pytest.mark.parametrize("existing", ["r.db", "r.db-wal", "r.db-journal"])
def test_nothing_is_ever_overwritten(
    migrated: tuple[Path, Path], tmp_path: Path, existing: str
) -> None:
    (tmp_path / existing).write_bytes(b"keep me")
    with pytest.raises(restore_db.RestoreError, match="already exists; nothing was touched"):
        restore_db.restore(migrated[0], tmp_path / "r.db")
    assert (tmp_path / existing).read_bytes() == b"keep me"


def test_a_damaged_backup_is_refused(migrated: tuple[Path, Path], tmp_path: Path) -> None:
    backup = migrated[0]
    backup.write_bytes(backup.read_bytes()[:-1] + b"X")
    with pytest.raises(restore_db.RestoreError, match="damaged backup"):
        restore_db.restore(backup, tmp_path / "r.db")
    assert not (tmp_path / "r.db").exists()


def test_a_backup_needs_its_checksum_file(migrated: tuple[Path, Path], tmp_path: Path) -> None:
    backup = migrated[0]
    sums = backup.parent / "SHA256SUMS"
    sums.write_text("abc  other.db\n", encoding="utf-8")
    with pytest.raises(restore_db.RestoreError, match=r"does not list content.db"):
        restore_db.restore(backup, tmp_path / "r.db")
    sums.unlink()
    with pytest.raises(restore_db.RestoreError, match="not a verified backup"):
        restore_db.restore(backup, tmp_path / "r.db")


def test_a_crlf_checksum_file_still_verifies(migrated: tuple[Path, Path]) -> None:
    # Older backups may have CRLF line ends in SHA256SUMS; the digest must still match.
    backup = migrated[0]
    sums = backup.parent / "SHA256SUMS"
    sums.write_bytes(sums.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert b"\r\n" in sums.read_bytes()
    assert restore_db.expected_sum(backup) == sha256(backup)


def test_missing_inputs_are_refused(migrated: tuple[Path, Path], tmp_path: Path) -> None:
    with pytest.raises(restore_db.RestoreError, match="does not exist"):
        restore_db.restore(tmp_path / "nope.db", tmp_path / "r.db")
    with pytest.raises(restore_db.RestoreError, match="--compare"):
        restore_db.restore(migrated[0], tmp_path / "r.db", tmp_path / "nope.db")


def test_a_copy_error_is_reported(
    migrated: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise SafeFilesError("copy does not match")

    monkeypatch.setattr(restore_db, "copy_exclusive", fail)
    with pytest.raises(restore_db.RestoreError, match="copy does not match"):
        restore_db.restore(migrated[0], tmp_path / "r.db")


def test_a_corrupt_restore_fails_its_integrity_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    good = tmp_path / "x.db"
    sqlite3.connect(good).close()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: _Corrupt())
    with pytest.raises(restore_db.RestoreError, match="fails its integrity check"):
        restore_db.state(good)


class _Corrupt:
    def execute(self, sql: str) -> "_Corrupt":
        return self

    def fetchone(self) -> tuple[str]:
        return ("*** corrupt",)

    def close(self) -> None:
        pass


def test_errors_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert restore_db.main([str(tmp_path / "nope.db"), str(tmp_path / "r.db")]) == 1
    assert "error: Backup" in capsys.readouterr().err


def test_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["restore_db", "--help"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.restore_db", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.restore_db", run_name="__main__")
    assert exit_info.value.code == 0
