"""Stage 5.5 item 4: numbered SQL migrations, adoption of pre-migration databases, backups."""

import sqlite3
import sys
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core import migrations
from vienna_daily.core.migrations import (
    SUMS_FILE,
    Database,
    Migration,
    MigrationError,
    MigrationNeededError,
    backup_database,
    check_data_unchanged,
    describe,
    expected_signature,
    load_migrations,
    migrate,
    read_only_uri,
    schema_signature,
    split_statements,
    table_checksums,
    table_columns,
    user_tables,
)
from vienna_daily.core.safe_files import sha256
from vienna_daily.ingest.index import DATABASE as CLIPS_DB

CLOCK = lambda: datetime(2026, 12, 2, 16, 0, 0)  # noqa: E731

V1 = Migration(
    1, "0001_baseline.sql", "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT NOT NULL DEFAULT '');"
)
V2 = Migration(2, "0002_add_b.sql", "ALTER TABLE t ADD COLUMN b TEXT NOT NULL DEFAULT 'x';")
TOY = Database("toy.db", (V1, V2), legacy_columns={"t": (("a", "TEXT NOT NULL DEFAULT ''"),)})


def connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path)


def version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


# ---------------------------------------------------------------------------- loading


def test_real_migrations_load_numbered_from_one() -> None:
    for database in (CONTENT_DB, CLIPS_DB):
        assert [m.version for m in database.migrations] == list(range(1, database.latest + 1))
        assert database.migrations[0].name == "0001_baseline.sql"


def test_migration_numbers_must_have_no_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "fakepkg"
    (package / "migrations").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "migrations" / "0001_a.sql").write_text("SELECT 1;")
    (package / "migrations" / "0003_c.sql").write_text("SELECT 1;")
    (package / "migrations" / "notes.txt").write_text("ignored")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(MigrationError, match=r"numbered 1\.\.n, got \[1, 3\]"):
        load_migrations("fakepkg")
    monkeypatch.delitem(sys.modules, "fakepkg", raising=False)


# ----------------------------------------------------------------------------- migrate


def test_a_new_database_gets_every_migration_without_a_backup(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    report = migrate(conn, TOY, None, CLOCK)
    assert (report.from_version, report.to_version, report.backup, report.adopted) == (
        0,
        2,
        None,
        False,
    )
    assert version(conn) == 2
    assert schema_signature(conn) == expected_signature(TOY, 2)
    assert migrate(conn, TOY, None, CLOCK).backup is None  # up to date: nothing to do
    conn.close()


def test_v1_database_is_migrated_to_latest_without_data_loss(tmp_path: Path) -> None:
    """The item-4 acceptance test: a version-1 fixture reaches the latest version, every row
    unchanged, after a verified backup."""
    conn = connect(tmp_path / "toy.db")
    conn.executescript(V1.sql + "PRAGMA user_version = 1;")
    conn.executemany("INSERT INTO t (a) VALUES (?)", [("one",), ("two",), ("دو",)])
    conn.commit()
    columns = table_columns(conn)
    before = table_checksums(conn, columns)
    report = migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert (report.from_version, report.to_version) == (1, 2)
    assert check_data_unchanged(before, table_checksums(conn, columns)) == []
    assert conn.execute("SELECT a, b FROM t ORDER BY id").fetchall() == [
        ("one", "x"),
        ("two", "x"),
        ("دو", "x"),
    ]
    assert report.backup == tmp_path / "bk" / "toy-v1-20261202-160000" / "toy.db"
    backup = connect(report.backup)
    assert version(backup) == 1 and table_checksums(backup) == before
    backup.close()
    sums = (report.backup.parent / SUMS_FILE).read_bytes()  # bytes: LF only, also on Windows
    assert sums == f"{sha256(report.backup)}  toy.db\n".encode()
    conn.close()


def test_migrating_an_existing_database_needs_a_backup_folder(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    conn.executescript(V1.sql + "PRAGMA user_version = 1;")
    with pytest.raises(MigrationError, match="no backup folder was given; nothing was changed"):
        migrate(conn, TOY, None, CLOCK)
    assert version(conn) == 1
    conn.close()


def test_a_newer_database_is_refused(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    conn.execute("PRAGMA user_version = 3")
    with pytest.raises(MigrationError, match="schema version 3, but this code knows up to 2"):
        migrate(conn, TOY, tmp_path / "bk", CLOCK)
    conn.close()


def test_an_open_transaction_is_refused(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    conn.execute("CREATE TABLE x (a)")
    conn.execute("INSERT INTO x VALUES (1)")
    with pytest.raises(MigrationError, match="without an open transaction"):
        migrate(conn, TOY, None, CLOCK)
    conn.close()


def v1_db(path: Path, rows: tuple[str, ...] = ("kept",)) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(V1.sql + "PRAGMA user_version = 1;")
    conn.executemany("INSERT INTO t (a) VALUES (?)", [(row,) for row in rows])
    conn.commit()
    return conn


def test_a_failing_migration_is_rolled_back(tmp_path: Path) -> None:
    broken = Database("toy.db", (V1, Migration(2, "0002_bad.sql", "ALTER TABLE nope ADD c;")))
    conn = v1_db(tmp_path / "toy.db")
    with pytest.raises(MigrationError, match=r"everything was rolled back.*Backup: .*toy-v1-"):
        migrate(conn, broken, tmp_path / "bk", CLOCK)
    assert version(conn) == 1
    assert conn.execute("SELECT a FROM t").fetchall() == [("kept",)]
    conn.close()


def test_all_steps_are_one_transaction(tmp_path: Path) -> None:
    """Qodo #1: if step 3 fails, step 2 is rolled back too (no half-migrated database)."""
    v3 = Migration(3, "0003_bad.sql", "ALTER TABLE nope ADD c;")
    conn = v1_db(tmp_path / "toy.db")
    with pytest.raises(MigrationError, match="rolled back"):
        migrate(conn, Database("toy.db", (V1, V2, v3)), tmp_path / "bk", CLOCK)
    assert version(conn) == 1
    assert [r[1] for r in conn.execute("PRAGMA table_info(t)")] == ["id", "a"]
    conn.close()


def test_a_failed_schema_check_after_a_step_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #1: a step whose SQL works but whose result is not the expected schema is undone."""
    real = migrations.expected_signature

    def wrong_for_v2(database: Database, number: int) -> Any:
        return {} if number == 2 else real(database, number)

    monkeypatch.setattr(migrations, "expected_signature", wrong_for_v2)
    conn = v1_db(tmp_path / "toy.db")
    with pytest.raises(MigrationError, match=r"after 0002_add_b.sql the schema is not"):
        migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert version(conn) == 1
    assert [r[1] for r in conn.execute("PRAGMA table_info(t)")] == ["id", "a"]
    conn.close()


def test_drift_at_the_start_is_refused_before_any_backup(tmp_path: Path) -> None:
    """Qodo #3: a v1 database whose schema is not v1 is refused before anything happens,
    even if a later migration would hide the difference."""
    hides = Migration(2, "0002_drop.sql", "DROP INDEX IF EXISTS extra;")
    conn = v1_db(tmp_path / "toy.db")
    conn.execute("CREATE INDEX extra ON t (a)")
    conn.commit()
    with pytest.raises(MigrationError, match="changed by hand"):
        migrate(conn, Database("toy.db", (V1, hides)), tmp_path / "bk", CLOCK)
    assert version(conn) == 1
    assert not (tmp_path / "bk").exists()
    conn.close()


def test_a_schema_changed_by_hand_is_detected(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    migrate(conn, TOY, None, CLOCK)
    conn.execute("CREATE INDEX extra ON t (a)")
    conn.commit()
    with pytest.raises(MigrationError, match="changed by hand"):
        migrate(conn, TOY, None, CLOCK)
    conn.close()


def test_a_connection_opened_before_another_migrated_sees_the_new_version(
    tmp_path: Path,
) -> None:
    """Qodo #8: the version is read under the write lock, so a second opener that started
    before the first finished does not apply the migrations again."""
    path = tmp_path / "toy.db"
    first = connect(path)
    second = sqlite3.connect(path, check_same_thread=False)  # used by the worker thread
    first.execute("BEGIN IMMEDIATE")
    done: dict[str, Any] = {}

    def open_second() -> None:
        done["report"] = migrate(second, TOY, None, CLOCK)

    worker = threading.Thread(target=open_second)
    worker.start()
    for statement in V1.statements() + V2.statements():
        first.execute(statement)
    first.execute("PRAGMA user_version = 2")
    first.commit()  # the second opener was waiting for this lock
    worker.join(timeout=30)
    assert done["report"].backup is None
    assert (done["report"].from_version, version(second)) == (2, 2)
    first.close()
    second.close()


# ----------------------------------------------------------------------------- adoption


def test_a_pre_migration_database_is_adopted(tmp_path: Path) -> None:
    """user_version 0 with tables: missing legacy columns are added, then stamped."""
    conn = connect(tmp_path / "toy.db")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")  # before column 'a' existed
    conn.execute("INSERT INTO t (id) VALUES (7)")
    conn.commit()
    report = migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert (report.from_version, report.adopted, version(conn)) == (0, True, 2)
    assert conn.execute("SELECT id, a, b FROM t").fetchall() == [(7, "", "x")]
    conn.close()


@pytest.mark.parametrize(
    "create",
    [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT NOT NULL DEFAULT '', surprise INTEGER)",
        # Qodo #10: same columns, different constraint: only the SQL comparison sees it.
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT NOT NULL DEFAULT '' CHECK (a <> 'x'))",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT NOT NULL DEFAULT '' COLLATE NOCASE)",
    ],
    ids=["extra column", "check", "collate"],
)
def test_an_unknown_pre_migration_schema_is_refused_without_a_backup(
    tmp_path: Path, create: str
) -> None:
    """Qodo #6 and #10: refused before a backup is written; nothing changes."""
    conn = connect(tmp_path / "toy.db")
    conn.execute(create)
    conn.commit()
    before = schema_signature(conn)
    with pytest.raises(MigrationError, match="not the version-1 baseline"):
        migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert version(conn) == 0
    assert schema_signature(conn) == before
    assert not (tmp_path / "bk").exists()
    conn.close()


@pytest.mark.parametrize("database", [CONTENT_DB, CLIPS_DB], ids=["content", "clips"])
def test_baseline_matches_the_pre_migration_code_schema(tmp_path: Path, database: Database) -> None:
    """A database made by the pre-migration code (baseline tables without the legacy columns,
    which were then added by ALTER) adopts to exactly version 1."""
    conn = connect(tmp_path / database.name)
    v1 = sqlite3.connect(":memory:")
    v1.executescript(database.migrations[0].sql)
    for table, columns in database.legacy_columns.items():
        sql = v1.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        for name, definition in columns:  # strip the legacy columns from the CREATE
            sql = sql.replace(f",\n    {name} {definition}", "")
        conn.execute(sql)
        for name, definition in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
    conn.commit()
    v1.close()
    report = migrate(conn, database, tmp_path / "bk", CLOCK, explicit=True)
    assert report.adopted and version(conn) == database.latest
    conn.close()


# ------------------------------------------------------------------------- statements


def test_split_statements_respects_strings_comments_and_triggers() -> None:
    sql = (
        "-- comment; with a semicolon\n"
        "CREATE TABLE x (a TEXT DEFAULT 'a;b');\n"
        "CREATE TRIGGER tr AFTER INSERT ON x BEGIN\n"
        "  UPDATE x SET a = 'c;d';\n"
        "END;\n"
        "/* trailing comment */\n"
    )
    statements = split_statements(sql)
    assert len(statements) == 2
    assert statements[1].startswith("CREATE TRIGGER") and statements[1].endswith("END;")


def test_a_missing_final_semicolon_is_caught_when_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #9: found when the files load, never on a real database."""
    package = tmp_path / "semipkg"
    (package / "migrations").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "migrations" / "0001_a.sql").write_text("CREATE TABLE a (x);\nCREATE TABLE b (y)")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(MigrationError, match=r"0001_a\.sql: the last statement is incomplete"):
        load_migrations("semipkg")
    monkeypatch.delitem(sys.modules, "semipkg", raising=False)


def test_read_only_uri_escapes_special_characters(tmp_path: Path) -> None:
    """Qodo #4: '#' and '%' in a folder name are part of the path, not URI syntax."""
    folder = tmp_path / "odd #1 %20 name"
    folder.mkdir()
    conn = connect(folder / "x.db")
    conn.execute("CREATE TABLE t (a)")
    conn.commit()
    conn.close()
    ro = sqlite3.connect(read_only_uri(folder / "x.db"), uri=True)
    assert user_tables(ro) == ["t"]
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ro.execute("INSERT INTO t VALUES (1)")
    ro.close()


# ------------------------------------------------------------------------------- backup


def test_backup_failure_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = v1_db(tmp_path / "toy.db")
    calls = iter(range(10))

    def differs(*args: Any, **kwargs: Any) -> Any:
        return {"t": (next(calls), "x")}  # the copy and the original never agree

    monkeypatch.setattr(migrations, "table_checksums", differs)
    with pytest.raises(MigrationError, match=r"failed \(the backup copy does not match"):
        migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert not (tmp_path / "bk").exists() or list((tmp_path / "bk").iterdir()) == []
    assert version(conn) == 1
    conn.close()


def test_a_write_error_removes_the_incomplete_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = v1_db(tmp_path / "toy.db")

    def full(path: Path, data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(migrations, "_write_exclusive", full)
    with pytest.raises(MigrationError, match=r"Backup before migrating failed \(disk full\)"):
        backup_database(conn, "toy.db", tmp_path / "bk", "x", CLOCK)
    assert list((tmp_path / "bk").iterdir()) == []
    conn.close()


def test_the_written_backup_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = v1_db(tmp_path / "toy.db")
    real = migrations._write_exclusive

    def flip(path: Path, data: bytes) -> None:
        real(path, data[:-1] + b"X" if path.suffix == ".db" else data)

    monkeypatch.setattr(migrations, "_write_exclusive", flip)
    with pytest.raises(MigrationError, match="the written backup differs"):
        backup_database(conn, "toy.db", tmp_path / "bk", "x", CLOCK)
    conn.close()


def test_backup_refuses_an_existing_folder(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    (tmp_path / "bk" / "x-20261202-160000").mkdir(parents=True)
    with pytest.raises(MigrationError, match="already exists"):
        backup_database(conn, "toy.db", tmp_path / "bk", "x", CLOCK)
    conn.close()


def test_a_corrupt_backup_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = v1_db(tmp_path / "toy.db")
    real = sqlite3.connect

    class BadCheck:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def deserialize(self, data: bytes) -> None:
            self.conn.deserialize(data)

        def execute(self, sql: str) -> Any:
            if sql.startswith("PRAGMA integrity_check"):
                return self.conn.execute("SELECT 'corrupt'")
            return self.conn.execute(sql)

        def close(self) -> None:
            self.conn.close()

    def fake_connect(target: Any, *args: Any, **kwargs: Any) -> Any:
        made = real(target, *args, **kwargs)
        return BadCheck(made) if target == ":memory:" else made

    monkeypatch.setattr(sqlite3, "connect", fake_connect)
    with pytest.raises(MigrationError, match="fails its integrity check"):
        backup_database(conn, "toy.db", tmp_path / "bk", "x", CLOCK)
    conn.close()


# ----------------------------------------------------------------------------- helpers


def test_checksums_and_describe() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(V1.sql + "INSERT INTO t (a) VALUES ('x');")
    sums = table_checksums(conn)
    assert sums["t"][0] == 1
    assert check_data_unchanged(sums, {"t": (2, "x")}) == ["t"]
    assert describe({"t": (1, "abc")}) == ["t: 1 rows, sha256 abc"]
    conn.close()


def test_a_wal_database_is_backed_up_as_one_file(tmp_path: Path) -> None:
    conn = v1_db(tmp_path / "toy.db", rows=())
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA wal_autocheckpoint = 0")
    conn.execute("INSERT INTO t (a) VALUES ('only in the wal')")
    conn.commit()
    report = migrate(conn, TOY, tmp_path / "bk", CLOCK)
    assert report.backup is not None
    copy = sqlite3.connect(read_only_uri(report.backup), uri=True)
    assert copy.execute("SELECT a FROM t").fetchall() == [("only in the wal",)]
    assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    copy.close()
    conn.close()


# ------------------------------------------------------------------ precious databases


def test_a_precious_database_is_migrated_only_on_request(tmp_path: Path) -> None:
    """Lead's condition 1: auto_migrate=False databases never migrate as a side effect."""
    precious = replace(TOY, auto_migrate=False)
    conn = v1_db(tmp_path / "toy.db")
    with pytest.raises(
        MigrationNeededError, match=r"not migrated automatically: run .*--apply first"
    ):
        migrate(conn, precious, tmp_path / "bk", CLOCK)
    assert version(conn) == 1 and not (tmp_path / "bk").exists()
    report = migrate(conn, precious, tmp_path / "bk", CLOCK, explicit=True)
    assert (report.from_version, version(conn)) == (1, 2) and report.backup is not None
    assert migrate(conn, precious, None, CLOCK).backup is None  # current: opens normally
    conn.close()


def test_a_new_precious_database_is_still_created(tmp_path: Path) -> None:
    conn = connect(tmp_path / "toy.db")
    migrate(conn, replace(TOY, auto_migrate=False), None, CLOCK)
    assert version(conn) == 2
    conn.close()


def test_the_store_policy_of_the_real_databases() -> None:
    assert (CONTENT_DB.auto_migrate, CLIPS_DB.auto_migrate) == (False, True)
