"""Numbered SQL migrations for the project's SQLite databases (docs/adr/0003).

Each database has a folder of migration files `NNNN_name.sql` (0001, 0002, ... without gaps)
inside its package. The database records the last applied number in `PRAGMA user_version`.

migrate() works under the database's write lock (BEGIN IMMEDIATE) and reads the version only
once it holds the lock, so two processes opening a database at the same time cannot both
migrate it. Before anything changes, the current schema must be exactly the schema of its
recorded version; then a verified backup is written to a timestamped folder outside the
project; then ALL missing migrations run in that one transaction, each followed by a schema
check. The transaction is committed only if every step and check passed; otherwise nothing
changed (the backup is kept).

Databases created before migrations existed have user_version 0 but already hold tables.
They are *adopted*: the columns that older code added on open (`legacy_columns`) are added if
missing, and the result must match the version-1 schema exactly before it is stamped
version 1. Whether adoption will succeed is tried on a schema-only copy first, so a refused
layout costs no backup and changes nothing.

Precious databases (`auto_migrate=False`, e.g. content.db under data/store) are never
migrated as a side effect of opening them: migrate() refuses with MigrationNeededError unless the
caller says `explicit=True` (only devtools/migrate_db --apply does). A new, empty database
is still created at the latest version. Rebuildable databases (clips.db) migrate on open.

The schema comparison covers columns (types, NOT NULL, defaults, keys), indexes, foreign keys,
AUTOINCREMENT, and the whitespace-normalised SQL of every table, index, view and trigger
(CHECK, COLLATE and partial-index differences show up there).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

SUMS_FILE = "SHA256SUMS"
_FILE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")

Signature = dict[str, Any]


class MigrationError(Exception):
    """A database could not be migrated; the message says what was (not) changed."""


class MigrationNeededError(MigrationError):
    """A precious database is older than the code; it is migrated only on request."""


MIGRATE_COMMAND = r".venv\Scripts\python.exe -m vienna_daily.devtools.migrate_db --apply"


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def split_statements(sql: str, where: str = "migration") -> list[str]:
    """Complete SQL statements of a script (string literals and trigger bodies respected via
    sqlite3.complete_statement). Text after the last complete statement is an error, e.g. a
    missing final semicolon."""
    statements, current = [], ""
    for line in sql.splitlines(keepends=True):
        current += line
        if sqlite3.complete_statement(current):
            if _strip_comments(current).strip().rstrip(";").strip():
                statements.append(current.strip())
            current = ""
    if _strip_comments(current).strip():
        raise MigrationError(f"{where}: the last statement is incomplete (missing ';'?)")
    return statements


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    def statements(self) -> list[str]:
        return split_statements(self.sql, self.name)


@dataclass(frozen=True)
class Database:
    """One kind of database: its file name, migrations and pre-migration columns."""

    name: str  # e.g. "content.db"
    migrations: tuple[Migration, ...]
    # table -> ((column, definition), ...) that code before migrations added on open.
    legacy_columns: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    # False for precious data (data/store): an existing database is migrated only by an
    # explicit request (migrate_db --apply), never by opening it during a normal run.
    auto_migrate: bool = True

    @property
    def latest(self) -> int:
        return len(self.migrations)


def load_migrations(package: str) -> tuple[Migration, ...]:
    """Read `<package>/migrations/NNNN_name.sql`, numbered from 1 without gaps, each made of
    complete statements (checked here, not on a real database)."""
    folder = resources.files(package).joinpath("migrations")
    found = sorted(
        (int(match.group(1)), entry.name, entry.read_text(encoding="utf-8"))
        for entry in folder.iterdir()
        if (match := _FILE.match(entry.name))
    )
    numbers = [number for number, _, _ in found]
    if numbers != list(range(1, len(found) + 1)):
        raise MigrationError(f"Migrations in {package} must be numbered 1..n, got {numbers}")
    migrations = tuple(Migration(number, name, sql) for number, name, sql in found)
    for migration in migrations:
        migration.statements()
    return migrations


def read_only_uri(path: Path) -> str:
    """A SQLite URI that opens `path` read-only. The path is percent-encoded, so characters
    such as '?' or '#' in folder names are not read as URI syntax."""
    return f"{path.resolve().as_uri()}?mode=ro"


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def normalise_sql(sql: str) -> str:
    """Whitespace- and comment-insensitive form of a CREATE statement."""
    text = re.sub(r"\s+", " ", _strip_comments(sql)).strip()
    return re.sub(r"\s*([,()])\s*", r"\1", text)


def user_tables(conn: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    ]


def schema_signature(conn: sqlite3.Connection) -> Signature:
    """Everything about the schema that matters, independent of how the SQL was laid out."""
    signature: Signature = {}
    for table in user_tables(conn):
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()[0]
        columns = [tuple(row) for row in conn.execute(f"PRAGMA table_info({_quote(table)})")]
        indexes = []
        for row in conn.execute(f"PRAGMA index_list({_quote(table)})"):
            # (seq, name, unique, origin, partial): compare without the generated name.
            index_columns = [
                info[2] for info in conn.execute(f"PRAGMA index_info({_quote(row[1])})")
            ]
            indexes.append((row[2], row[3], row[4], tuple(index_columns)))
        foreign = [
            tuple(row[2:]) for row in conn.execute(f"PRAGMA foreign_key_list({_quote(table)})")
        ]
        signature[table] = {
            "columns": columns,
            "indexes": sorted(indexes),
            "foreign_keys": sorted(foreign),
            "autoincrement": "AUTOINCREMENT" in sql.upper(),
        }
    signature["_objects"] = sorted(
        (kind, name, normalise_sql(sql))
        for kind, name, sql in conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%'"
        )
    )
    return signature


def _run_statements(conn: sqlite3.Connection, migrations: Sequence[Migration]) -> None:
    for migration in migrations:
        for statement in migration.statements():
            conn.execute(statement)


def expected_signature(database: Database, version: int) -> Signature:
    """The schema migrations 1..version build on an empty database."""
    conn = sqlite3.connect(":memory:")
    try:
        _run_statements(conn, database.migrations[:version])
        return schema_signature(conn)
    finally:
        conn.close()


def schema_copy(conn: sqlite3.Connection) -> sqlite3.Connection:
    """An in-memory database with the same schema and no rows (to try an adoption)."""
    copy = sqlite3.connect(":memory:")
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
        "ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'index' THEN 1 ELSE 2 END, rowid"
    ).fetchall()
    for (sql,) in rows:
        copy.execute(sql)
    return copy


def table_columns(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    """Every table (including sqlite_sequence) and its columns, in table order."""
    names = [
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    ]
    return {
        table: tuple(row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})"))
        for table in names
    }


def table_checksums(
    conn: sqlite3.Connection, columns: Mapping[str, Sequence[str]] | None = None
) -> dict[str, tuple[int, str]]:
    """Per table: (row count, sha256 of every row in rowid order). Used to prove a migration
    changed no data. `columns` limits the check to these tables and columns (the ones that
    existed before a migration added more)."""
    columns = columns if columns is not None else table_columns(conn)
    result = {}
    for table, names in columns.items():
        selected = ", ".join(_quote(name) for name in names)
        digest = hashlib.sha256()
        count = 0
        for row in conn.execute(f"SELECT {selected} FROM {_quote(table)} ORDER BY rowid"):
            digest.update(repr(tuple(row)).encode("utf-8"))
            count += 1
        result[table] = (count, digest.hexdigest())
    return result


def _write_exclusive(path: Path, data: bytes) -> None:
    """Create `path` (never an existing file or link) and write `data` through that handle."""
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def backup_database(
    conn: sqlite3.Connection,
    name: str,
    backup_dir: Path,
    label: str,
    clock: Callable[[], datetime] = datetime.now,
) -> Path:
    """A consistent copy of the database in <backup_dir>/<label>-<timestamp>/<name>, with a
    SHA256SUMS file. The copy is taken through the caller's own connection (serialize(): it
    works while that connection holds the write lock, unlike the backup API, which would wait
    for that lock forever), checked in memory (integrity, row checksums), and written with an
    exclusive create, so the write never follows a file or link that appeared in the folder.
    Built as <folder>.incomplete and renamed when complete. backup_dir must be a folder only
    this user can change (docs/EXTENDING.md)."""
    folder = backup_dir / f"{label}-{clock().strftime('%Y%m%d-%H%M%S')}"
    staging = folder.with_name(folder.name + ".incomplete")
    if folder.exists() or staging.exists():
        raise MigrationError(f"Backup folder {folder} already exists; nothing was changed")
    memory = sqlite3.connect(":memory:")
    try:
        data = conn.serialize()
        if data[18:20] == b"\x02\x02":
            # WAL mode is a header flag (bytes 18-19); serialize() already includes the
            # committed WAL pages. A memory database cannot open in WAL mode, and the backup
            # should be one self-contained file, so it is saved in rollback-journal mode.
            data = data[:18] + b"\x01\x01" + data[20:]
        memory.deserialize(data)
        if memory.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise MigrationError("the backup copy fails its integrity check")
        if table_checksums(memory) != table_checksums(conn):
            raise MigrationError("the backup copy does not match the database")
        digest = hashlib.sha256(data).hexdigest()
        staging.mkdir(parents=True)
        if staging.is_symlink():
            raise MigrationError(f"{staging} is a link")
        _write_exclusive(staging / name, data)
        if hashlib.sha256((staging / name).read_bytes()).hexdigest() != digest:
            raise MigrationError("the written backup differs from the copy")
        _write_exclusive(staging / SUMS_FILE, f"{digest}  {name}\n".encode())
        staging.rename(folder)
    except (OSError, sqlite3.Error, MigrationError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise MigrationError(
            f"Backup before migrating failed ({exc}); nothing was changed"
        ) from exc
    finally:
        memory.close()
    return folder / name


@dataclass(frozen=True)
class MigrationReport:
    from_version: int
    to_version: int
    backup: Path | None  # None: nothing to back up (new or up-to-date database)
    adopted: bool = False  # a pre-migration database was stamped version 1


def _adopt(conn: sqlite3.Connection, database: Database) -> None:
    """Bring a pre-migration database to the exact version-1 schema and stamp it (inside the
    caller's transaction)."""
    for table, columns in database.legacy_columns.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})")}
        for column, definition in columns:
            if present and column not in present:
                conn.execute(f"ALTER TABLE {_quote(table)} ADD COLUMN {column} {definition}")
    # Tables that version 1 has but this older database lacks are created from the baseline.
    baseline = sqlite3.connect(":memory:")
    try:
        _run_statements(baseline, database.migrations[:1])
        for table in sorted(set(user_tables(baseline)) - set(user_tables(conn))):
            sql = baseline.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()[0]
            conn.execute(sql)
    finally:
        baseline.close()
    if schema_signature(conn) != expected_signature(database, 1):
        raise MigrationError(
            f"{database.name} has user_version 0 and a schema that is not the version-1 "
            "baseline; refusing to stamp it (nothing was changed)"
        )
    conn.execute("PRAGMA user_version = 1")


def _check_start(conn: sqlite3.Connection, database: Database, version: int) -> None:
    """Before anything changes: the schema must be the one of the recorded version (for a
    pre-migration database: adoption must succeed on a schema-only copy)."""
    if version == 0:
        trial = schema_copy(conn)
        try:
            _adopt(trial, database)
        finally:
            trial.close()
    elif schema_signature(conn) != expected_signature(database, version):
        raise MigrationError(
            f"{database.name} at version {version} does not have the schema its migrations "
            "define (changed by hand?); nothing was changed"
        )


def migrate(
    conn: sqlite3.Connection,
    database: Database,
    backup_dir: Path | None,
    clock: Callable[[], datetime] = datetime.now,
    *,
    explicit: bool = False,
) -> MigrationReport:
    """Bring the open database to the latest version (see the module docstring).
    `explicit`: the user asked for this migration (needed for auto_migrate=False databases)."""
    if conn.in_transaction:
        raise MigrationError("migrate() needs a connection without an open transaction")
    latest = database.latest
    backup = None
    conn.execute("BEGIN IMMEDIATE")  # the write lock first; then read the state
    try:
        start = version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        existing = bool(user_tables(conn))
        if version > latest:
            raise MigrationError(
                f"{database.name} is schema version {version}, but this code knows up to "
                f"{latest} (update the code; the database was not changed)"
            )
        if existing:
            _check_start(conn, database, version)
        if version == latest:
            conn.rollback()  # nothing to do
            return MigrationReport(start, latest, None)
        if existing and not database.auto_migrate and not explicit:
            raise MigrationNeededError(
                f"{database.name} is at schema version {version}, this code needs {latest}. "
                f"It holds precious data and is not migrated automatically: run "
                f"{MIGRATE_COMMAND} first (it backs up, migrates and checks). "
                "Nothing was changed."
            )
        if existing:
            if backup_dir is None:
                raise MigrationError(
                    f"{database.name} needs migrating from version {version} to {latest}, "
                    "but no backup folder was given; nothing was changed"
                )
            stem = database.name.removesuffix(".db")
            backup = backup_database(conn, database.name, backup_dir, f"{stem}-v{version}", clock)
        adopted = False
        if version == 0 and existing:
            _adopt(conn, database)
            version, adopted = 1, True
        for migration in database.migrations[version:]:
            _run_statements(conn, (migration,))
            conn.execute(f"PRAGMA user_version = {migration.version}")
            if schema_signature(conn) != expected_signature(database, migration.version):
                raise MigrationError(
                    f"after {migration.name} the schema is not what migrations 1..."
                    f"{migration.version} build"
                )
        conn.commit()
    except (sqlite3.Error, MigrationError) as exc:
        if conn.in_transaction:
            conn.rollback()
        if isinstance(exc, MigrationNeededError):
            raise
        raise MigrationError(
            f"Migrating {database.name} failed ({exc}); everything was rolled back, the "
            f"database is unchanged. Backup: {backup or 'none made'}"
        ) from exc
    return MigrationReport(start, latest, backup, adopted)


def check_data_unchanged(
    before: Mapping[str, tuple[int, str]], after: Mapping[str, tuple[int, str]]
) -> list[str]:
    """Tables whose rows changed (count or checksum) between two table_checksums()."""
    return sorted(table for table in before if after.get(table) != before[table])


def describe(checksums: Mapping[str, tuple[int, str]]) -> Sequence[str]:
    return [
        f"{table}: {count} rows, sha256 {digest}" for table, (count, digest) in checksums.items()
    ]
