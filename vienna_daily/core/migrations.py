"""Numbered SQL migrations for the project's SQLite databases (docs/adr/0003).

Each database has a folder of migration files `NNNN_name.sql` (0001, 0002, ... without gaps)
inside its package. The database records the last applied number in `PRAGMA user_version`.
Opening a database runs the missing migrations in order, each in its own transaction, after a
verified backup of the file to a timestamped folder outside the project.

Databases created before migrations existed have user_version 0 but already hold tables.
They are *adopted*: the columns that older code added on open (`legacy_columns`) are added if
missing, and the result must match the version-1 schema exactly (columns, types, defaults,
keys, indexes, AUTOINCREMENT) before it is stamped version 1. Any other layout is refused.

After every migration the schema is compared with the schema the migration files build on an
empty database; any difference is an error. A database newer than the code is refused.
"""

from __future__ import annotations

import hashlib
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


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


@dataclass(frozen=True)
class Database:
    """One kind of database: its file name, migrations and pre-migration columns."""

    name: str  # e.g. "content.db"
    migrations: tuple[Migration, ...]
    # table -> ((column, definition), ...) that code before migrations added on open.
    legacy_columns: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)

    @property
    def latest(self) -> int:
        return len(self.migrations)


def load_migrations(package: str) -> tuple[Migration, ...]:
    """Read `<package>/migrations/NNNN_name.sql`, numbered from 1 without gaps."""
    folder = resources.files(package).joinpath("migrations")
    found = sorted(
        (int(match.group(1)), entry.name, entry.read_text(encoding="utf-8"))
        for entry in folder.iterdir()
        if (match := _FILE.match(entry.name))
    )
    numbers = [number for number, _, _ in found]
    if numbers != list(range(1, len(found) + 1)):
        raise MigrationError(f"Migrations in {package} must be numbered 1..n, got {numbers}")
    return tuple(Migration(number, name, sql) for number, name, sql in found)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def user_tables(conn: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    ]


def schema_signature(conn: sqlite3.Connection) -> Signature:
    """Everything about the schema that matters, independent of how the SQL was written."""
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
        signature[table] = {
            "columns": columns,
            "indexes": sorted(indexes),
            "autoincrement": "AUTOINCREMENT" in sql.upper(),
        }
    return signature


def expected_signature(database: Database, version: int) -> Signature:
    """The schema migrations 1..version build on an empty database."""
    conn = sqlite3.connect(":memory:")
    try:
        for migration in database.migrations[:version]:
            conn.executescript(migration.sql)
        return schema_signature(conn)
    finally:
        conn.close()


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def backup_database(
    conn: sqlite3.Connection,
    name: str,
    backup_dir: Path,
    label: str,
    clock: Callable[[], datetime] = datetime.now,
) -> Path:
    """A consistent copy (SQLite backup API) in <backup_dir>/<label>-<timestamp>/<name>, with
    a SHA256SUMS file. Built as <folder>.incomplete and renamed when complete."""
    folder = backup_dir / f"{label}-{clock().strftime('%Y%m%d-%H%M%S')}"
    staging = folder.with_name(folder.name + ".incomplete")
    if folder.exists() or staging.exists():
        raise MigrationError(f"Backup folder {folder} already exists; nothing was changed")
    try:
        staging.mkdir(parents=True)
        target = sqlite3.connect(staging / name)
        try:
            conn.backup(target)
        finally:
            target.close()
        check = sqlite3.connect(f"file:{(staging / name).as_posix()}?mode=ro", uri=True)
        try:
            if check.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise MigrationError("the backup copy fails its integrity check")
            if table_checksums(check) != table_checksums(conn):
                raise MigrationError("the backup copy does not match the database")
        finally:
            check.close()
        (staging / SUMS_FILE).write_text(f"{_sha256(staging / name)}  {name}\n", encoding="utf-8")
        staging.rename(folder)
    except (OSError, sqlite3.Error, MigrationError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise MigrationError(
            f"Backup before migrating failed ({exc}); nothing was changed"
        ) from exc
    return folder / name


@dataclass(frozen=True)
class MigrationReport:
    from_version: int
    to_version: int
    backup: Path | None  # None: nothing to back up (new or up-to-date database)
    adopted: bool = False  # a pre-migration database was stamped version 1


def _adopt(conn: sqlite3.Connection, database: Database) -> None:
    """Bring a pre-migration database to the exact version-1 schema and stamp it."""
    for table, columns in database.legacy_columns.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})")}
        for column, definition in columns:
            if present and column not in present:
                conn.execute(f"ALTER TABLE {_quote(table)} ADD COLUMN {column} {definition}")
    # Tables that version 1 has but this older database lacks are created from the baseline.
    baseline = sqlite3.connect(":memory:")
    try:
        baseline.executescript(database.migrations[0].sql)
        missing = set(user_tables(baseline)) - set(user_tables(conn))
        for table in sorted(missing):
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


def migrate(
    conn: sqlite3.Connection,
    database: Database,
    backup_dir: Path | None,
    clock: Callable[[], datetime] = datetime.now,
) -> MigrationReport:
    """Bring the open database to the latest version (see the module docstring)."""
    if conn.in_transaction:
        raise MigrationError("migrate() needs a connection without an open transaction")
    version = start = conn.execute("PRAGMA user_version").fetchone()[0]
    latest = database.latest
    if version > latest:
        raise MigrationError(
            f"{database.name} is schema version {version}, but this code knows up to "
            f"{latest} (update the code; the database was not changed)"
        )
    existing = bool(user_tables(conn))
    backup = None
    if version < latest and existing:
        if backup_dir is None:
            raise MigrationError(
                f"{database.name} needs migrating from version {version} to {latest}, "
                "but no backup folder was given; nothing was changed"
            )
        stem = database.name.removesuffix(".db")
        backup = backup_database(conn, database.name, backup_dir, f"{stem}-v{version}", clock)
    adopted = False
    try:
        if version == 0 and existing:
            conn.execute("BEGIN IMMEDIATE")
            _adopt(conn, database)
            conn.commit()
            version, adopted = 1, True
        for migration in database.migrations[version:]:
            conn.executescript(
                f"BEGIN IMMEDIATE;\n{migration.sql}\n"
                f"PRAGMA user_version = {migration.version};\nCOMMIT;"
            )
    except (sqlite3.Error, MigrationError) as exc:
        if conn.in_transaction:
            conn.rollback()
        done = conn.execute("PRAGMA user_version").fetchone()[0]
        raise MigrationError(
            f"Migrating {database.name} stopped at version {done} ({exc}); the failed step was "
            f"rolled back. Backup: {backup or 'none needed'}"
        ) from exc
    if schema_signature(conn) != expected_signature(database, latest):
        raise MigrationError(
            f"{database.name} at version {latest} does not have the schema its migrations "
            "define (changed by hand?)"
        )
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
