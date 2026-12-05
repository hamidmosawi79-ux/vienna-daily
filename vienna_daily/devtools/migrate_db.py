"""Check (dry run) or apply the schema migrations of content.db and clips.db (docs/adr/0003).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.migrate_db            # dry run on copies
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.migrate_db --apply    # the real files

Dry run: each database is copied (SQLite backup API, the original opened read-only) into a
temporary folder and the COPY is migrated. The report shows the schema version before and
after, and per table the row count and a SHA-256 over every row (the columns that existed
before), before and after. The original's file checksum is compared before and after the run
to prove it was not touched.

--apply migrates the real files; the migration itself makes a verified backup to
paths.backup_dir first. Any data difference after migrating is an error (restore the backup).
Stop every content and ingest run first. The stores also migrate on open; this tool is the
checked, reported way to do it.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core import ConfigError, build_paths, load_config
from vienna_daily.core.migrations import (
    Database,
    MigrationError,
    check_data_unchanged,
    migrate,
    read_only_uri,
    table_checksums,
    table_columns,
)
from vienna_daily.core.safe_files import sha256
from vienna_daily.ingest.index import DATABASE as CLIPS_DB
from vienna_daily.publish.log import DATABASE as PUBLISH_DB


@dataclass(frozen=True)
class Result:
    path: Path
    from_version: int
    to_version: int
    before: dict[str, tuple[int, str]]
    after: dict[str, tuple[int, str]]
    backup: Path | None
    changed: list[str]


def _logical_state(path: Path) -> tuple[int, dict[str, tuple[int, str]]]:
    """(schema version, per-table checksums), read through SQLite (read-only)."""
    conn = sqlite3.connect(read_only_uri(path), uri=True)
    try:
        return _version(conn), table_checksums(conn)
    finally:
        conn.close()


def _version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _run(
    conn: sqlite3.Connection,
    path: Path,
    database: Database,
    backup_dir: Path,
    clock: Callable[[], datetime],
) -> Result:
    if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise MigrationError(f"{path} fails its integrity check; nothing was changed")
    columns = table_columns(conn)
    before = table_checksums(conn, columns)
    report = migrate(conn, database, backup_dir, clock, explicit=True)
    after = table_checksums(conn, columns)
    return Result(
        path,
        report.from_version,
        _version(conn),
        before,
        after,
        report.backup,
        check_data_unchanged(before, after),
    )


def dry_run(
    path: Path, database: Database, scratch: Path, clock: Callable[[], datetime] = datetime.now
) -> Result:
    """Migrate a copy of `path` in `scratch`; the original is opened read-only."""
    original = sha256(path)
    state = _logical_state(path)
    copy = scratch / database.name
    target = sqlite3.connect(copy)
    try:
        source = sqlite3.connect(read_only_uri(path), uri=True)
        try:
            source.backup(target)
        finally:
            source.close()
        result = _run(target, copy, database, scratch / "backups", clock)
    finally:
        target.close()  # always: an open handle would block deleting the scratch folder
    # Both the file and the database content (which can change in a -wal file without the
    # main file changing) must be as before.
    if sha256(path) != original or _logical_state(path) != state:
        raise MigrationError(f"{path} changed during the dry run (another process writing?)")
    return replace(result, path=path)


def apply(
    path: Path, database: Database, backup_dir: Path, clock: Callable[[], datetime] = datetime.now
) -> Result:
    conn = sqlite3.connect(path)
    try:
        return _run(conn, path, database, backup_dir, clock)
    finally:
        conn.close()


def _print(result: Result, label: str) -> None:
    print(f"{label}: {result.path}")
    print(f"  schema version {result.from_version} -> {result.to_version}")
    if result.backup:
        print(f"  backup (verified, SHA256SUMS next to it): {result.backup}")
    for table, (count, digest) in result.before.items():
        after = result.after.get(table)
        same = "unchanged" if after == (count, digest) else f"CHANGED -> {after}"
        print(f"  {table}: {count} rows, sha256 {digest} ({same})")
    print("  data: " + ("UNCHANGED" if not result.changed else f"CHANGED in {result.changed}"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.migrate_db",
        description="Dry-run (default) or apply the schema migrations of content.db, clips.db "
        "and publish.db.",
    )
    parser.add_argument("--apply", action="store_true", help="migrate the real databases")
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    paths = build_paths(config, create=False)
    targets = (
        (paths.store_dir / CONTENT_DB.name, CONTENT_DB),
        (paths.work_dir / CLIPS_DB.name, CLIPS_DB),
        (paths.store_dir / PUBLISH_DB.name, PUBLISH_DB),
    )
    failed = False
    with tempfile.TemporaryDirectory(prefix="migrate-dry-run-") as scratch:
        for path, database in targets:
            if not path.is_file():
                print(
                    f"{database.name}: not present at {path} (created at version "
                    f"{database.latest} on first use)"
                )
                continue
            try:
                if args.apply:
                    if config.backup_dir is None:
                        raise MigrationError("no paths.backup_dir")
                    result = apply(path, database, config.backup_dir)
                else:
                    folder = Path(scratch) / database.name.removesuffix(".db")
                    folder.mkdir()
                    result = dry_run(path, database, folder)
            except (MigrationError, sqlite3.Error, OSError) as exc:
                print(f"error: {database.name}: {exc}", file=sys.stderr)
                failed = True
                continue
            _print(result, "APPLIED" if args.apply else "DRY RUN (copy)")
            failed = failed or bool(result.changed)
    if not args.apply:
        print("Dry run: the real databases were not changed (opened read-only).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
