"""Verified backup of the databases, at any time (not only before a migration).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.backup_db

Backs up content.db and publish.db (data/store, precious) and clips.db (data/work: rebuildable,
but it holds the clip history) to <paths.backup_dir>/db-<name>-<timestamp>/<name>.db with a
SHA256SUMS file. Each database is opened READ-ONLY; the copy is checked before it is written
(integrity, per-table row counts and checksums equal to the live database) and again after
(SHA-256 of the written file), and written create-only (core/migrations.backup_database, the
same code the migrations use). A database that is not there yet is reported and skipped,
but a missing data folder, or no database at all, is an error (exit 1).
Restore one with devtools/restore_db (into a new location), or from the menu.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.migrations import (
    MigrationError,
    backup_database,
    describe,
    read_only_uri,
    table_checksums,
)
from vienna_daily.core.paths import build_paths
from vienna_daily.ingest.index import DATABASE as CLIPS_DB
from vienna_daily.publish.log import DATABASE as PUBLISH_DB

PREFIX = "db-"


class BackupError(Exception):
    """A database could not be backed up; the message says why."""


@dataclass(frozen=True)
class Saved:
    source: Path
    backup: Path
    checksums: dict[str, tuple[int, str]]


def backup_one(path: Path, backup_dir: Path, clock: Callable[[], datetime] = datetime.now) -> Saved:
    conn = sqlite3.connect(read_only_uri(path), uri=True)
    try:
        # One read transaction for the whole backup: the copy, its checks and the checksums
        # printed all see the same snapshot, even if the pipeline commits meanwhile. The
        # integrity check runs on the in-memory copy (backup_database), not on the live file,
        # so a writer waits only for the copy itself.
        conn.execute("BEGIN")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()  # the snapshot starts here
        label = PREFIX + path.name.removesuffix(".db")
        try:
            saved = backup_database(conn, path.name, backup_dir, label, clock)
        except MigrationError as exc:
            # backup_database words its errors for migrations; give the cause plainly.
            raise BackupError(f"{path.name}: {exc.__cause__ or exc}") from exc
        checksums = table_checksums(conn)
        conn.execute("COMMIT")
        return Saved(path, saved, checksums)
    finally:
        conn.close()


def targets(store_dir: Path, work_dir: Path) -> tuple[Path, ...]:
    return (
        store_dir / CONTENT_DB.name,
        store_dir / PUBLISH_DB.name,
        work_dir / CLIPS_DB.name,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.backup_db",
        description="Verified backup of content.db, publish.db and clips.db to paths.backup_dir "
        "(databases opened read-only; nothing is changed).",
    )
    parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if config.backup_dir is None:
        print("error: no paths.backup_dir in settings.yaml", file=sys.stderr)
        return 1
    paths = build_paths(config, create=False)
    missing = [str(d) for d in (paths.store_dir, paths.work_dir) if not d.is_dir()]
    if missing:  # a wrong setting or a drive that is not there: never report that as OK
        print(f"error: data folder not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    failed = False
    saved_any = False
    for path in targets(paths.store_dir, paths.work_dir):
        if not path.is_file():
            print(f"{path.name}: not present at {path} (nothing to back up)")
            continue
        try:
            saved = backup_one(path, config.backup_dir)
        except (BackupError, sqlite3.Error, OSError) as exc:
            print(f"error: {path.name}: {exc}", file=sys.stderr)
            failed = True
            continue
        saved_any = True
        print(f"BACKED UP (verified, SHA256SUMS next to it): {saved.backup}")
        for line in describe(saved.checksums):
            print(f"  {line}")
    if not saved_any and not failed:
        print("error: no database was found, so nothing was backed up", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
