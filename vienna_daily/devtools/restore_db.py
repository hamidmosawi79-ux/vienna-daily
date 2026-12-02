"""Restore a database backup to a NEW location and check it (docs/EXTENDING.md, "Restore a
database backup").

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.restore_db BACKUP DEST [--compare REF]

BACKUP is a backed-up database file inside a backup folder (e.g.
D:\\ViennaDaily-backups\\content-v0-20261202-160000\\content.db). Its SHA-256 must match the
folder's SHA256SUMS. DEST must not exist (nor its -wal/-shm/-journal files): nothing is ever
overwritten. To put a backup back in place of a live database, first rename the live file
aside (keep it), then restore to its path.

The restored copy is opened read-only and checked: integrity, schema version, and per table
the row count and a SHA-256 over every row. With --compare, those must equal the same
figures of REF (e.g. the database as it was before the migration, or another backup);
any difference is an error (exit 1).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from vienna_daily.core.migrations import (
    check_data_unchanged,
    describe,
    read_only_uri,
    table_checksums,
)
from vienna_daily.core.safe_files import SUMS_FILE, SafeFilesError, copy_exclusive, sha256

SIDECARS = ("-wal", "-shm", "-journal")


class RestoreError(Exception):
    """The backup could not be restored or does not check out; the message says why."""


@dataclass(frozen=True)
class Restored:
    path: Path
    version: int
    checksums: dict[str, tuple[int, str]]
    differs: list[str]  # tables that differ from --compare (empty: same, or no comparison)


def expected_sum(backup: Path) -> str:
    """The SHA-256 SHA256SUMS lists for `backup` (same folder)."""
    sums = backup.parent / SUMS_FILE
    if not sums.is_file():
        raise RestoreError(f"No {SUMS_FILE} next to {backup}: not a verified backup")
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if name.strip().replace("\\", "/").split("/")[-1] == backup.name:
            return digest.strip()
    raise RestoreError(f"{SUMS_FILE} in {backup.parent} does not list {backup.name}")


def state(path: Path) -> tuple[int, dict[str, tuple[int, str]]]:
    """(schema version, per-table checksums) of a database, opened read-only."""
    conn = sqlite3.connect(read_only_uri(path), uri=True)
    try:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RestoreError(f"{path} fails its integrity check")
        return int(conn.execute("PRAGMA user_version").fetchone()[0]), table_checksums(conn)
    finally:
        conn.close()


def restore(backup: Path, dest: Path, compare: Path | None = None) -> Restored:
    if not backup.is_file():
        raise RestoreError(f"Backup {backup} does not exist")
    digest = expected_sum(backup)
    if sha256(backup) != digest:
        raise RestoreError(f"{backup} does not match its {SUMS_FILE} (damaged backup)")
    for path in (dest, *(dest.with_name(dest.name + suffix) for suffix in SIDECARS)):
        if path.exists() or path.is_symlink():
            raise RestoreError(f"{path} already exists; nothing was touched")
    if compare is not None and not compare.is_file():
        raise RestoreError(f"--compare {compare} does not exist")
    try:
        copy_exclusive(backup, dest, digest)
    except SafeFilesError as exc:
        raise RestoreError(str(exc)) from exc
    version, checksums = state(dest)
    differs: list[str] = []
    if compare is not None:
        _, reference = state(compare)
        differs = sorted(
            set(check_data_unchanged(reference, checksums))
            | set(check_data_unchanged(checksums, reference))
        )
    return Restored(dest, version, checksums, differs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.restore_db",
        description="Restore a database backup to a new location and verify it.",
    )
    parser.add_argument("backup", type=Path, help="the backed-up .db file (SHA256SUMS next to it)")
    parser.add_argument("dest", type=Path, help="where to restore it (must not exist)")
    parser.add_argument("--compare", type=Path, help="a database whose data must be identical")
    args = parser.parse_args(argv)
    try:
        result = restore(args.backup, args.dest, args.compare)
    except (RestoreError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"RESTORED (checksum verified against {SUMS_FILE}): {result.path}")
    print(f"  schema version {result.version}, integrity ok")
    for line in describe(result.checksums):
        print(f"  {line}")
    if args.compare is not None:
        if result.differs:
            print(f"  DIFFERS from {args.compare} in: {', '.join(result.differs)}")
            return 1
        print(f"  identical to {args.compare} (row counts and checksums)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
