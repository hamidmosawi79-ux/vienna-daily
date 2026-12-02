"""Move the precious fact data from paths.work_dir to paths.store_dir (Stage 5.5 item 3).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.move_store            # dry run: plan only
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.move_store --apply    # move

Moves content.db and every file under content/, file by file, with
vienna_daily.core.safe_files: a verified backup outside the project first, SHA-256 check of
every copy, no overwrite, sources deleted only after all copies match and are unchanged.

The database must be closed: --apply refuses while another process holds it (SQLite lock) or
while a -wal / -shm / -journal file exists (open, or not cleanly closed). Stop every content
run first.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from vienna_daily.core import ConfigError, Paths, build_paths, load_config
from vienna_daily.core.safe_files import SafeFilesError, move_verified

DB = "content.db"
SIDECARS = ("content.db-wal", "content.db-shm", "content.db-journal")
CONTENT_DIR = "content"


def plan_moves(paths: Paths) -> list[tuple[Path, Path]]:
    """(source, destination) for every precious file still in work_dir."""
    moves = []
    if (paths.work_dir / DB).is_file():
        moves.append((paths.work_dir / DB, paths.store_dir / DB))
    old = paths.work_dir / CONTENT_DIR
    if old.is_dir():
        for path in sorted(p for p in old.rglob("*") if p.is_file()):
            moves.append((path, paths.store_dir / CONTENT_DIR / path.relative_to(old)))
    return moves


def check_database_closed(work_dir: Path) -> None:
    """Refuse a database that is open or was not closed cleanly."""
    present = [name for name in SIDECARS if (work_dir / name).exists()]
    if present:
        raise SafeFilesError(
            f"{', '.join(present)} exists in {work_dir}: the fact database is open or was not "
            "closed cleanly. Stop every content run; nothing was changed"
        )
    db = work_dir / DB
    if not db.is_file():
        return
    uri = f"{db.resolve().as_uri()}?mode=rw"  # percent-encoded: '?' or '#' in folder names
    connection = sqlite3.connect(uri, uri=True, timeout=0)
    try:
        connection.execute("BEGIN EXCLUSIVE")
        connection.rollback()
    except sqlite3.DatabaseError as exc:
        raise SafeFilesError(
            f"The fact database {db} is in use or unreadable ({exc}). Stop every content run; "
            "nothing was changed"
        ) from exc
    finally:
        connection.close()


def remove_empty_folders(folder: Path) -> None:
    if not folder.is_dir():
        return
    for sub in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
        if not any(sub.iterdir()):
            sub.rmdir()
    if not any(folder.iterdir()):
        folder.rmdir()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.move_store",
        description="Move content.db and content/ from paths.work_dir to paths.store_dir.",
    )
    parser.add_argument("--apply", action="store_true", help="move (default: show the plan)")
    parser.add_argument(
        "--backup-root",
        type=Path,
        help="folder for the backup (default: paths.backup_dir in settings.yaml)",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config()
        paths = build_paths(config, create=False)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    root = paths.project_root
    backup_root = args.backup_root or config.backup_dir or root.parent / f"{root.name}-backups"
    moves = plan_moves(paths)
    for source, target in moves:
        print(f"{'move' if args.apply else 'would move'}  {source}  ->  {target}")
    if not args.apply:
        if moves:
            print(f"Dry run: nothing changed. --apply backs up to {backup_root} first, then moves.")
        else:
            print(f"Nothing to move: no fact files in {paths.work_dir}")
        return 0
    try:
        if moves:
            check_database_closed(paths.work_dir)
            report = move_verified(moves, root, backup_root, "store-move")
        remove_empty_folders(paths.work_dir / CONTENT_DIR)
    except (OSError, SafeFilesError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not moves:
        print(f"Nothing to move: no fact files in {paths.work_dir}")
        return 0
    print(f"Backup (verified, SHA256SUMS inside): {report.backup.folder}")
    for _, target, digest in report.moved:
        print(f"moved  {target}  sha256 {digest}")
    print(f"{len(report.moved)} files moved and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
