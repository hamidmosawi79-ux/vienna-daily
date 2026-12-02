"""Move the precious fact data from paths.work_dir to paths.store_dir (Stage 5.5 item 3).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.move_store            # dry run: plan only
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.move_store --apply    # move

Moves content.db (and its -wal / -shm / -journal files, if any) and every file under content/,
file by file, with vienna_daily.core.safe_files: a verified backup outside the project first,
SHA-256 check of every copy, no overwrite, sources deleted only after all copies match.
Stop every content run before --apply.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from vienna_daily.core import ConfigError, Paths, build_paths, load_config
from vienna_daily.core.safe_files import SafeFilesError, move_verified

DB_FILES = ("content.db", "content.db-wal", "content.db-shm", "content.db-journal")
CONTENT_DIR = "content"


def plan_moves(paths: Paths) -> list[tuple[Path, Path]]:
    """(source, destination) for every precious file still in work_dir."""
    moves = [
        (paths.work_dir / name, paths.store_dir / name)
        for name in DB_FILES
        if (paths.work_dir / name).is_file()
    ]
    old = paths.work_dir / CONTENT_DIR
    if old.is_dir():
        for path in sorted(p for p in old.rglob("*") if p.is_file()):
            moves.append((path, paths.store_dir / CONTENT_DIR / path.relative_to(old)))
    return moves


def _remove_empty_folders(folder: Path) -> None:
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
        help="folder for the backup (default: <project>-backups next to the project)",
    )
    args = parser.parse_args(argv)
    try:
        paths = build_paths(load_config(), create=False)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    root = paths.project_root
    backup_root = args.backup_root or root.parent / f"{root.name}-backups"
    moves = plan_moves(paths)
    if not moves:
        print(f"Nothing to move: no content.db or content/ in {paths.work_dir}")
        return 0
    for source, target in moves:
        print(f"{'move' if args.apply else 'would move'}  {source}  ->  {target}")
    if not args.apply:
        print(f"Dry run: nothing changed. --apply backs up to {backup_root} first, then moves.")
        return 0
    try:
        report = move_verified(moves, root, backup_root, "store-move")
    except SafeFilesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _remove_empty_folders(paths.work_dir / CONTENT_DIR)
    print(f"Backup (verified, SHA256SUMS inside): {report.backup.folder}")
    for _, target, digest in report.moved:
        print(f"moved  {target}  sha256 {digest}")
    print(f"{len(report.moved)} files moved and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
