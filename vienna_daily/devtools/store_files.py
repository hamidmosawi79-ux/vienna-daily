"""Back up and restore the plain files of data/store: the run manifests (runs/), the fact
files (content/), the shot plans with their decisions (shot_plans/) and the lead's
rejected clip ranges (shot_rejects/). Databases are not
included: they have their own backup and restore (migration backups, devtools/restore_db).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.store_files backup
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.store_files restore BACKUP DEST

backup copies every file under <store_dir>/runs, <store_dir>/content,
<store_dir>/shot_plans and <store_dir>/shot_rejects to
<paths.backup_dir>/store-files-<timestamp>/ (verified copies, SHA256SUMS; core/safe_files).

restore checks BACKUP against its SHA256SUMS, then copies each file into DEST (e.g. a new
folder, or the live data/store) create-only: an existing file with the same SHA-256 is left
as it is, an existing file that differs is never overwritten (reported, exit code 1).
Nothing is ever renamed or deleted.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

from vienna_daily.core import ConfigError, build_paths, load_config
from vienna_daily.core.safe_files import (
    SUMS_FILE,
    Backup,
    SafeFilesError,
    backup_files,
    copy_exclusive,
    sha256,
)

FOLDERS = ("runs", "content", "shot_plans", "shot_rejects", "privacy_check")
LABEL = "store-files"


class StoreFilesError(Exception):
    """A backup or restore of the store files was refused or failed."""


def store_files(store_dir: Path) -> list[Path]:
    """Every file under the plain-file folders of data/store, in a stable order."""
    found: list[Path] = []
    for name in FOLDERS:
        folder = store_dir / name
        if folder.is_dir():
            found.extend(sorted(p for p in folder.rglob("*") if p.is_file()))
    return found


def backup(store_dir: Path, backup_root: Path) -> Backup:
    files = store_files(store_dir)
    if not files:
        raise StoreFilesError(f"No files under {', '.join(FOLDERS)} in {store_dir}")
    try:
        return backup_files(files, store_dir, backup_root, LABEL)
    except SafeFilesError as exc:
        raise StoreFilesError(str(exc)) from exc


def read_sums(folder: Path) -> dict[str, str]:
    """SHA256SUMS of a backup folder: relative path -> SHA-256."""
    sums_file = folder / SUMS_FILE
    if not sums_file.is_file():
        raise StoreFilesError(f"No {SUMS_FILE} in {folder}: not a verified backup")
    sums = {}
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or not _plain_relative(name):
            raise StoreFilesError(f"{sums_file}: unreadable line {line!r}")
        sums[name] = digest
    return sums


def _plain_relative(name: str) -> bool:
    """A POSIX relative path inside its folder: no drive, root, backslash or '..'."""
    windows = PureWindowsPath(name)
    return bool(
        name
        and "\\" not in name
        and not windows.drive
        and not windows.root
        and ".." not in PurePosixPath(name).parts
    )


def _inside(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve())


@dataclass
class Restored:
    copied: list[str] = field(default_factory=list)
    already_there: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)  # present with other content: kept


def restore(folder: Path, dest: Path) -> Restored:
    sums = read_sums(folder)
    damaged = [name for name, digest in sums.items() if sha256(folder / name) != digest]
    if damaged:
        raise StoreFilesError(f"Backup {folder} is damaged: {', '.join(damaged)}; nothing done")
    result = Restored()
    for name, digest in sorted(sums.items()):
        target = dest / name
        if not _inside(target, dest) or not _inside(folder / name, folder):
            # e.g. a symlinked folder in DEST pointing elsewhere: never written through
            raise StoreFilesError(f"{name} would leave {dest} or {folder}; nothing more done")
        if target.exists():
            if target.is_file() and sha256(target) == digest:
                result.already_there.append(name)
            else:
                result.conflicts.append(name)
            continue
        try:
            copy_exclusive(folder / name, target, digest)
        except SafeFilesError as exc:
            raise StoreFilesError(str(exc)) from exc
        result.copied.append(name)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.store_files",
        description="Back up or restore the plain files of data/store "
        "(runs/, content/, shot_plans/, shot_rejects/).",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("backup", help="verified backup to paths.backup_dir")
    restore_parser = sub.add_parser("restore", help="restore a backup, create-only")
    restore_parser.add_argument("backup", type=Path, help="a store-files-<timestamp> folder")
    restore_parser.add_argument("dest", type=Path, help="destination, e.g. data/store")
    args = parser.parse_args(argv)
    try:
        if args.action == "backup":
            config = load_config()
            if config.backup_dir is None:
                raise StoreFilesError("No paths.backup_dir in settings.yaml")
            made = backup(build_paths(config, create=False).store_dir, config.backup_dir)
            print(f"BACKED UP {len(made.sums)} files (verified, {SUMS_FILE}): {made.folder}")
            return 0
        result = restore(args.backup, args.dest)
    except (StoreFilesError, ConfigError, OSError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        f"RESTORED {len(result.copied)} files into {args.dest} "
        f"({len(result.already_there)} already there, identical)"
    )
    for name in result.conflicts:
        print(f"CONFLICT {name}: exists with other content; not overwritten", file=sys.stderr)
    return 1 if result.conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
