"""Move files safely: back up first, move file by file, verify every copy by SHA-256.

The rule for every operation that moves or replaces data (docs/EXTENDING.md, "Data folders"):

- never move or replace a whole folder; work per file;
- back up every file that is touched to a timestamped folder OUTSIDE the project first, and
  verify the backup (a SHA256SUMS file is written next to it);
- never overwrite: a destination that already exists stops everything before any change;
- a source is deleted only after its new copy is verified, and only once ALL copies are.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

CHUNK = 1024 * 1024
SUMS_FILE = "SHA256SUMS"


class SafeFilesError(Exception):
    """A safe move refused to start, or stopped; the message says what was changed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(path: Path, folder: Path) -> bool:
    path, folder = path.resolve(), folder.resolve()
    return path == folder or folder in path.parents


def _copy_verified(source: Path, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha256(target) != expected:
        target.unlink(missing_ok=True)
        raise SafeFilesError(f"Copy of {source} to {target} does not match; copy removed")


@dataclass(frozen=True)
class Backup:
    folder: Path
    sums: dict[str, str] = field(default_factory=dict)  # path relative to root -> sha256


def backup_files(
    files: Sequence[Path],
    root: Path,
    backup_root: Path,
    label: str,
    clock: Callable[[], datetime] = datetime.now,
) -> Backup:
    """Copy `files` (all under `root`) to <backup_root>/<label>-<timestamp>/, keeping their
    paths relative to root, verify each copy and write SHA256SUMS. backup_root must be
    outside root."""
    if _inside(backup_root, root):
        raise SafeFilesError(f"Backup folder {backup_root} must be outside {root}")
    folder = backup_root / f"{label}-{clock().strftime('%Y%m%d-%H%M%S')}"
    if folder.exists():
        raise SafeFilesError(f"Backup folder {folder} already exists")
    sums: dict[str, str] = {}
    for path in files:
        if not _inside(path, root):
            raise SafeFilesError(f"{path} is not under {root}")
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        digest = sha256(path)
        _copy_verified(path, folder / relative, digest)
        sums[relative] = digest
    (folder / SUMS_FILE).write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())), encoding="utf-8"
    )
    return Backup(folder=folder, sums=sums)


@dataclass(frozen=True)
class MoveReport:
    backup: Backup
    moved: list[tuple[Path, Path, str]]  # (source, destination, sha256)


def move_verified(
    moves: Sequence[tuple[Path, Path]],
    root: Path,
    backup_root: Path,
    label: str,
    clock: Callable[[], datetime] = datetime.now,
) -> MoveReport:
    """Move each (source, destination) file: backup of every source first, then copy and
    verify every file, then delete the sources. Nothing is overwritten."""
    if not moves:
        raise SafeFilesError("Nothing to move")
    for source, target in moves:
        if not source.is_file():
            raise SafeFilesError(f"Not a file: {source}; nothing was changed")
        if target.exists():
            raise SafeFilesError(f"{target} already exists; nothing was changed")
    backup = backup_files([source for source, _ in moves], root, backup_root, label, clock)
    copied: list[tuple[Path, Path, str]] = []
    try:
        for source, target in moves:
            digest = sha256(source)
            _copy_verified(source, target, digest)
            copied.append((source, target, digest))
    except (OSError, SafeFilesError) as exc:
        for _, target, _ in copied:
            target.unlink(missing_ok=True)
        raise SafeFilesError(
            f"Move stopped, sources untouched, new copies removed ({exc}); backup: {backup.folder}"
        ) from exc
    for source, _, _ in copied:
        try:
            source.unlink()
        except OSError as exc:
            raise SafeFilesError(
                f"All copies are verified, but {source} could not be deleted ({exc}); delete "
                f"the old copies by hand. Backup: {backup.folder}"
            ) from exc
    return MoveReport(backup=backup, moved=copied)
