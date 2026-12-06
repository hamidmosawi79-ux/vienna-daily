"""Move files safely: back up first, move file by file, verify every copy by SHA-256.

The rule for every operation that moves or replaces data (docs/EXTENDING.md, "Data folders"):

- never move or replace a whole folder; work per file;
- back up every file that is touched to a timestamped folder OUTSIDE the project first, and
  verify the backup (a SHA256SUMS file is written next to it); the backup folder appears
  under its final name only when it is complete;
- never overwrite: each destination is created exclusively (an existing file or symlink at
  that path stops the move), and a destination this move created is removed again if any
  step fails;
- a source is deleted only after ALL copies are verified and the source still has the
  checksum it had when it was copied.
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
STAGING_SUFFIX = ".incomplete"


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


def copy_exclusive(source: Path, target: Path, expected: str) -> None:
    """Create `target` exclusively (fails if anything, even a dangling symlink, is there),
    copy `source` into it and verify the checksum. On any failure after the target was
    created, the target is removed (it belongs to this operation)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = target.open("xb")
    except FileExistsError as exc:
        raise SafeFilesError(f"{target} already exists; it was not touched") from exc
    try:
        with handle, source.open("rb") as reader:
            shutil.copyfileobj(reader, handle, CHUNK)
        shutil.copystat(source, target)
        if sha256(target) != expected:
            raise SafeFilesError(f"Copy of {source} to {target} does not match")
    except BaseException:
        target.unlink(missing_ok=True)
        raise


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
    outside root. The folder is built as <name>.incomplete and renamed when complete; on any
    failure the incomplete folder is removed."""
    if _inside(backup_root, root):
        raise SafeFilesError(f"Backup folder {backup_root} must be outside {root}")
    folder = backup_root / f"{label}-{clock().strftime('%Y%m%d-%H%M%S')}"
    staging = folder.with_name(folder.name + STAGING_SUFFIX)
    if folder.exists() or staging.exists():
        raise SafeFilesError(f"Backup folder {folder} already exists")
    for path in files:
        if not _inside(path, root):
            raise SafeFilesError(f"{path} is not under {root}")
    sums: dict[str, str] = {}
    try:
        staging.mkdir(parents=True)
        for path in files:
            relative = path.resolve().relative_to(root.resolve()).as_posix()
            digest = sha256(path)
            copy_exclusive(path, staging / relative, digest)
            sums[relative] = digest
        (staging / SUMS_FILE).write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())),
            encoding="utf-8",
            newline="\n",  # LF only, on Windows too: plain `sha256sum -c` works
        )
        staging.rename(folder)
    except (OSError, SafeFilesError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise SafeFilesError(f"Backup failed ({exc}); nothing was changed") from exc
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
        if target.exists() or target.is_symlink():
            raise SafeFilesError(f"{target} already exists; nothing was changed")
    backup = backup_files([source for source, _ in moves], root, backup_root, label, clock)
    copied: list[tuple[Path, Path, str]] = []

    def undo(reason: str, cause: BaseException | None = None) -> SafeFilesError:
        for _, target, _ in copied:
            target.unlink(missing_ok=True)
        error = SafeFilesError(
            f"Move stopped, sources untouched, new copies removed ({reason}); "
            f"backup: {backup.folder}"
        )
        error.__cause__ = cause
        return error

    try:
        for source, target in moves:
            digest = backup.sums[source.resolve().relative_to(root.resolve()).as_posix()]
            copy_exclusive(source, target, digest)
            copied.append((source, target, digest))
    except (OSError, SafeFilesError) as exc:
        raise undo(str(exc), exc) from exc
    # A source written to while it was copied must not be deleted.
    for source, _, digest in copied:
        if sha256(source) != digest:
            raise undo(f"{source} changed during the move")
    for source, _, _ in copied:
        try:
            source.unlink()
        except OSError as exc:
            raise SafeFilesError(
                f"All copies are verified, but {source} could not be deleted ({exc}); delete "
                f"the old copies by hand. Backup: {backup.folder}"
            ) from exc
    return MoveReport(backup=backup, moved=copied)
