"""Read-only guarantees for source folders.

Ingest must never write, rename, move or delete anything under a source folder:
- ensure_outside() refuses any output path inside (or equal to) a source folder;
- source files are only ever opened with mode "rb" (see index.fingerprint) or read by
  ffprobe/ffmpeg as inputs;
- snapshot() + verify_unchanged() compare size and mtime of every source file before and
  after a scan, and fail loudly on any change.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from vienna_daily.ingest.errors import IngestError, SourceChangedError, UnsafeOutputError


@dataclass(frozen=True)
class FileState:
    size: int
    mtime_ns: int


def _norm(path: Path) -> str:
    # resolve() makes the path absolute and follows links; normcase handles Windows case.
    return os.path.normcase(str(path.resolve()))


def is_inside(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` itself or anywhere below it."""
    target, root = _norm(path), _norm(folder).rstrip("\\/")
    return target == root or target.startswith(root + os.sep)


def ensure_outside(path: Path, sources: Sequence[Path]) -> Path:
    """Return `path` if it is outside every source folder; refuse otherwise."""
    for source in sources:
        if is_inside(path, source):
            raise UnsafeOutputError(
                f"Refusing to write {path}: it is inside the read-only source folder {source}"
            )
    return path


def list_source_files(sources: Sequence[Path], extensions: Iterable[str]) -> list[Path]:
    """Every file below the source folders with one of the extensions (case-insensitive)."""
    wanted = {e.lower() for e in extensions}
    files: list[Path] = []
    for source in sources:
        if not source.is_dir():
            raise IngestError(
                f"Source folder not found: {source} (set 'source' in config/ingest.yaml)"
            )
        files.extend(
            path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in wanted
        )
    return sorted(files, key=lambda p: str(p).lower())


def snapshot(files: Iterable[Path]) -> dict[Path, FileState]:
    states = {}
    for path in files:
        stat = path.stat()
        states[path] = FileState(stat.st_size, stat.st_mtime_ns)
    return states


def verify_unchanged(before: Mapping[Path, FileState]) -> int:
    """Re-check size + mtime of every file in `before`. Returns the number checked.

    Raises SourceChangedError listing every file that changed or vanished.
    """
    problems = []
    for path, old in before.items():
        try:
            stat = path.stat()
        except OSError:
            problems.append(f"{path}: missing after the scan")
            continue
        new = FileState(stat.st_size, stat.st_mtime_ns)
        if new != old:
            problems.append(
                f"{path}: size {old.size} -> {new.size}, mtime_ns {old.mtime_ns} -> {new.mtime_ns}"
            )
    if problems:
        raise SourceChangedError(
            "SOURCE FILES CHANGED DURING THE SCAN (sources must stay read-only): "
            + "; ".join(problems)
        )
    return len(before)
