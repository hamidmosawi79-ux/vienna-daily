"""Create-only platform folders for the finished render profiles."""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from vienna_daily.contracts.publish import PLATFORM_NAME
from vienna_daily.contracts.render import PROFILE_NAME

_PLATFORM = re.compile(PLATFORM_NAME)
_PROFILE = re.compile(PROFILE_NAME)
_CLIP_ID = re.compile(r"^daily_fact_[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class OutputError(Exception):
    """The platform output package could not be created safely."""


def check_platform_destinations(output_dir: Path, clip_id: str, platforms: Sequence[str]) -> None:
    """Refuse an invalid or existing per-platform clip directory before rendering."""
    if _CLIP_ID.fullmatch(clip_id) is None:
        raise OutputError(f"invalid clip id: {clip_id!r}")
    if not platforms or len(set(platforms)) != len(platforms):
        raise OutputError("platforms must be a non-empty list without duplicates")
    if any(_PLATFORM.fullmatch(platform) is None for platform in platforms):
        raise OutputError("invalid platform directory name")
    if output_dir.exists() and not output_dir.is_dir():
        raise OutputError(f"output path is not a directory: {output_dir}")
    try:
        for platform in platforms:
            platform_dir = output_dir / platform
            if platform_dir.is_symlink() or platform_dir.is_junction():
                raise OutputError(f"platform output path must not be a link: {platform_dir}")
            if platform_dir.exists() and not platform_dir.is_dir():
                raise OutputError(f"platform output path is not a directory: {platform_dir}")
            clip_dir = platform_dir / clip_id
            if clip_dir.exists() or clip_dir.is_symlink() or clip_dir.is_junction():
                raise OutputError(f"platform clip output already exists: {clip_dir}")
    except OSError as exc:
        raise OutputError(f"cannot inspect platform output paths in {output_dir}: {exc}") from exc


def distribute_profile_videos(
    videos: Mapping[str, Path],
    output_dir: Path,
    clip_id: str,
    platforms: Sequence[str],
) -> dict[str, dict[str, Path]]:
    """Copy each finished profile into every platform's create-only clip folder."""
    if not videos:
        raise OutputError("there are no rendered profiles to distribute")
    if any(_PROFILE.fullmatch(profile) is None for profile in videos):
        raise OutputError("invalid render profile name")
    missing = [profile for profile, path in videos.items() if not path.is_file()]
    if missing:
        raise OutputError(f"rendered profile files not found: {', '.join(sorted(missing))}")
    check_platform_destinations(output_dir, clip_id, platforms)

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{clip_id}-", dir=output_dir) as folder:
            staging = Path(folder)
            for platform in platforms:
                staged_clip = staging / platform / clip_id
                staged_clip.mkdir(parents=True)
                for profile, source in videos.items():
                    shutil.copy2(source, staged_clip / f"{profile}.mp4")

            check_platform_destinations(output_dir, clip_id, platforms)
            committed: list[tuple[Path, Path]] = []
            try:
                for platform in platforms:
                    staged_clip = staging / platform / clip_id
                    destination = output_dir / platform / clip_id
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    staged_clip.rename(destination)
                    committed.append((destination, staged_clip))
            except OSError as exc:
                rollback_errors: list[str] = []
                for destination, staged_clip in reversed(committed):
                    try:
                        staged_clip.parent.mkdir(parents=True, exist_ok=True)
                        destination.rename(staged_clip)
                    except OSError as rollback_exc:
                        rollback_errors.append(f"{destination}: {rollback_exc}")
                detail = f"cannot finalize platform outputs: {exc}"
                if rollback_errors:
                    detail += "; rollback failed: " + "; ".join(rollback_errors)
                raise OutputError(detail) from exc
    except OutputError:
        raise
    except OSError as exc:
        raise OutputError(f"cannot create platform outputs under {output_dir}: {exc}") from exc

    return {
        platform: {
            profile: output_dir / platform / clip_id / f"{profile}.mp4" for profile in videos
        }
        for platform in platforms
    }
