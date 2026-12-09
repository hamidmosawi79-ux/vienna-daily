from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from vienna_daily.edit.profiles import load_render_platforms
from vienna_daily.render.outputs import OutputError, distribute_profile_videos

CLIP_ID = "daily_fact_2026-12-08"


def test_each_profile_is_copied_into_every_platform_clip_folder(tmp_path: Path) -> None:
    source = tmp_path / "work"
    source.mkdir()
    wide, vertical = source / "long_16x9.mp4", source / "vertical_9x16.mp4"
    wide.write_bytes(b"horizontal video")
    vertical.write_bytes(b"vertical video")
    output_dir = tmp_path / "output"
    profiles = {"long_16x9": wide, "vertical_9x16": vertical}

    outputs = distribute_profile_videos(profiles, output_dir, CLIP_ID, load_render_platforms())

    assert set(outputs) == {"youtube", "instagram", "tiktok", "facebook"}
    for files in outputs.values():
        assert set(files) == set(profiles)
        assert files["long_16x9"].read_bytes() == b"horizontal video"
        assert files["vertical_9x16"].read_bytes() == b"vertical video"
        assert files["long_16x9"].parent == files["vertical_9x16"].parent
        assert files["long_16x9"].parent.name == CLIP_ID


def test_existing_clip_folder_is_not_overwritten_or_partially_created(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"rendered")
    output_dir = tmp_path / "output"
    existing = output_dir / "youtube" / CLIP_ID
    existing.mkdir(parents=True)
    sentinel = existing / "keep.txt"
    sentinel.write_text("existing output", encoding="utf-8")

    with pytest.raises(OutputError, match="already exists"):
        distribute_profile_videos(
            {"long_16x9": source},
            output_dir,
            CLIP_ID,
            load_render_platforms(),
        )

    assert sentinel.read_text(encoding="utf-8") == "existing output"
    assert not (output_dir / "instagram" / CLIP_ID).exists()


def test_platform_link_cannot_redirect_outputs_outside_the_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"rendered")
    output_dir = tmp_path / "output"
    platform_dir = output_dir / "youtube"
    platform_dir.mkdir(parents=True)
    real_is_symlink = Path.is_symlink

    def is_symlink(path: Path) -> bool:
        return path == platform_dir or real_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", is_symlink)

    with pytest.raises(OutputError, match="platform output path must not be a link"):
        distribute_profile_videos(
            {"long_16x9": source},
            output_dir,
            CLIP_ID,
            ("youtube",),
        )

    assert not (platform_dir / CLIP_ID).exists()


def test_platform_link_added_while_staging_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"rendered")
    output_dir = tmp_path / "output"
    platform_dir = output_dir / "youtube"
    linked = False
    real_is_symlink = Path.is_symlink
    real_copy2 = shutil.copy2

    def is_symlink(path: Path) -> bool:
        return (linked and path == platform_dir) or real_is_symlink(path)

    def copy_and_link(src: Path, dst: Path) -> Path | str:
        nonlocal linked
        result = real_copy2(src, dst)
        linked = True
        return result

    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    monkeypatch.setattr("vienna_daily.render.outputs.shutil.copy2", copy_and_link)

    with pytest.raises(OutputError, match="platform output path must not be a link"):
        distribute_profile_videos(
            {"long_16x9": source},
            output_dir,
            CLIP_ID,
            ("youtube",),
        )

    assert not (platform_dir / CLIP_ID).exists()


def test_missing_rendered_profile_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(OutputError, match="rendered profile files not found"):
        distribute_profile_videos(
            {"long_16x9": tmp_path / "missing.mp4"},
            tmp_path / "output",
            CLIP_ID,
            ("youtube",),
        )
