"""Tests for vienna_daily.overlay.preview. ffmpeg/ffprobe are mocked; no video is needed."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vienna_daily.overlay import load_brand
from vienna_daily.overlay.preview import (
    DEFAULT_SAMPLES,
    Crop,
    PreviewError,
    build_previews,
    centre_crop,
    crop_filter,
    load_samples,
    main,
)

PREVIEW = "vienna_daily.overlay.preview"

# ---------------------------------------------------------------- crop math


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # DJI 1080p landscape -> 9:16: full height, width 1080*9/16 = 607.5 -> 606 (even)
        ((1920, 1080), Crop(606, 1080, 657, 0)),
        # 4K landscape
        ((3840, 2160), Crop(1214, 2160, 1313, 0)),
        # already 9:16: no crop
        ((1080, 1920), Crop(1080, 1920, 0, 0)),
        # taller than 9:16: trim top and bottom
        ((1080, 2400), Crop(1080, 1920, 0, 240)),
        # odd source sizes stay even and centred
        ((1001, 1001), Crop(562, 1000, 219, 0)),
    ],
)
def test_centre_crop(source: tuple[int, int], expected: Crop) -> None:
    crop = centre_crop(*source, 1080, 1920)
    assert crop == expected
    assert crop.width % 2 == 0 and crop.height % 2 == 0
    assert crop.x + crop.width <= source[0] and crop.y + crop.height <= source[1]
    # Aspect ratio within one pixel of 9:16.
    assert abs(crop.width * 1920 - crop.height * 1080) <= 2 * 1920


@pytest.mark.parametrize("source", [(0, 1080), (1920, -1), (1, 1)])
def test_centre_crop_rejects_bad_sizes(source: tuple[int, int]) -> None:
    with pytest.raises(PreviewError):
        centre_crop(*source, 1080, 1920)


def test_crop_filter() -> None:
    assert (
        crop_filter(Crop(606, 1080, 657, 0), 1080, 1920)
        == "crop=606:1080:657:0,scale=1080:1920:flags=lanczos"
    )


# ---------------------------------------------------------------- ffmpeg (mocked)


class FakeTools:
    """Stands in for ffprobe/ffmpeg and records every command."""

    def __init__(self, size: tuple[int, int] = (1920, 1080)) -> None:
        self.size = size
        self.commands: list[list[str]] = []
        self.probe_output: bytes | None = None
        self.frame_output: bytes | None = None
        self.fail = False

    def which(self, name: str) -> str | None:
        return f"C:/tools/{name}.exe"

    def run(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.commands.append(command)
        if self.fail:
            return subprocess.CompletedProcess(command, 1, b"", b"boom: bad input")
        if "ffprobe" in command[0]:
            default = {"streams": [{"width": self.size[0], "height": self.size[1]}]}
            out = self.probe_output or json.dumps(default).encode()
            return subprocess.CompletedProcess(command, 0, out, b"")
        if self.frame_output is not None:
            return subprocess.CompletedProcess(command, 0, self.frame_output, b"")
        buffer = io.BytesIO()
        Image.new("RGB", (1080, 1920), (40, 80, 120)).save(buffer, format="PNG")
        return subprocess.CompletedProcess(command, 0, buffer.getvalue(), b"")


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    fake = FakeTools()
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", fake.which)
    monkeypatch.setattr(f"{PREVIEW}.subprocess.run", fake.run)
    return fake


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return path


def test_build_previews_writes_one_png_per_sample(
    tools: FakeTools, video: Path, tmp_path: Path
) -> None:
    samples = load_samples(DEFAULT_SAMPLES)
    out = tmp_path / "preview"
    paths = build_previews(video, 12.5, out, load_brand(), samples)
    assert [p.name for p in paths] == [f"overlay_{name}.png" for name in samples]
    with Image.open(paths[0]) as image:
        assert image.size == (1080, 1920) and image.mode == "RGB"

    probe, extract = tools.commands
    assert probe[-1] == str(video)
    # Input is only read: the video path appears once, after -i; output goes to stdout.
    assert extract.count(str(video)) == 1
    assert extract[extract.index("-i") + 1] == str(video)
    assert extract[-1] == "-"
    assert extract[extract.index("-ss") + 1] == "12.500"
    assert extract[extract.index("-vf") + 1] == "crop=606:1080:657:0,scale=1080:1920:flags=lanczos"
    assert video.read_bytes() == b"not really a video"


def test_main_prints_paths(
    tools: FakeTools, video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--video", str(video), "--at", "3", "--out", str(tmp_path / "o")])
    assert code == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 5
    assert printed[0].endswith("overlay_short.png")


def test_main_reports_errors(
    tools: FakeTools, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--video", str(tmp_path / "missing.mp4"), "--at", "1", "--out", str(tmp_path)])
    assert code == 1
    assert "Video not found" in capsys.readouterr().err


def test_negative_time_is_rejected(tools: FakeTools, video: Path, tmp_path: Path) -> None:
    with pytest.raises(PreviewError, match="--at"):
        build_previews(video, -1, tmp_path, load_brand(), {})


def test_ffmpeg_failure_is_reported(tools: FakeTools, video: Path, tmp_path: Path) -> None:
    tools.fail = True
    with pytest.raises(PreviewError, match=r"ffprobe\.exe failed: boom: bad input"):
        build_previews(video, 1, tmp_path, load_brand(), {})


def test_unreadable_probe_output(tools: FakeTools, video: Path, tmp_path: Path) -> None:
    tools.probe_output = b'{"streams": []}'
    with pytest.raises(PreviewError, match="frame size"):
        build_previews(video, 1, tmp_path, load_brand(), {})


def test_no_frame_at_time(tools: FakeTools, video: Path, tmp_path: Path) -> None:
    tools.frame_output = b""
    with pytest.raises(PreviewError, match="No frame"):
        build_previews(video, 9999, tmp_path, load_brand(), {})


def test_missing_ffmpeg(monkeypatch: pytest.MonkeyPatch, video: Path, tmp_path: Path) -> None:
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", lambda name: None)
    with pytest.raises(PreviewError, match="ffprobe not found"):
        build_previews(video, 1, tmp_path, load_brand(), {})


def test_load_samples_errors(tmp_path: Path) -> None:
    with pytest.raises(PreviewError, match="not found"):
        load_samples(tmp_path / "none.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(PreviewError, match="must map"):
        load_samples(bad)
    bad.write_text("one:\n  english: Hi\n  colour: red\n", encoding="utf-8")
    with pytest.raises(PreviewError, match="Invalid sample"):
        load_samples(bad)
