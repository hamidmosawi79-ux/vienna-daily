"""Tests for vienna_daily.ingest.probe. ffprobe is mocked (no real process)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import (
    CORRUPT_STDERR,
    PROBE_1080P,
    PROBE_HLG_4K,
    PROBE_NO_AUDIO,
    completed,
    probe_json,
)

from vienna_daily.ingest.errors import IngestError, ProbeError
from vienna_daily.ingest.probe import (
    PROBE_ARGS,
    find_tool,
    parse_fps,
    parse_probe,
    probe_file,
    run_ffprobe,
)


@pytest.mark.parametrize(
    ("rate", "fps"),
    [
        ("60000/1001", 59.94),
        ("30000/1001", 29.97),
        ("30/1", 30.0),
        ("25", 25.0),
        ("0/0", None),
        ("0/1", None),
        ("", None),
        (None, None),
        ("abc", None),
    ],
)
def test_parse_fps(rate: str | None, fps: float | None) -> None:
    assert parse_fps(rate) == fps


def test_8bit_1080p_clip() -> None:
    info = parse_probe(PROBE_1080P)
    assert (info.width, info.height, info.fps, info.codec) == (1920, 1080, 59.94, "hevc")
    assert info.duration == 2012.6
    assert (info.bit_depth, info.is_10bit, info.is_hdr, info.is_4k) == (8, False, False, False)
    assert info.has_audio is True
    assert info.rotation == 0
    assert info.creation_time == "2026-11-10T07:26:03.000000Z"


def test_10bit_hlg_4k_clip() -> None:
    info = parse_probe(PROBE_HLG_4K)
    assert (info.width, info.height, info.fps) == (3840, 2160, 50.0)
    assert (info.bit_depth, info.is_10bit, info.is_hdr, info.is_4k) == (10, True, True, True)
    assert (info.color_transfer, info.color_primaries) == ("arib-std-b67", "bt2020")
    assert info.rotation == -90
    assert info.creation_time == ""


def test_clip_without_audio() -> None:
    info = parse_probe(PROBE_NO_AUDIO)
    assert info.has_audio is False
    assert info.duration == 12.5  # from the stream when the format has none
    assert info.bit_depth == 8
    assert info.rotation == 180  # from the legacy "rotate" tag


@pytest.mark.parametrize(
    ("pix_fmt", "raw", "depth"),
    [
        ("yuv420p10le", None, 10),
        ("yuv422p12be", None, 12),
        ("gray16le", None, 16),
        ("yuv420p", "10", 10),
        ("yuv420p", "junk", 8),
        ("yuv420p", None, 8),
    ],
)
def test_bit_depth(pix_fmt: str, raw: str | None, depth: int) -> None:
    stream: dict[str, Any] = {**PROBE_NO_AUDIO["streams"][0], "pix_fmt": pix_fmt}
    stream.pop("bits_per_raw_sample")
    if raw is not None:
        stream["bits_per_raw_sample"] = raw
    assert parse_probe({"streams": [stream], "format": {}}).bit_depth == depth


def test_hdr_pq_counts() -> None:
    stream = {**PROBE_NO_AUDIO["streams"][0], "color_transfer": "smpte2084"}
    assert parse_probe({"streams": [stream], "format": {}}).is_hdr


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"streams": [], "format": {}}, "no video stream"),
        ({"streams": [PROBE_1080P["streams"][3]], "format": {}}, "no video stream"),  # thumb only
        (
            {"streams": [{**PROBE_1080P["streams"][0]}], "format": {"duration": "N/A"}},
            "duration",
        ),
        ({"streams": [{"codec_type": "video", "duration": "1"}], "format": {}}, "width"),
        # Review fix: odd values are a per-file ProbeError, never a crashed scan.
        (
            {
                "streams": [{**PROBE_1080P["streams"][0], "width": "inf"}],
                "format": {"duration": "1"},
            },
            "no usable width",
        ),
        (
            {"streams": [{**PROBE_1080P["streams"][0]}], "format": {"duration": "nan"}},
            "no usable duration",
        ),
        (
            {
                "streams": [{**PROBE_1080P["streams"][0], "tags": {"rotate": "sideways"}}],
                "format": {"duration": "1"},
            },
            "unusable metadata",
        ),
        (
            {
                "streams": [
                    {
                        **PROBE_1080P["streams"][0],
                        "side_data_list": [{"rotation": "1e999"}],
                    }
                ],
                "format": {"duration": "1"},
            },
            "unusable metadata",
        ),
    ],
)
def test_unusable_probe_data(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ProbeError, match=message):
        parse_probe(data)


def test_run_ffprobe_command_and_result(tmp_path: Path) -> None:
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append((command, kwargs))
        return completed(stdout=probe_json(PROBE_1080P))

    clip = tmp_path / "a.mp4"
    info = probe_file(clip, 12.0, run=run, ffprobe="ffprobe.exe")
    assert info.codec == "hevc"
    command, kwargs = seen[0]
    assert command == ["ffprobe.exe", *PROBE_ARGS, str(clip)]
    assert PROBE_ARGS == ("-v", "error", "-show_format", "-show_streams", "-of", "json")
    assert kwargs == {"capture_output": True, "timeout": 12.0, "check": False}


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (completed(1, stderr=CORRUPT_STDERR), "Invalid data found when processing input"),
        (completed(1), "no output"),
        (completed(stdout=b"not json"), "invalid JSON"),
        (completed(stdout=b"[1, 2]"), "unexpected JSON"),
    ],
)
def test_run_ffprobe_failures(result: subprocess.CompletedProcess[bytes], message: str) -> None:
    with pytest.raises(ProbeError, match=message):
        run_ffprobe(Path("x.mp4"), 5, run=lambda *a, **k: result, ffprobe="ffprobe")


def test_run_ffprobe_timeout() -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    with pytest.raises(ProbeError, match="timed out after 5 s"):
        run_ffprobe(Path("x.mp4"), 5, run=run, ffprobe="ffprobe")


def test_find_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", lambda name: None)
    with pytest.raises(IngestError, match="ffprobe not found on PATH"):
        find_tool("ffprobe")
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", lambda name: f"C:/{name}")
    assert find_tool("ffmpeg") == "C:/ffmpeg"
    seen: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append(command)
        return completed(stdout=probe_json(PROBE_NO_AUDIO))

    run_ffprobe(Path("x.mp4"), 5, run=run)  # no ffprobe given: looked up on PATH
    assert seen[0][0] == "C:/ffprobe"
