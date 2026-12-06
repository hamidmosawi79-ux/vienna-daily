"""ffprobe fixtures and fakes for the ingest tests. No real ffmpeg/ffprobe is used."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from vienna_daily.contracts import MediaInfo
from vienna_daily.ingest.probe import parse_probe
from vienna_daily.ingest.settings import IngestSettings, ProxySettings

GPS = "+48.2082+016.3738"  # must never reach the index

# 8-bit 1080p HEVC with audio, like the DJI files: thumbnail + data streams, GPS tags.
PROBE_1080P: dict[str, Any] = {
    "streams": [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": "hevc",
            "width": 1920,
            "height": 1080,
            "pix_fmt": "yuv420p",
            "r_frame_rate": "60000/1001",
            "color_transfer": "bt709",
            "color_primaries": "bt709",
            "tags": {"creation_time": "2026-11-10T07:26:03.000000Z", "location": GPS + "/"},
        },
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 1},
        {"index": 2, "codec_type": "data", "codec_name": "none", "tags": {"handler_name": "djmd"}},
        {
            "index": 3,
            "codec_type": "video",
            "codec_name": "mjpeg",
            "width": 1280,
            "height": 720,
            "disposition": {"attached_pic": 1},
        },
    ],
    "format": {
        "duration": "2012.600000",
        "tags": {
            "creation_time": "2026-11-10T07:26:03.000000Z",
            "location": GPS + "/",
            "com.apple.quicktime.location.ISO6709": GPS + "+170.000/",
        },
    },
}

# 10-bit HLG 4K, rotated.
PROBE_HLG_4K: dict[str, Any] = {
    "streams": [
        {
            "codec_type": "video",
            "codec_name": "hevc",
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p10le",
            "r_frame_rate": "50/1",
            "color_transfer": "arib-std-b67",
            "color_primaries": "bt2020",
            "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
        },
        {"codec_type": "audio", "codec_name": "aac"},
    ],
    "format": {"duration": "342.0"},
}

# No audio; bit depth only in bits_per_raw_sample; duration only on the stream.
PROBE_NO_AUDIO: dict[str, Any] = {
    "streams": [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1280,
            "height": 720,
            "pix_fmt": "yuv420p",
            "bits_per_raw_sample": "8",
            "r_frame_rate": "30/1",
            "duration": "12.5",
            "tags": {"rotate": "180"},
        }
    ],
    "format": {},
}

CORRUPT_STDERR = b"[mov,mp4] moov atom not found\nInvalid data found when processing input\n"

FIXTURES: dict[str, dict[str, Any]] = {
    "a_1080p.MP4": PROBE_1080P,
    "b_hlg4k.mov": PROBE_HLG_4K,
    "c_noaudio.mp4": PROBE_NO_AUDIO,
}


def make_settings(source: Path, height: int = 540) -> IngestSettings:
    return IngestSettings(
        source=source,
        extensions=(".mov", ".mp4"),
        probe_timeout=60.0,
        proxy=ProxySettings(height=height, crf=28, preset="veryfast", audio_bitrate="96k"),
    )


def write_sources(folder: Path) -> list[Path]:
    """Small fake source files (content differs per file), plus a corrupt one and a .txt."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (*FIXTURES, "d_corrupt.mp4"):
        path = folder / name
        path.write_bytes(name.encode() * 1000)
        paths.append(path)
    (folder / "notes.txt").write_text("not a video", encoding="utf-8")
    return paths


def fake_probe(calls: list[Path] | None = None) -> Callable[[Path], MediaInfo]:
    """probe(path) using FIXTURES by file name; a corrupt file raises like ffprobe would."""
    from vienna_daily.ingest.errors import ProbeError

    def probe(path: Path) -> MediaInfo:
        if calls is not None:
            calls.append(path)
        data = FIXTURES.get(path.name)
        if data is None:
            raise ProbeError("ffprobe failed: Invalid data found when processing input")
        return parse_probe(data)

    return probe


def completed(
    returncode: int = 0, stdout: bytes = b"", stderr: bytes = b""
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def probe_json(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data).encode()


def proxy_info(
    source: MediaInfo, height: int = 540, duration: float | None = None, fps: float | None = None
) -> MediaInfo:
    """What ffprobe would report for a good proxy of `source` (at most 30 fps)."""
    return MediaInfo(
        duration=source.duration if duration is None else duration,
        width=round(source.width * height / source.height / 2) * 2,
        height=height,
        fps=min(source.fps or 30.0, 30.0) if fps is None else fps,
        codec="h264",
        pix_fmt="yuv420p",
        bit_depth=8,
        color_transfer="",
        color_primaries="",
        rotation=0,
        has_audio=source.has_audio,
        creation_time="",
    )
