"""Optional end-to-end check with the real ffmpeg/ffprobe on a generated 1 s clip.

Skipped when ffmpeg or ffprobe is not on PATH (CI installs them).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from vienna_daily.ingest.probe import probe_file
from vienna_daily.ingest.proxy import build_proxy
from vienna_daily.ingest.safety import snapshot, verify_unchanged
from vienna_daily.ingest.settings import ProxySettings

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not available",
)


def test_real_probe_and_proxy(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    clip = source_dir / "test.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    before = snapshot([clip])
    info = probe_file(clip, 30)
    assert (info.width, info.height, info.fps, info.has_audio) == (640, 360, 30.0, True)
    settings = ProxySettings(height=180, crf=28, preset="veryfast", audio_bitrate="96k")
    output = tmp_path / "proxies" / "p.mp4"
    assert build_proxy(clip, info, output, settings, [source_dir], lambda p: probe_file(p, 30))
    proxy = probe_file(output, 30)
    assert (proxy.width, proxy.height, proxy.bit_depth) == (320, 180, 8)
    assert verify_unchanged(before) == 1


def test_real_proxy_drops_global_and_stream_metadata(tmp_path: Path) -> None:
    """Review check: no source metadata (e.g. location) reaches a proxy, global or per stream."""
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    clip = source_dir / "tagged.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=320x240:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-metadata",
            "location=+48.2082+016.3738/",
            "-metadata:s:v:0",
            "handler_name=SECRET_VIDEO_TAG",
            "-metadata:s:a:0",
            "handler_name=SECRET_AUDIO_TAG",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    info = probe_file(clip, 30)
    settings = ProxySettings(height=120, crf=28, preset="veryfast", audio_bitrate="96k")
    output = tmp_path / "proxies" / "p.mp4"
    build_proxy(clip, info, output, settings, [source_dir], lambda p: probe_file(p, 30))
    tags = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags:stream_tags",
            "-of",
            "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    ).stdout.decode()
    assert "48.2082" not in tags and "location" not in tags
    assert "SECRET_VIDEO_TAG" not in tags and "SECRET_AUDIO_TAG" not in tags
