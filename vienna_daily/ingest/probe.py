"""Read media facts with ffprobe (read only) and turn them into a typed MediaInfo.

Only the fields listed in MediaInfo are kept. Container/stream tags are NOT copied, so GPS and
other location metadata (e.g. "location", "com.apple.quicktime.location.ISO6709") never reach
the index.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from vienna_daily.ingest.errors import IngestError, ProbeError
from vienna_daily.overlay.preview import PreviewError
from vienna_daily.overlay.preview import _tool as _find_on_path  # Stage 3's ffmpeg lookup

PROBE_ARGS = ("-v", "error", "-show_format", "-show_streams", "-of", "json")
HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})  # HLG, PQ

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]  # subprocess.run-compatible


def find_tool(name: str) -> str:
    """Full path of ffmpeg/ffprobe on PATH (reuses the overlay preview lookup)."""
    try:
        return _find_on_path(name)
    except PreviewError as exc:
        raise IngestError(str(exc)) from None


@dataclass(frozen=True)
class MediaInfo:
    duration: float  # seconds
    width: int
    height: int
    fps: float | None  # from r_frame_rate
    codec: str
    pix_fmt: str
    bit_depth: int
    color_transfer: str
    color_primaries: str
    rotation: int  # degrees, as reported (0 if none)
    has_audio: bool
    creation_time: str  # as reported by the container ("" if none)

    @property
    def is_10bit(self) -> bool:
        return self.bit_depth >= 10

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in HDR_TRANSFERS

    @property
    def is_4k(self) -> bool:
        return max(self.width, self.height) >= 3840


def parse_fps(rate: str | None) -> float | None:
    """'60000/1001' -> 59.94; '30/1' -> 30.0; '0/0', '', None or junk -> None."""
    if not rate:
        return None
    try:
        value = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        return None
    return round(float(value), 3) if value > 0 else None


def _bit_depth(stream: Mapping[str, Any]) -> int:
    pix_fmt = str(stream.get("pix_fmt", ""))
    for depth in (16, 12, 10):
        if (
            f"p{depth}" in pix_fmt
            or pix_fmt.endswith(f"{depth}le")
            or pix_fmt.endswith(f"{depth}be")
        ):
            return depth
    raw = stream.get("bits_per_raw_sample")
    try:
        return int(raw) if raw else 8
    except (TypeError, ValueError):
        return 8


def _rotation(stream: Mapping[str, Any]) -> int:
    for side in stream.get("side_data_list") or []:
        if isinstance(side, Mapping) and "rotation" in side:
            return int(float(side["rotation"]))
    rotate = (stream.get("tags") or {}).get("rotate")
    return int(float(rotate)) if rotate else 0


def _number(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProbeError(f"ffprobe reported no usable {what}") from None
    if not math.isfinite(number):
        raise ProbeError(f"ffprobe reported no usable {what}")
    return number


def parse_probe(data: Mapping[str, Any]) -> MediaInfo:
    """MediaInfo from ffprobe JSON. Raises ProbeError if there is no real video stream or
    a value cannot be read (so one odd file is recorded as an error, not a crashed scan)."""
    try:
        return _parse_probe(data)
    except (TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise ProbeError(f"ffprobe reported unusable metadata: {exc}") from None


def _parse_probe(data: Mapping[str, Any]) -> MediaInfo:
    streams = [s for s in data.get("streams") or [] if isinstance(s, Mapping)]
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ProbeError("no video stream")
    fmt = data.get("format") or {}
    duration = fmt.get("duration", video.get("duration"))
    return MediaInfo(
        duration=_number(duration, "duration"),
        width=int(_number(video.get("width"), "width")),
        height=int(_number(video.get("height"), "height")),
        fps=parse_fps(video.get("r_frame_rate")),
        codec=str(video.get("codec_name", "")),
        pix_fmt=str(video.get("pix_fmt", "")),
        bit_depth=_bit_depth(video),
        color_transfer=str(video.get("color_transfer", "")),
        color_primaries=str(video.get("color_primaries", "")),
        rotation=_rotation(video),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        creation_time=str(
            (fmt.get("tags") or {}).get("creation_time")
            or (video.get("tags") or {}).get("creation_time")
            or ""
        ),
    )


def run_ffprobe(
    path: Path, timeout: float, run: Runner = subprocess.run, ffprobe: str | None = None
) -> dict[str, Any]:
    """Raw ffprobe JSON for `path` (the file is only read)."""
    command = [ffprobe or find_tool("ffprobe"), *PROBE_ARGS, str(path)]
    try:
        result = run(command, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise ProbeError(f"ffprobe timed out after {timeout:.0f} s") from None
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise ProbeError(f"ffprobe failed: {message[-1] if message else 'no output'}")
    try:
        data = json.loads(result.stdout)
    except ValueError:
        raise ProbeError("ffprobe returned invalid JSON") from None
    if not isinstance(data, dict):
        raise ProbeError("ffprobe returned unexpected JSON")
    return data


def probe_file(
    path: Path, timeout: float, run: Runner = subprocess.run, ffprobe: str | None = None
) -> MediaInfo:
    return parse_probe(run_ffprobe(path, timeout, run, ffprobe))
