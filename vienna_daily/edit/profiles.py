"""Output profiles: load config/render.yaml, give ffmpeg the encoding of a profile, and check
with ffprobe that a finished file is exactly what its profile says.

    profiles = load_render_profiles()
    args = encode_args(profiles["vertical_9x16"])     # after ffmpeg's inputs and filters
    problems = verify_output(path, profiles["vertical_9x16"])   # [] when the file matches

encode_args() does not scale: frames must already have the profile's size (we never
upscale; Stage 7 composes them). verify_output() is the gate after every render. It checks
exactly these properties:
- video: codec and H.264 profile, pixel format, size, square pixels (SAR 1:1), constant
  frame rate, and the x264 rate control actually used (bitrate / maxrate / bufsize, read
  from the encoder settings x264 writes into the stream; h264_qsv writes none, so its
  average video bitrate must stay under maxrate);
- audio: AAC, sample rate, channels, and the whole file's average bitrate within 15 % of the
  target (AAC varies with the content: a track that is silent throughout fails, which a
  finished video should not have);
- container: an MP4 brand in the ftyp box (not QuickTime), faststart (moov before mdat),
  and the duration within the profile's range (check_duration=False for short test clips).
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

from vienna_daily.contracts import ContractError, validate
from vienna_daily.contracts.publish import PLATFORM_NAME
from vienna_daily.contracts.render import RenderProfile, rate_bits
from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade
from vienna_daily.core.media_tools import Runner, ToolError, find_tool

DEFAULT_RENDER = PROJECT_ROOT / "config" / "render.yaml"
PROBE_TIMEOUT = 60.0  # seconds
RATE_TOLERANCE = 0.0005  # relative; 30/1 vs 30000/1001 differ by 0.1 %: still told apart
AUDIO_BITRATE_TOLERANCE = 0.15  # AAC is not exactly constant: +-15 % of the target
QSV_MAXRATE_TOLERANCE = 0.05  # QSV writes no settings: its average may not pass maxrate + 5 %
MP4_BRANDS = frozenset({"isom", "iso2", "iso4", "iso5", "iso6", "mp41", "mp42"})
_X264_SETTING = re.compile(rb"\b(bitrate|vbv_maxrate|vbv_bufsize)=(\d+)")


class RenderProfileError(Exception):
    """config/render.yaml is invalid."""


def parse_render_profiles(
    data: Mapping[str, Any], where: str = "render.yaml"
) -> Mapping[str, RenderProfile]:
    data = upgrade("render", data, RenderProfileError, where)
    # video: the chain's settings (render/chain.py VideoSettings, read there)
    check_keys(data, ("profiles", "video", "output"), "", RenderProfileError, "render.yaml")
    raw = data.get("profiles")
    if not isinstance(raw, Mapping) or not raw:
        raise RenderProfileError(f"{where}: 'profiles' must map profile names to settings")
    profiles = {}
    for name, settings in raw.items():
        if not isinstance(settings, Mapping):
            raise RenderProfileError(f"{where}: profile {name!r} must be a mapping")
        try:
            profiles[name] = validate(
                RenderProfile, {"name": name, **settings}, f"{where} profile {name!r}"
            )
        except ContractError as exc:
            raise RenderProfileError(str(exc)) from None
    _parse_render_platforms(data, where)
    return MappingProxyType(profiles)


def _parse_render_platforms(data: Mapping[str, Any], where: str) -> tuple[str, ...]:
    raw = data.get("output")
    if not isinstance(raw, Mapping):
        raise RenderProfileError(f"{where}: 'output' must be a mapping")
    check_keys(raw, ("platforms",), "output.", RenderProfileError, "render.yaml")
    platforms = raw.get("platforms")
    if not isinstance(platforms, list) or not platforms:
        raise RenderProfileError(f"{where}: 'output.platforms' must be a non-empty list")
    if any(not isinstance(name, str) or re.fullmatch(PLATFORM_NAME, name) is None
           for name in platforms):  # fmt: skip
        raise RenderProfileError(f"{where}: output platform names must match {PLATFORM_NAME}")
    if len(set(platforms)) != len(platforms):
        raise RenderProfileError(f"{where}: output.platforms must not contain duplicates")
    return tuple(platforms)


def parse_render_platforms(data: Mapping[str, Any], where: str = "render.yaml") -> tuple[str, ...]:
    data = upgrade("render", data, RenderProfileError, where)
    check_keys(data, ("profiles", "video", "output"), "", RenderProfileError, "render.yaml")
    return _parse_render_platforms(data, where)


def load_render_profiles(path: Path | str | None = None) -> Mapping[str, RenderProfile]:
    path = Path(path) if path else DEFAULT_RENDER
    return parse_render_profiles(read_yaml(path, "Render", RenderProfileError), path.name)


def load_render_platforms(path: Path | str | None = None) -> tuple[str, ...]:
    path = Path(path) if path else DEFAULT_RENDER
    return parse_render_platforms(read_yaml(path, "Render", RenderProfileError), path.name)


def encode_args(profile: RenderProfile) -> list[str]:
    """ffmpeg output options for `profile` (put them after the inputs and filters)."""
    return [
        *("-c:v", "libx264", "-profile:v", profile.video_profile, "-pix_fmt", profile.pix_fmt),
        *("-r", profile.fps, "-fps_mode", "cfr"),
        *("-b:v", profile.video_bitrate, "-maxrate", profile.maxrate, "-bufsize", profile.bufsize),
        *("-c:a", "aac", "-ar", str(profile.sample_rate), "-ac", str(profile.channels)),
        *("-b:a", profile.audio_bitrate),
        *("-movflags", "+faststart", "-f", profile.container),
    ]


def top_level_boxes(path: Path) -> list[str]:
    """Types of the top-level boxes of an MP4 file, in file order (e.g. ftyp, moov, mdat)."""
    boxes = []
    with path.open("rb") as handle:
        size_total = path.stat().st_size
        offset = 0
        while offset + 8 <= size_total:
            handle.seek(offset)
            header = handle.read(16)
            size = int.from_bytes(header[:4], "big")
            boxes.append(header[4:8].decode("latin-1"))
            if size == 1:  # 64-bit size follows the type
                size = int.from_bytes(header[8:16], "big")
            elif size == 0:  # box runs to the end of the file
                break
            if size < 8:
                raise ValueError(f"broken MP4 box at byte {offset}")
            offset += size
    return boxes


def major_brand(path: Path) -> str:
    """The major brand of the file's leading ftyp box ("isom" for MP4, "qt  " for QuickTime),
    or "" if the file does not start with one."""
    with path.open("rb") as handle:
        header = handle.read(12)
    return header[8:12].decode("latin-1") if header[4:8] == b"ftyp" else ""


def x264_settings(path: Path) -> dict[str, int]:
    """bitrate / vbv_maxrate / vbv_bufsize (kbit/s) from the settings x264 writes into the
    stream (an SEI message near the start). Empty if the stream has none."""
    with path.open("rb") as handle:
        data = handle.read(4 * 1024 * 1024)
    start = data.find(b"x264 - core")
    if start < 0:
        return {}
    text = data[start : start + 4096]
    return {key.decode(): int(value) for key, value in _X264_SETTING.findall(text)}


def probe(path: Path, run: Runner = subprocess.run) -> dict[str, Any]:
    command = [
        find_tool("ffprobe"),
        *("-v", "error", "-show_streams", "-show_format", "-of", "json"),
        str(path),
    ]
    try:
        result = run(command, capture_output=True, timeout=PROBE_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise ToolError(f"ffprobe timed out after {PROBE_TIMEOUT:.0f} s on {path}") from None
    if result.returncode != 0:
        raise ToolError(f"ffprobe failed on {path} (exit code {result.returncode})")
    data: dict[str, Any] = json.loads(result.stdout)
    return data


def _stream(info: Mapping[str, Any], kind: str) -> Mapping[str, Any] | None:
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == kind]
    return streams[0] if len(streams) == 1 else None


def check_probe(
    info: Mapping[str, Any], profile: RenderProfile, check_duration: bool = True
) -> list[str]:
    """What in ffprobe's `info` differs from `profile` (empty: it matches)."""
    problems: list[str] = []

    def expect(what: str, got: Any, want: Any) -> None:
        if got != want:
            problems.append(f"{what} is {got!r}, the profile needs {want!r}")

    def expect_rate(what: str, got: Any, profile: RenderProfile) -> None:
        """ffprobe's rate as a fraction, within RATE_TOLERANCE of the profile's (an encoder
        may write 30000/1001 as e.g. 2997/100 in the average)."""
        try:
            value = Fraction(str(got))
        except (ValueError, ZeroDivisionError):
            value = Fraction(0)
        if abs(value - profile.frame_rate) > profile.frame_rate * RATE_TOLERANCE:
            problems.append(f"{what} is {got!r}, the profile needs {profile.fps!r}")

    video, audio = _stream(info, "video"), _stream(info, "audio")
    if video is None:
        problems.append("needs exactly one video stream")
    else:
        expect("video codec", video.get("codec_name"), profile.video_codec)
        expect("H.264 profile", str(video.get("profile", "")).lower(), profile.video_profile)
        expect("pixel format", video.get("pix_fmt"), profile.pix_fmt)
        expect("size", (video.get("width"), video.get("height")), (profile.width, profile.height))
        expect("sample aspect ratio", video.get("sample_aspect_ratio", "1:1"), "1:1")
        expect_rate("frame rate", video.get("r_frame_rate"), profile)
        expect_rate("average frame rate (constant rate)", video.get("avg_frame_rate"), profile)
    if audio is None:
        problems.append("needs exactly one audio stream")
    else:
        expect("audio codec", audio.get("codec_name"), profile.audio_codec)
        expect("sample rate", audio.get("sample_rate"), str(profile.sample_rate))
        expect("channels", audio.get("channels"), profile.channels)
        target = rate_bits(profile.audio_bitrate)
        got = int(audio.get("bit_rate") or 0)
        if abs(got - target) > target * AUDIO_BITRATE_TOLERANCE:
            problems.append(f"audio bitrate is {got} bit/s, the profile needs about {target}")
    names = str(info.get("format", {}).get("format_name", "")).split(",")
    if profile.container not in names:
        problems.append(f"container is {names}, the profile needs {profile.container}")
    if check_duration:
        try:
            seconds = float(info.get("format", {}).get("duration"))
        except (TypeError, ValueError):
            seconds = -1.0
        if not profile.min_seconds <= seconds <= profile.max_seconds:
            problems.append(
                f"duration is {seconds:.1f} s, the profile needs "
                f"{profile.min_seconds:g}-{profile.max_seconds:g} s"
            )
    return problems


def check_qsv_rate(info: Mapping[str, Any], profile: RenderProfile) -> list[str]:
    """QSV writes no rate settings into the stream (x264 does), so its rate control is checked
    by the result: the video's average bitrate must be known and stay under the profile's
    maxrate (+ QSV_MAXRATE_TOLERANCE). A lower average is allowed: simple pictures need less."""
    video = _stream(info, "video")
    try:
        got = int((video or {}).get("bit_rate") or 0)
    except (TypeError, ValueError):
        got = 0
    if got <= 0:
        return ["h264_qsv video bitrate is unknown: rate control cannot be checked"]
    limit = rate_bits(profile.maxrate) * (1 + QSV_MAXRATE_TOLERANCE)
    if got > limit:
        return [f"h264_qsv video bitrate is {got} bit/s, above the profile's maxrate "
                f"{profile.maxrate} (+{QSV_MAXRATE_TOLERANCE:.0%})"]  # fmt: skip
    return []


def check_file(
    path: Path,
    profile: RenderProfile,
    encoder: str | None = None,
) -> list[str]:
    """What only the file itself shows: the MP4 brand, faststart and the x264 rate control."""
    problems: list[str] = []
    brand = major_brand(path)
    if brand not in MP4_BRANDS:
        problems.append(f"major brand is {brand!r}: not an MP4 file (QuickTime?)")
    boxes = top_level_boxes(path)
    if "moov" not in boxes or "mdat" not in boxes:
        problems.append(f"not a complete MP4 (top-level boxes: {boxes})")
    elif boxes.index("moov") > boxes.index("mdat"):
        problems.append("moov is after mdat: not faststart")
    if encoder != "h264_qsv":
        settings = x264_settings(path)
        want = {
            "bitrate": rate_bits(profile.video_bitrate) // 1000,
            "vbv_maxrate": rate_bits(profile.maxrate) // 1000,
            "vbv_bufsize": rate_bits(profile.bufsize) // 1000,
        }
        for key, value in want.items():
            if settings.get(key) != value:
                problems.append(f"x264 {key} is {settings.get(key)}, the profile needs {value}")
    return problems


def verify_output(
    path: Path,
    profile: RenderProfile,
    run: Runner = subprocess.run,
    check_duration: bool = True,
    encoder: str | None = None,
) -> list[str]:
    """How the file at `path` differs from `profile` in the properties listed in the module
    docstring; empty when it matches them all."""
    info = probe(path, run)
    problems = check_probe(info, profile, check_duration) + check_file(path, profile, encoder)
    if encoder == "h264_qsv":
        problems += check_qsv_rate(info, profile)
    return problems
