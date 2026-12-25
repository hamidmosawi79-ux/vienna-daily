"""vienna_daily.edit.profiles: config/render.yaml, the ffmpeg encoding of a profile, and the
ffprobe gate that a finished file is exactly its profile.

The real-ffmpeg tests encode a short test clip in every profile and verify it. They skip
when ffmpeg/ffprobe are missing, unless VIENNA_REQUIRE_FFMPEG=1 (set in CI), where a
missing ffmpeg fails instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.contracts import RenderProfile
from vienna_daily.contracts.render import rate_bits
from vienna_daily.core.media_tools import ToolError
from vienna_daily.edit.profiles import (
    RenderProfileError,
    check_file,
    check_probe,
    check_qsv_rate,
    encode_args,
    load_render_platforms,
    load_render_profiles,
    major_brand,
    parse_render_platforms,
    parse_render_profiles,
    probe,
    top_level_boxes,
    verify_output,
    x264_settings,
)

PROFILES = load_render_profiles()
VERTICAL = PROFILES["vertical_9x16"]
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
REQUIRED = os.environ.get("VIENNA_REQUIRE_FFMPEG") == "1"


def needs_ffmpeg() -> None:
    if HAVE_FFMPEG:
        return
    if REQUIRED:
        pytest.fail("VIENNA_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe are not on PATH")
    pytest.skip("ffmpeg/ffprobe not available")


def settings(**change: Any) -> dict[str, Any]:
    base = {
        "width": 1080,
        "height": 1920,
        "min_seconds": 45,
        "max_seconds": 60,
        "fps": "30000/1001",
        "video_bitrate": "12M",
        "maxrate": "12M",
        "bufsize": "24M",
        "audio_bitrate": "192k",
        "safe_zone": {"top": 250, "bottom": 480, "left": 90, "right": 160},
    }
    return {**base, **change}


def test_the_project_profiles() -> None:
    assert sorted(PROFILES) == ["long_16x9", "vertical_9x16"]
    long = PROFILES["long_16x9"]
    assert (long.width, long.height, long.min_seconds, long.max_seconds) == (1920, 1080, 150, 210)
    assert (VERTICAL.width, VERTICAL.height) == (1080, 1920)
    for profile in PROFILES.values():
        assert (profile.video_codec, profile.video_profile, profile.pix_fmt) == (
            "h264",
            "high",
            "yuv420p",
        )
        assert (profile.fps, profile.video_bitrate, profile.maxrate, profile.bufsize) == (
            "30000/1001",
            "11M",
            "12M",
            "24M",
        )
        assert (profile.audio_codec, profile.sample_rate, profile.channels) == ("aac", 48000, 2)
        assert profile.audio_bitrate == "192k"
        assert (profile.container, profile.faststart) == ("mp4", True)
        assert profile.encoders == ("h264_qsv", "libx264")
    assert (VERTICAL.safe_zone.bottom, VERTICAL.safe_zone.right, VERTICAL.text.whole) == (
        480,
        160,
        True,
    )
    assert (long.safe_zone.top, long.safe_zone.left) == (54, 96)
    assert (long.text.head_seconds, long.text.tail_seconds) == (30, 20)
    assert load_render_platforms() == ("youtube", "instagram", "tiktok", "facebook")


@pytest.mark.parametrize(
    ("platforms", "message"),
    [
        ([], "non-empty list"),
        (["youtube", "youtube"], "must not contain duplicates"),
        (["../other"], "platform names"),
        (["YouTube"], "platform names"),
    ],
)
def test_invalid_platform_output_settings_are_refused(platforms: list[str], message: str) -> None:
    with pytest.raises(RenderProfileError, match=message):
        parse_render_platforms({"config_version": 3, "output": {"platforms": platforms}})


def test_render_v2_config_migrates_to_default_platforms() -> None:
    assert parse_render_platforms({"config_version": 2}) == (
        "youtube",
        "instagram",
        "tiktok",
        "facebook",
    )


def test_encode_args() -> None:
    assert encode_args(VERTICAL) == [
        *("-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p"),
        *("-r", "30000/1001", "-fps_mode", "cfr"),
        *("-b:v", "11M", "-maxrate", "12M", "-bufsize", "24M"),
        *("-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"),
        *("-movflags", "+faststart", "-f", "mp4"),
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"width": 1081}, "multiple of 2"),
        ({"video_bitrate": "12 Mbit"}, "must be a bitrate"),
        ({"maxrate": "8M"}, "maxrate is below video_bitrate"),
        ({"bufsize": "6M"}, "bufsize is below maxrate"),
        ({"max_seconds": 30}, "max_seconds is less than min_seconds"),
        ({"video_codec": "hevc"}, "video_codec"),
        ({"pix_fmt": "yuv444p"}, "pix_fmt"),
        ({"faststart": False}, "faststart"),
        ({"channels": 1}, "channels"),
        ({"crf": 18}, "crf"),
        ({"fps": 30}, "fps"),
        ({"fps": "30/0"}, "fps"),
        ({"fps": "600/2"}, "between 1 and 120"),
        ({"fps": "60/2"}, "must be reduced: 30/1"),
        ({"text": {"head_seconds": 30, "tail_seconds": 20}}, "longer than min_seconds"),
        ({"encoders": []}, "encoders"),
        ({"encoders": ["libx264", "libx264"]}, "must not repeat"),
        ({"encoders": ["nvenc"]}, "encoders"),
        ({"safe_zone": {"top": 1000, "bottom": 920, "left": 0, "right": 0}}, "no room"),
        ({"safe_zone": {"top": 0, "bottom": 0, "left": 600, "right": 480}}, "no room"),
        ({"safe_zone": None}, "safe_zone"),
        ({"text": {"head_seconds": 30}}, "both"),
        ({"text": {"head_seconds": 0, "tail_seconds": 0}}, "never show"),
    ],
)
def test_invalid_profiles_are_refused(change: dict[str, Any], message: str) -> None:
    data = {"config_version": 2, "profiles": {"vertical_9x16": settings(**change)}}
    with pytest.raises(RenderProfileError, match=message):
        parse_render_profiles(data)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"config_version": 2, "profiles": {}}, "'profiles' must map"),
        ({"config_version": 2, "profiles": {"x": [1]}}, "must be a mapping"),
        ({"config_version": 2, "profiles": {"Bad Name": settings()}}, "name"),
        ({"config_version": 2, "profile": {}}, "'profile'"),
        ({"config_version": 4}, "config_version 4"),
    ],
)
def test_invalid_render_yaml_is_refused(data: dict[str, Any], message: str) -> None:
    with pytest.raises(RenderProfileError, match=message):
        parse_render_profiles(data)


def test_load_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "render.yaml"
    path.write_text("config_version: 2\nprofiles:\n  p: {}\n", encoding="utf-8")
    with pytest.raises(RenderProfileError, match="profile 'p'"):
        load_render_profiles(path)


# ---------------------------------------------------------------------- the ffprobe gate


def good_probe(profile: RenderProfile) -> dict[str, Any]:
    return {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "profile": "High",
                "pix_fmt": "yuv420p",
                "width": profile.width,
                "height": profile.height,
                "r_frame_rate": "30000/1001",
                "avg_frame_rate": "30000/1001",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "bit_rate": "190123",
            },
        ],
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "50.000000"},
    }


@pytest.mark.parametrize(
    ("bit_rate", "problem"),
    [
        (None, "unknown"),
        ("n/a", "unknown"),
        ("0", "unknown"),
        ("over", "above the profile's maxrate"),
        ("limit", None),
        ("low", None),  # simple pictures need less than the target: allowed
    ],
)
def test_qsv_rate_control_is_checked_by_the_result(
    bit_rate: str | None, problem: str | None
) -> None:
    maxrate = rate_bits(VERTICAL.maxrate)
    value = {"over": str(int(maxrate * 1.06)), "limit": str(int(maxrate * 1.05)),
             "low": "1000"}.get(bit_rate or "", bit_rate)  # fmt: skip
    info = good_probe(VERTICAL)
    if value is not None:
        info["streams"][0]["bit_rate"] = value
    problems = check_qsv_rate(info, VERTICAL)
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0]


def test_verify_output_checks_the_qsv_rate_only_for_qsv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vienna_daily.edit.profiles as profiles

    info = good_probe(VERTICAL)  # no video bit_rate: the QSV check must report it
    monkeypatch.setattr(profiles, "probe", lambda path, run: info)
    monkeypatch.setattr(profiles, "check_file", lambda path, profile, encoder: [])
    qsv = verify_output(tmp_path / "x.mp4", VERTICAL, check_duration=False, encoder="h264_qsv")
    assert len(qsv) == 1 and "h264_qsv video bitrate is unknown" in qsv[0]
    assert verify_output(tmp_path / "x.mp4", VERTICAL, check_duration=False) == []


def test_a_matching_probe_has_no_problems() -> None:
    assert check_probe(good_probe(VERTICAL), VERTICAL) == []


@pytest.mark.parametrize(
    ("stream", "change", "problem"),
    [
        (0, {"codec_name": "hevc"}, "video codec is 'hevc'"),
        (0, {"profile": "Main"}, "H.264 profile is 'main'"),
        (0, {"pix_fmt": "yuv420p10le"}, "pixel format"),
        (0, {"width": 1920, "height": 1080}, "size is (1920, 1080)"),
        (0, {"r_frame_rate": "60/1"}, "frame rate is '60/1'"),
        (0, {"avg_frame_rate": "30/1"}, "average frame rate (constant rate)"),
        (0, {"avg_frame_rate": "0/0"}, "average frame rate (constant rate)"),
        (0, {"sample_aspect_ratio": "2:1"}, "sample aspect ratio is '2:1'"),
        (1, {"codec_name": "mp3"}, "audio codec"),
        (1, {"sample_rate": "44100"}, "sample rate is '44100'"),
        (1, {"channels": 1}, "channels is 1"),
        (1, {"bit_rate": "128000"}, "audio bitrate is 128000"),
        (1, {"bit_rate": None}, "audio bitrate is 0"),
    ],
)
def test_every_difference_is_reported(stream: int, change: dict[str, Any], problem: str) -> None:
    info = good_probe(VERTICAL)
    info["streams"][stream].update(change)
    (found,) = check_probe(info, VERTICAL)
    assert problem in found


def test_missing_streams_and_container() -> None:
    info = good_probe(VERTICAL)
    info["streams"] = []
    info["format"] = {"format_name": "matroska,webm"}
    assert check_probe(info, VERTICAL) == [
        "needs exactly one video stream",
        "needs exactly one audio stream",
        "container is ['matroska', 'webm'], the profile needs mp4",
        "duration is -1.0 s, the profile needs 45-60 s",
    ]
    assert check_probe(info, VERTICAL, check_duration=False)[-1].startswith("container")


@pytest.mark.parametrize(
    ("seconds", "ok"), [("44.9", False), ("45", True), ("60.0", True), ("61", False)]
)
def test_duration_must_be_in_the_profile_range(seconds: str, ok: bool) -> None:
    info = good_probe(VERTICAL)
    info["format"]["duration"] = seconds
    assert (check_probe(info, VERTICAL) == []) is ok


def box(kind: bytes, payload: bytes = b"") -> bytes:
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def test_top_level_boxes(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    large = (1).to_bytes(4, "big") + b"free" + (24).to_bytes(8, "big") + b"x" * 8
    path.write_bytes(
        box(b"ftyp", b"isom") + large + box(b"moov") + (0).to_bytes(4, "big") + b"mdat"
    )
    assert top_level_boxes(path) == ["ftyp", "free", "moov", "mdat"]
    path.write_bytes(box(b"ftyp") + (3).to_bytes(4, "big") + b"moov")
    with pytest.raises(ValueError, match="broken MP4 box at byte 8"):
        top_level_boxes(path)


def test_check_file_reports_faststart_and_rate_control(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    sei = b"x264 - core 165 - options: rc=abr bitrate=8000 vbv_maxrate=12000 vbv_bufsize=24000"
    path.write_bytes(box(b"ftyp", b"isom") + box(b"mdat", sei) + box(b"moov"))
    assert x264_settings(path) == {"bitrate": 8000, "vbv_maxrate": 12000, "vbv_bufsize": 24000}
    assert check_file(path, VERTICAL) == [
        "moov is after mdat: not faststart",
        "x264 bitrate is 8000, the profile needs 11000",
    ]
    path.write_bytes(box(b"ftyp", b"qt  ") + box(b"mdat"))
    assert x264_settings(path) == {}
    problems = check_file(path, VERTICAL)
    assert problems[0] == "major brand is 'qt  ': not an MP4 file (QuickTime?)"
    assert problems[1].startswith("not a complete MP4")
    path.write_bytes(box(b"mdat"))
    assert major_brand(path) == ""
    assert "x264 vbv_maxrate is None, the profile needs 12000" in problems


def test_probe_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vienna_daily.edit.profiles.find_tool", lambda name: name)

    def failing(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 1, b"", b"")

    def hanging(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired("ffprobe", 60)

    with pytest.raises(ToolError, match="exit code 1"):
        probe(tmp_path / "a.mp4", failing)
    with pytest.raises(ToolError, match="timed out"):
        probe(tmp_path / "a.mp4", hanging)


# ------------------------------------------------------------------ with the real ffmpeg


def encode(out: Path, profile: RenderProfile, extra: list[str] | None = None) -> Path:
    """2 s test pattern + tone at the profile's size, deliberately NOT already at the
    profile's rate or audio format (25 fps, 44.1 kHz mono): the profile must convert it."""
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y"),
            *("-f", "lavfi", "-i", f"testsrc2=duration=2:size={profile.width}x{profile.height}"),
            *("-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=44100"),
            "-shortest",
            *encode_args(profile),
            *(extra or []),
            str(out),
        ],
        check=True,
        timeout=300,
    )
    return out


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_each_profile_delivers_exactly_its_settings(tmp_path: Path, name: str) -> None:
    needs_ffmpeg()
    profile = PROFILES[name]
    out = encode(tmp_path / f"{name}.mp4", profile)
    assert verify_output(out, profile, check_duration=False) == []  # a 2 s clip
    (duration,) = [p for p in verify_output(out, profile) if p.startswith("duration")]
    assert duration.startswith("duration is 2.0 s")


def test_the_gate_catches_a_wrong_file(tmp_path: Path) -> None:
    """The same clip without faststart, at another bitrate and 25 fps: all reported."""
    needs_ffmpeg()
    out = encode(
        tmp_path / "wrong.mp4",
        VERTICAL,
        ["-movflags", "0", "-b:v", "4M", "-maxrate", "4M", "-bufsize", "8M", "-r", "25"],
    )
    problems = verify_output(out, VERTICAL, check_duration=False)
    assert "moov is after mdat: not faststart" in problems
    assert "x264 bitrate is 4000, the profile needs 11000" in problems
    assert any(p.startswith("frame rate is '25/1'") for p in problems)


def test_the_gate_catches_quicktime_and_non_square_pixels(tmp_path: Path) -> None:
    needs_ffmpeg()
    out = encode(tmp_path / "qt.mov", VERTICAL, ["-f", "mov", "-vf", "setsar=2/1"])
    problems = verify_output(out, VERTICAL, check_duration=False)
    assert "major brand is 'qt  ': not an MP4 file (QuickTime?)" in problems
    assert any(p.startswith("sample aspect ratio is '2:1'") for p in problems)


def test_a_version_1_file_is_upgraded_in_memory() -> None:
    v1 = {key: value for key, value in settings().items() if key != "safe_zone"}
    data = {"config_version": 1, "profiles": {"vertical_9x16": {**v1, "fps": 30}}}
    (profile,) = parse_render_profiles(data).values()
    assert profile.fps == "30/1" and profile.frame_rate == 30
    assert (profile.safe_zone.top, profile.safe_zone.left) == (96, 54)  # 5 % of 1920 / 1080
    assert profile.text.whole and profile.encoders == ("h264_qsv", "libx264")
    broken = {"config_version": 1, "profiles": {"a": [1], "b": {"fps": True}}}
    with pytest.raises(RenderProfileError):
        parse_render_profiles(broken)
    with pytest.raises(RenderProfileError, match="'profiles' must map"):
        parse_render_profiles({"config_version": 1, "profiles": "x"})


def test_an_average_rate_written_differently_is_still_accepted() -> None:
    base = good_probe(VERTICAL)
    base["streams"][0]["avg_frame_rate"] = "2997/100"  # 29.97: within the tolerance
    assert check_probe(base, VERTICAL) == []
