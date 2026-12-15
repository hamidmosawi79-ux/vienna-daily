"""Final-render QA gates and the audio mux, on tiny real ffmpeg encodes (review 2026-12-13).

The black-frame check used to run ffmpeg at `-v error`, which hides blackdetect's lines, so it
could never fail; the audio check only counted streams and loudness was never measured.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vienna_daily.contracts.scenes import Shot
from vienna_daily.render import cli
from vienna_daily.render.audio import mux_audio
from vienna_daily.scenes.analysis import Tools

TOOLS = Tools.find()


def encode(path: Path, video: str, audio: str | None, seconds: float = 2.0) -> Path:
    """A small H.264 MP4 from lavfi sources; `audio` None: no audio stream."""
    command = [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
               f"{video}=s=160x90:r=30:d={seconds}"]  # fmt: skip
    if audio is not None:
        command += ["-f", "lavfi", "-i", audio]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio is not None:
        command += ["-c:a", "aac", "-shortest"]
    subprocess.run([*command, str(path)], check=True, capture_output=True)
    return path


def check(checks: tuple[Any, ...], name: str) -> Any:
    return next(c for c in checks if c.name == name)


# ------------------------------------------------------------------------------- black frames


def test_a_long_black_stretch_fails_the_black_frame_check(tmp_path: Path) -> None:
    clip = tmp_path / "black.mp4"
    subprocess.run(
        [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=s=160x90:r=30:d=3,drawbox=c=black:t=fill:enable='between(t,1,2)'",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True,
    )  # fmt: skip
    result = cli._black_check(TOOLS, clip, 0.5)
    assert not result.ok and "black_start:" in result.detail


def test_a_short_fade_dip_and_a_normal_picture_pass(tmp_path: Path) -> None:
    clip = tmp_path / "dip.mp4"
    subprocess.run(  # 3 black frames (0.1 s), like the trough of a section fade
        [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=s=160x90:r=30:d=2,drawbox=c=black:t=fill:enable='between(n,30,32)'",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True,
    )  # fmt: skip
    assert cli._black_check(TOOLS, clip, 0.5).ok
    assert cli._black_check(TOOLS, encode(tmp_path / "ok.mp4", "testsrc2", None), 0.5).ok


def test_an_unreadable_file_fails_the_black_frame_check(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    result = cli._black_check(TOOLS, bad, 0.5)
    assert not result.ok and result.detail.startswith("ffmpeg failed")


# ------------------------------------------------------------------------------------ audio


def test_aac_stereo_48k_as_long_as_the_picture_passes(tmp_path: Path) -> None:
    clip = encode(
        tmp_path / "a.mp4", "testsrc2", "sine=f=440:r=48000,aformat=channel_layouts=stereo"
    )
    result = cli._audio_check(TOOLS, clip)
    assert result.ok, result.detail


def test_wrong_or_missing_or_short_audio_fails(tmp_path: Path) -> None:
    mono = encode(tmp_path / "m.mp4", "testsrc2", "sine=f=440:r=48000")
    assert "need aac 48000 Hz 2 ch" in cli._audio_check(TOOLS, mono).detail
    silent = encode(tmp_path / "n.mp4", "testsrc2", None)
    assert "0 audio and 1 video streams" in cli._audio_check(TOOLS, silent).detail
    short = tmp_path / "s.mp4"
    subprocess.run(  # 3 s of picture, 1 s of sound
        [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=3",
         "-f", "lavfi", "-i", "sine=f=440:r=48000:d=1,aformat=channel_layouts=stereo",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(short)],
        check=True, capture_output=True,
    )  # fmt: skip
    result = cli._audio_check(TOOLS, short)
    assert not result.ok and "lengths differ" in result.detail
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"x")
    assert not cli._audio_check(TOOLS, bad).ok


# --------------------------------------------------------------------------------- loudness


def fake_tools(stderr: bytes, returncode: int = 0) -> Tools:
    def run(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(returncode=returncode, stdout=b"", stderr=stderr)

    return Tools("ffmpeg", "ffprobe", run=run)


def test_loudness_is_parsed_from_loudnorm_json() -> None:
    good = b'[Parsed_loudnorm_0] \n{\n "input_i" : "-16.4",\n "input_tp" : "-2.0"\n}\n'
    assert cli._loudness_check(fake_tools(good), Path("v.mp4"), True).ok
    loud = b'{"input_i" : "-9.0", "input_tp" : "-0.1"}'
    result = cli._loudness_check(fake_tools(loud), Path("v.mp4"), True)
    assert not result.ok and "-9.0 LUFS" in result.detail
    assert not cli._loudness_check(fake_tools(b"no json"), Path("v.mp4"), True).ok
    assert not cli._loudness_check(fake_tools(b'{"input_i": "-inf"}'), Path("v.mp4"), True).ok
    assert not cli._loudness_check(fake_tools(good, 1), Path("v.mp4"), True).ok


def test_a_silent_render_is_not_measured() -> None:
    result = cli._loudness_check(fake_tools(b"", 1), Path("v.mp4"), False)
    assert result.ok and "silent" in result.detail


def test_a_tool_that_cannot_run_fails_the_checks(tmp_path: Path) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("ffmpeg", 1)

    tools = Tools("ffmpeg", "ffprobe", run=broken)
    assert not cli._loudness_check(tools, tmp_path / "v.mp4", True).ok
    assert not cli._black_check(tools, tmp_path / "v.mp4", 0.5).ok
    assert not cli._audio_check(tools, tmp_path / "v.mp4").ok


# ------------------------------------------------------------------------- mux end to end


def shot(clip: Path, start: float, end: float, sound: bool = True) -> Shot:
    """mux_audio reads only these fields of a Shot."""
    return cast(Shot, SimpleNamespace(clip=str(clip), start=start, end=end,
                                      audio_lufs=-20.0 if sound else None))  # fmt: skip


def test_mux_pads_a_short_source_and_meets_every_audio_gate(tmp_path: Path) -> None:
    picture = encode(tmp_path / "picture.mp4", "testsrc2", None, seconds=4.0)
    short = tmp_path / "short.mp4"  # 2 s of picture, only 1 s of sound
    subprocess.run(
        [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2",
         "-f", "lavfi", "-i", "sine=f=440:r=48000:d=1,volume=0.3,aformat=channel_layouts=stereo",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(short)],
        check=True, capture_output=True,
    )  # fmt: skip
    out = tmp_path / "out.mp4"
    mux_audio(TOOLS, picture, [shot(short, 0, 2), shot(short, 0, 2)], out)
    audio = cli._audio_check(TOOLS, out)
    assert audio.ok, audio.detail  # without apad the audio would be ~2 s, not 4 s
    loudness = cli._loudness_check(TOOLS, out, True)
    assert loudness.ok, loudness.detail


def test_the_sound_of_many_shots_stays_as_long_as_the_picture(tmp_path: Path) -> None:
    """The first real render (2026-12-15): 30 shots of 6 s are 5400 frames = 180.18 s."""
    picture = tmp_path / "picture.mp4"
    subprocess.run(
        [TOOLS.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=gray:s=160x90:r=30000/1001", "-frames:v", "5400",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(picture)],
        check=True, capture_output=True,
    )  # fmt: skip
    out = tmp_path / "out.mp4"
    mux_audio(TOOLS, picture, [shot(picture, i, i + 6, False) for i in range(30)], out)
    audio = cli._audio_check(TOOLS, out)
    assert audio.ok, audio.detail
    assert float(audio.detail.split("stereo, ")[1].split(" s")[0]) < 0.04  # no drift


def test_mux_gives_silent_shots_a_track_of_their_length(tmp_path: Path) -> None:
    picture = encode(tmp_path / "picture.mp4", "testsrc2", None, seconds=2.0)
    out = tmp_path / "out.mp4"
    mux_audio(TOOLS, picture, [shot(picture, 0, 1, False), shot(picture, 1, 2, False)], out)
    assert cli._audio_check(TOOLS, out).ok


def test_qa_output_runs_every_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "verify_output", lambda *_a: ["duration 2.0 s below 30"])
    clip = encode(
        tmp_path / "a.mp4", "testsrc2", "sine=f=440:r=48000,aformat=channel_layouts=stereo"
    )
    checks = cli.qa_output(TOOLS, clip, None, "libx264", max_black_seconds=0.5,
                           expect_sound=False)  # fmt: skip
    assert [c.name for c in checks] == ["profile", "duration", "audio", "loudness",
                                        "no_black_frames"]  # fmt: skip
    assert not check(checks, "profile").ok and not check(checks, "duration").ok
    assert check(checks, "audio").ok and check(checks, "no_black_frames").ok


def test_mux_of_a_silent_shot_then_a_sound_shot_is_normalised(tmp_path: Path) -> None:
    picture = encode(tmp_path / "picture.mp4", "testsrc2", None, seconds=4.0)
    sound = encode(tmp_path / "sound.mp4", "testsrc2",
                   "sine=f=440:r=48000,volume=0.3,aformat=channel_layouts=stereo")  # fmt: skip
    out = tmp_path / "out.mp4"
    mux_audio(TOOLS, picture, [shot(picture, 0, 2, False), shot(sound, 0, 2)], out)
    assert cli._audio_check(TOOLS, out).ok
    loudness = cli._loudness_check(TOOLS, out, True)
    assert "LUFS" in loudness.detail  # measured, not NaN
