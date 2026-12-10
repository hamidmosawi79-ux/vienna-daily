"""render.audio (Stage 7d): the sound of one profile's video."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_scenes_plan import CLIPS, PROFILES, make

from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.core.config_schema import (
    DEFAULT_LOUDNESS_RANGE,
    DEFAULT_TARGET_LUFS,
    DEFAULT_TRUE_PEAK_DB,
)
from vienna_daily.render.audio import (
    AudioError,
    Measured,
    SoundSettings,
    build,
    fades,
    join_command,
    load_sound_settings,
    mux,
    mux_command,
    normalise_command,
    measured,
    measure_command,
    section_borders,
    shots_of,
    shot_command,
    silence_command,
)
from vienna_daily.render.chain import VideoSettings
from vienna_daily.scenes.analysis import Tools

S = SoundSettings(
    target_lufs=DEFAULT_TARGET_LUFS,
    true_peak_db=DEFAULT_TRUE_PEAK_DB,
    loudness_range=DEFAULT_LOUDNESS_RANGE,
)
WIDE = PROFILES["long_16x9"]


def loudnorm_json(**changes: Any) -> bytes:
    data = {"input_i": "-23.4", "input_tp": "-3.2", "input_lra": "7.1",
            "input_thresh": "-33.8", "target_offset": "0.2", **changes}  # fmt: skip
    return json.dumps(data).encode()


def fake_tools(
    record: list[list[str]], stderr: bytes = b"", code: int = 0
) -> Tools:
    """ffmpeg without ffmpeg: records every command and writes the file it was asked for."""

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        record.append(list(command))
        target = Path(command[-1])
        if code == 0 and "-y" in command and target.suffix in (".wav", ".mp4"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"out")
        return subprocess.CompletedProcess(command, code, b"", stderr)

    return Tools("ffmpeg", "ffprobe", run=fake_run)


def with_audio(plan: ShotPlan) -> ShotPlan:
    """The same plan with every clip carrying an audio stream."""
    clips = tuple(
        clip
        if clip.info is None
        else clip.model_copy(
            update={"info": clip.info.model_copy(update={"has_audio": True})}
        )
        for clip in plan.clips
    )
    return plan.model_copy(update={"clips": clips})


# --------------------------------------------------------------------------------- settings

def test_the_committed_sound_settings() -> None:
    assert load_sound_settings() == S


def test_a_version_2_file_gets_the_lead_s_defaults(tmp_path: Path) -> None:
    path = tmp_path / "render.yaml"
    path.write_text("config_version: 2\nprofiles: {}\n", encoding="utf-8")
    assert load_sound_settings(path) == S


def test_bad_sound_settings_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "render.yaml"
    path.write_text(
        "config_version: 3\nprofiles: {}\naudio: {target_lufs: 0, true_peak_db: -1.5, "
        "loudness_range: 11}\n",  # fmt: skip
        encoding="utf-8",
    )
    with pytest.raises(AudioError, match="audio"):
        load_sound_settings(path)
    path.write_text("config_version: 3\nprofiles: {}\naudio: {}\n", encoding="utf-8")
    with pytest.raises(AudioError, match="audio"):
        load_sound_settings(path)


# ------------------------------------------------------------------------------ the sections

def test_borders_and_fades_at_the_sections() -> None:
    plan = make(CLIPS)
    shots = shots_of(plan, WIDE.name)
    assert [s.id for s in shots] == list(plan.profiles[WIDE.name].shots)
    seconds = [shot.end - shot.start for shot in shots]
    per = VideoSettings().shots_per_section
    borders = section_borders(shots, VideoSettings())
    assert borders == [round(sum(seconds[:per]), 3)] if len(shots) > per else borders == []
    half = VideoSettings().fade_seconds / 2
    dips = fades(borders, VideoSettings().fade_seconds)
    assert len(dips) == 2 * len(borders)
    assert dips[0] == f"afade=t=out:st={borders[0] - half:.3f}:d={half:.3f}"
    assert dips[1] == f"afade=t=in:st={borders[0]:.3f}:d={half:.3f}"
    assert fades(borders, 0.0) == []  # no fade: no dip


def test_shots_of_a_profile_the_plan_does_not_have() -> None:
    plan = make(CLIPS)
    with pytest.raises(KeyError):
        shots_of(plan, "unknown_9x16")


# -------------------------------------------------------------------------------- the commands

def test_the_commands_of_one_shot(tmp_path: Path) -> None:
    shot = shots_of(make(CLIPS), WIDE.name)[0]
    duration = shot.end - shot.start
    sourced = shot_command("ffmpeg", Path(shot.clip), shot.start, duration,
                           tmp_path / "a.wav", WIDE)  # fmt: skip
    assert sourced[:2] == ["ffmpeg", "-v"]
    assert f"{shot.start:.3f}" in sourced and f"{duration:.3f}" in sourced
    assert "0:a:0" in sourced and str(tmp_path / "a.wav") == sourced[-1]
    silent = silence_command("ffmpeg", duration, tmp_path / "b.wav", WIDE)
    assert "anullsrc" in " ".join(silent) and f"{duration:.3f}" in silent
    joined = join_command("ffmpeg", tmp_path / "list.txt", tmp_path / "c.wav")
    assert joined[joined.index("-f") + 1] == "concat" and "copy" not in joined
    metered = measure_command("ffmpeg", tmp_path / "c.wav", S)
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in metered and metered[-1] == "-"
    muxed = mux_command("ffmpeg", tmp_path / "v.mp4", tmp_path / "s.wav", tmp_path / "o.mp4", WIDE)
    assert "copy" in muxed and "aac" in muxed and "+faststart" in muxed
    assert str(tmp_path / "s.wav") in muxed and muxed[-1] == str(tmp_path / "o.mp4")


def test_the_normalised_track_carries_the_measurement_and_the_fades(tmp_path: Path) -> None:
    found = Measured(-23.4, -3.2, 7.1, -33.8, 0.2)
    command = normalise_command("ffmpeg", tmp_path / "in.wav", found, S, [12.0], 0.5,
                                tmp_path / "out.wav", WIDE)  # fmt: skip
    filters = command[command.index("-af") + 1]
    assert "measured_I=-23.4" in filters and "linear=true" in filters
    assert "afade=t=out:st=11.750:d=0.250" in filters
    plain = normalise_command("ffmpeg", tmp_path / "in.wav", None, S, [], 0.5,
                              tmp_path / "out.wav", WIDE)  # fmt: skip
    assert "-af" not in plain  # a silent track: nothing to normalise, no fade to apply


# ------------------------------------------------------------------------------ measurement

def test_the_measurement_is_read_from_the_last_json() -> None:
    text = f"frame=1\n{loudnorm_json().decode()}\n"
    assert measured(text) == Measured(-23.4, -3.2, 7.1, -33.8, 0.2)


def test_a_silent_track_has_nothing_to_normalise() -> None:
    assert measured(json.dumps({"input_i": "-inf", "input_tp": "-inf", "input_lra": "0.0",
                                "input_thresh": "-inf", "target_offset": "0.0"})) is None  # fmt: skip


def test_the_loudness_pass_logs_at_info_level(tmp_path: Path) -> None:
    """loudnorm prints its JSON at info level: an error-only log hides it (real ffmpeg)."""
    command = measure_command("ffmpeg", tmp_path / "c.wav", S)
    assert command[command.index("-v") + 1] == "info"
    assert "-nostats" in command


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not available",
)
def test_a_real_ffmpeg_measures_a_tone(tmp_path: Path) -> None:
    """The measurement the render depends on, from real ffmpeg (skipped without it)."""
    tools = Tools.find()
    track = tmp_path / "tone.wav"
    subprocess.run([tools.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=3", "-ac", "2", "-ar", "48000", str(track)],
                   check=True)  # fmt: skip
    raw = subprocess.run(measure_command(tools.ffmpeg, track, S), capture_output=True, check=True)
    found = measured(raw.stderr.decode("utf-8", "replace"))
    assert found is not None and found.input_i < 0


def test_a_missing_measurement_is_an_error() -> None:
    with pytest.raises(AudioError, match="no measurement"):
        measured("frame=1\n")
    with pytest.raises(AudioError, match="cannot be read"):
        measured('{"input_i": "loud"}')


# ------------------------------------------------------------------------------------ the sound

def test_build_takes_the_audio_of_every_shot(tmp_path: Path) -> None:
    plan = with_audio(make(CLIPS))
    record: list[list[str]] = []
    sound = build(plan, WIDE, VideoSettings(), S, fake_tools(record, loudnorm_json()), tmp_path)
    shots = shots_of(plan, WIDE.name)
    assert sound == tmp_path / "audio" / WIDE.name / "sound.wav" and sound.is_file()
    assert len(record) == len(shots) + 3  # a shot, the join, the measurement, the normalise
    assert "-ss" in record[0] and "0:a:0" in record[0]  # the source's own audio
    listing = (tmp_path / "audio" / WIDE.name / "shots.txt").read_text(encoding="utf-8")
    assert listing.count("file '") == len(shots)
    assert "loudnorm" in " ".join(record[-1]) and "afade" in " ".join(record[-1])


def test_a_clip_without_sound_gets_silence(tmp_path: Path) -> None:
    plan = make(CLIPS)  # the test clips carry no audio stream
    record: list[list[str]] = []
    build(plan, WIDE, VideoSettings(), S, fake_tools(record, loudnorm_json()), tmp_path)
    assert "anullsrc" in " ".join(record[0]) and "-an" not in record[0]


def test_a_silent_track_is_only_faded(tmp_path: Path) -> None:
    plan = make(CLIPS)
    record: list[list[str]] = []
    silent = loudnorm_json(input_i="-inf", input_thresh="-inf")
    build(plan, WIDE, VideoSettings(), S, fake_tools(record, silent), tmp_path)
    assert "loudnorm" not in " ".join(record[-1])


def test_mux_puts_the_sound_into_the_video(tmp_path: Path) -> None:
    record: list[list[str]] = []
    tools = fake_tools(record)
    target = mux(tmp_path / "v.mp4", tmp_path / "s.wav", tmp_path / "out.mp4", WIDE, tools)
    assert target.is_file() and "aac" in " ".join(record[0])
    assert record[0][record[0].index("-map") + 1] == "0:v:0"


def test_a_failed_step_is_an_audio_error(tmp_path: Path) -> None:
    plan = make(CLIPS)
    tools = fake_tools([], b"Invalid data found when processing input", code=1)
    with pytest.raises(AudioError, match="failed \\(exit 1\\): Invalid data"):
        build(plan, WIDE, VideoSettings(), S, tools, tmp_path)
