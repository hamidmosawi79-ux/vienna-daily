"""Stage 7d: the sound of one profile's video (EBU R128).

Per shot, the source's own audio is taken from the same start and length as the picture
(`-ss`/`-t`, the first audio stream), or silence of that length when the clip has none; each
becomes PCM of the profile's rate and channels (48 kHz stereo), so the shots are joined by
stream copy in the profile's order.

Then the track is dipped to silence at every section border (the same place as the dip to
black: `video.fade_seconds`, half out before the border and half in after it), normalised to
`audio.target_lufs` (integrated, EBU R128) with the true peak below `audio.true_peak_db` and
the loudness range `audio.loudness_range`: measured first in its own pass, then applied with
that measurement (`loudnorm`, linear). A track with no measurable loudness at all (silence)
keeps its fades and is not normalised: there is nothing to normalise.

The sound is muxed into the profile's video by stream copy of the picture (AAC at the
profile's bitrate, faststart, no longer than the picture). Files stay in
<work_dir>/audio/<plan stem>/<profile>/ (rebuildable). Every failure raises AudioError; a
missing measurement is never guessed.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vienna_daily.contracts.render import RenderProfile
from vienna_daily.contracts.scenes import Shot, ShotPlan
from vienna_daily.core.config_schema import (
    DEFAULT_LOUDNESS_RANGE,
    DEFAULT_TARGET_LUFS,
    DEFAULT_TRUE_PEAK_DB,
    read_yaml,
    upgrade,
)
from vienna_daily.edit.profiles import DEFAULT_RENDER
from vienna_daily.render.chain import VideoSettings
from vienna_daily.scenes.analysis import Tools

log = logging.getLogger("vienna_daily.render.audio")

TIMEOUT = 1800.0  # seconds for one ffmpeg call (a 3-minute track takes seconds to minutes)
PCM = "pcm_s16le"  # the working format of every step: no quality loss until the AAC


class AudioError(Exception):
    """The sound of a video cannot be made (the message says which step and why)."""


class SoundSettings(BaseModel):
    """`audio:` in config/render.yaml (the lead's loudness decisions)."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    target_lufs: float = Field(ge=-40, le=-5)
    true_peak_db: float = Field(ge=-9, le=0)
    loudness_range: float = Field(ge=1, le=50)


def load_sound_settings(path: Path | str | None = None) -> SoundSettings:
    path = Path(path) if path else DEFAULT_RENDER
    data = upgrade("render", read_yaml(path, "Render", AudioError), AudioError, path.name)
    try:
        return SoundSettings.model_validate(data.get("audio") or {})
    except ValidationError as exc:
        raise AudioError(f"{path.name}: audio: {exc}") from None


# ------------------------------------------------------------------------------- the shots


def shots_of(plan: ShotPlan, name: str) -> list[Shot]:
    """The shots of profile `name` in its own order (the order of the video's sections)."""
    by_id = {shot.id: shot for shot in plan.shots}
    missing = [sid for sid in plan.profiles[name].shots if sid not in by_id]
    if missing:
        raise AudioError(f"the plan of {plan.date} has no shot {', '.join(missing)}")
    return [by_id[sid] for sid in plan.profiles[name].shots]


def section_borders(shots: Sequence[Shot], video: VideoSettings) -> list[float]:
    """The seconds where a section ends (a dip to black there too): every
    `shots_per_section` shots, never after the last one."""
    per = video.shots_per_section
    borders: list[float] = []
    seconds = 0.0
    for index, shot in enumerate(shots):
        seconds += shot.end - shot.start
        if index + 1 < len(shots) and (index + 1) % per == 0:
            borders.append(round(seconds, 3))
    return borders


def fades(borders: Sequence[float], seconds: float) -> list[str]:
    """A dip to silence at every border: half out before it, half in after it (0: none)."""
    half = seconds / 2
    if half <= 0:
        return []
    found: list[str] = []
    for at in borders:
        found.append(f"afade=t=out:st={max(0.0, at - half):.3f}:d={half:.3f}")
        found.append(f"afade=t=in:st={at:.3f}:d={half:.3f}")
    return found


# ------------------------------------------------------------------------------ ffmpeg commands


def shot_command(
    ffmpeg: str,
    source: Path,
    start: float,
    duration: float,
    target: Path,
    profile: RenderProfile,
) -> list[str]:
    """The source's audio of one shot, at the profile's rate and channels."""
    return [
        ffmpeg, "-v", "error", "-nostdin", "-y",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source),
        "-map", "0:a:0", "-vn",
        "-ac", str(profile.channels), "-ar", str(profile.sample_rate), "-c:a", PCM,
        "-f", "wav", str(target),
    ]  # fmt: skip


def silence_command(
    ffmpeg: str, duration: float, target: Path, profile: RenderProfile
) -> list[str]:
    """Silence of one shot's length, for a clip without any audio stream."""
    return [
        ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "lavfi",
        "-i", f"anullsrc=r={profile.sample_rate}:cl=stereo",
        "-t", f"{duration:.3f}",
        "-ac", str(profile.channels), "-ar", str(profile.sample_rate), "-c:a", PCM,
        "-f", "wav", str(target),
    ]  # fmt: skip


def join_command(ffmpeg: str, listing: Path, target: Path) -> list[str]:
    """The shot tracks one after the other by stream copy (same format: PCM)."""
    return [
        ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0",
        "-i", str(listing), "-c:a", PCM, "-f", "wav", str(target),
    ]  # fmt: skip


def measure_command(ffmpeg: str, track: Path, settings: SoundSettings) -> list[str]:
    """EBU R128 measurement of the whole track. loudnorm prints its JSON at info level, so the
    log level must not be error (the JSON would never reach stderr)."""
    return [
        ffmpeg, "-v", "info", "-nostats", "-nostdin", "-i", str(track), "-map", "0:a:0",
        "-af", loudness(settings) + ":print_format=json", "-f", "null", "-",
    ]  # fmt: skip


def normalise_command(
    ffmpeg: str,
    track: Path,
    found: Measured | None,
    settings: SoundSettings,
    borders: Sequence[float],
    seconds: float,
    target: Path,
    profile: RenderProfile,
) -> list[str]:
    """The track with the fades and, when it can be measured, the loudness normalised."""
    filters = [*found.args(settings)] if found is not None else []
    filters += fades(borders, seconds)
    return [
        ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(track), "-map", "0:a:0",
        *(["-af", ",".join(filters)] if filters else []),
        "-ac", str(profile.channels), "-ar", str(profile.sample_rate), "-c:a", PCM,
        "-f", "wav", str(target),
    ]  # fmt: skip


def mux_command(
    ffmpeg: str, video: Path, sound: Path, target: Path, profile: RenderProfile
) -> list[str]:
    """The picture copied, the sound encoded (AAC) and the index at the front."""
    return [
        ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(video), "-i", str(sound),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-c:a", "aac", "-b:a", profile.audio_bitrate,
        "-ar", str(profile.sample_rate), "-ac", str(profile.channels),
        "-movflags", "+faststart", "-shortest", str(target),
    ]  # fmt: skip


def loudness(settings: SoundSettings) -> str:
    return (
        f"loudnorm=I={settings.target_lufs:g}:TP={settings.true_peak_db:g}"
        f":LRA={settings.loudness_range:g}"
    )


# ------------------------------------------------------------------------------- measurement


@dataclass(frozen=True)
class Measured:
    """What loudnorm's first pass measured of a track."""

    input_i: float  # integrated loudness (LUFS)
    input_tp: float  # true peak (dB)
    input_lra: float  # loudness range (LU)
    input_thresh: float  # the gate's threshold (LUFS)
    target_offset: float  # what the second pass adds (dB)

    def args(self, settings: SoundSettings) -> list[str]:
        """The second pass, with this measurement (linear: the dynamics are kept)."""
        return [
            f"{loudness(settings)}:measured_I={self.input_i:g}:measured_TP={self.input_tp:g}"
            f":measured_LRA={self.input_lra:g}:measured_thresh={self.input_thresh:g}"
            f":offset={self.target_offset:g}:linear=true"
        ]


def measured(text: str) -> Measured | None:
    """loudnorm's measurement from its output; None when the track has no loudness at all
    (silence: -inf), which has nothing to normalise."""
    start, end = text.rfind("{"), text.rfind("}")
    if start < 0 or end < start:
        raise AudioError("loudnorm gave no measurement (no JSON in its output)")
    try:
        data = json.loads(text[start : end + 1])
        found = Measured(
            input_i=float(data["input_i"]),
            input_tp=float(data["input_tp"]),
            input_lra=float(data["input_lra"]),
            input_thresh=float(data["input_thresh"]),
            target_offset=float(data["target_offset"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AudioError(f"loudnorm's measurement cannot be read: {exc}") from None
    if not math.isfinite(found.input_i) or not math.isfinite(found.input_thresh):
        return None  # silence: nothing to normalise, the fades still apply
    return found


# ---------------------------------------------------------------------------------- the sound


def quoted(path: Path) -> str:
    """`path` for a single-quoted entry of ffmpeg's concat list (a ' ends the quote)."""
    return path.resolve().as_posix().replace("'", "'\\''")


def run(tools: Tools, command: Sequence[str], what: str) -> subprocess.CompletedProcess[bytes]:
    """One ffmpeg call: AudioError names the step, its exit code and the end of its report."""
    try:
        done = tools.run(list(command), capture_output=True, timeout=TIMEOUT, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AudioError(f"{what} failed: {exc}") from None
    if done.returncode != 0:
        tail = (done.stderr or b"")[-300:].decode("utf-8", "replace").strip()
        raise AudioError(f"{what} failed (exit {done.returncode}): {tail}")
    return done


def build(
    plan: ShotPlan,
    profile: RenderProfile,
    video: VideoSettings,
    settings: SoundSettings,
    tools: Tools,
    work: Path,
) -> Path:
    """The normalised sound of `profile` (in `work`), as a WAV of the video's length."""
    folder = work / "audio" / profile.name
    folder.mkdir(parents=True, exist_ok=True)
    shots = shots_of(plan, profile.name)
    if not shots:
        raise AudioError(f"the plan of {plan.date} has no shot for profile {profile.name}")
    infos = {clip.path: clip.info for clip in plan.clips}
    parts: list[Path] = []
    for shot in shots:
        target = folder / f"{shot.id}.wav"
        info = infos.get(shot.clip)
        if info is not None and info.has_audio:
            command = shot_command(
                tools.ffmpeg, Path(shot.clip), shot.start, shot.end - shot.start, target,
                profile,
            )  # fmt: skip
            what = f"the audio of shot {shot.id}"
        else:
            command = silence_command(tools.ffmpeg, shot.end - shot.start, target, profile)
            what = f"the silence of shot {shot.id}"
        run(tools, command, what)
        parts.append(target)
    listing = folder / "shots.txt"
    listing.write_text(
        "".join(f"file '{quoted(part)}'\n" for part in parts), encoding="utf-8", newline="\n"
    )
    joined = folder / "joined.wav"
    run(tools, join_command(tools.ffmpeg, listing, joined), "joining the shots' audio")
    raw = run(tools, measure_command(tools.ffmpeg, joined, settings), "measuring the loudness")
    found = measured((raw.stderr or b"").decode("utf-8", "replace"))
    if found is None:
        log.warning("%s: the track is silent; only the fades are applied", plan.date)
    sound = folder / "sound.wav"
    run(
        tools,
        normalise_command(
            tools.ffmpeg,
            joined,
            found,
            settings,
            section_borders(shots, video),
            video.fade_seconds,
            sound,
            profile,
        ),
        "normalising the loudness",
    )
    return sound


def mux(video: Path, sound: Path, target: Path, profile: RenderProfile, tools: Tools) -> Path:
    """`video` with `sound` muxed in (AAC, faststart); returns `target`."""
    run(tools, mux_command(tools.ffmpeg, video, sound, target, profile), "muxing the sound")
    return target
