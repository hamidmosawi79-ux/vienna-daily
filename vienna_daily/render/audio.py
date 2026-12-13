"""Add and normalise a source-audio timeline to a finished render profile."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from vienna_daily.contracts.scenes import Shot
from vienna_daily.scenes.analysis import Tools

LOUDNESS_I = -16.0  # integrated loudness target (LUFS), used by the mux and by QA
LOUDNESS_TP = -1.5  # true-peak ceiling (dBTP)
LOUDNESS_LRA = 11.0
LOUDNORM = f"loudnorm=I={LOUDNESS_I:g}:TP={LOUDNESS_TP:g}:LRA={LOUDNESS_LRA:g}"


class AudioError(Exception):
    """The final audio track could not be created."""


def mux_audio(
    tools: Tools,
    video: Path,
    shots: Sequence[Shot],
    target: Path,
) -> None:
    """Concatenate the source audio for `shots`, loudness-normalise it, and mux it to `video`.

    Sources marked as having no audio receive a silent track of the same duration.
    """
    if not shots:
        raise AudioError("profile has no shots")

    command = [tools.ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(video)]
    filters: list[str] = []
    source_index = 1

    for index, shot in enumerate(shots):
        if shot.audio_lufs is None:
            filters.append(f"anullsrc=r=48000:cl=stereo:d={shot.end - shot.start:.6f}[a{index}]")
            continue
        command.extend(["-i", str(shot.clip)])
        filters.append(
            f"[{source_index}:a]atrim=start={shot.start:.6f}:"
            f"duration={shot.end - shot.start:.6f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=channel_layouts=stereo,"
            # a source whose audio ends early is padded with silence to the shot's length,
            # so every later shot keeps its place against the picture
            f"apad=whole_dur={shot.end - shot.start:.6f}[a{index}]"
        )
        source_index += 1

    labels = "".join(f"[a{i}]" for i in range(len(shots)))
    # loudnorm turns pure digital silence into NaN, which the AAC encoder refuses
    level = f",{LOUDNORM}" if any(shot.audio_lufs is not None for shot in shots) else ""
    filters.append(f"{labels}concat=n={len(shots)}:v=0:a=1{level}[aout]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )
    try:
        done = tools.run(command, capture_output=True, timeout=1800, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioError(f"cannot create the normalised audio for {video.name}: {exc}") from exc
    if done.returncode != 0:
        tail = (done.stderr or b"")[-300:].decode("utf-8", "replace").strip()
        raise AudioError(f"adding audio to {video.name} failed: {tail}")
