"""Final render CLI: render, mux normalised audio, run QA and write render manifests.

With the privacy blur on (`enabled: true` in config/privacy.yaml) the render reuses the proof's
masks and needs --privacy-proof-reviewed. With it off, nothing is pixelated and no proof is
needed; the manifest then names no detection models, and the review package says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from vienna_daily.content.settings import ContentConfigError, load_content_settings
from vienna_daily.content.store import FactStore, StoreError
from vienna_daily.contracts import (
    ContractError,
    QaCheck,
    RenderedShot,
    RenderManifest,
)
from vienna_daily.contracts.render import Encoder
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.media_tools import ToolError
from vienna_daily.core.run_manifest import (
    RunManifestError,
    RunRecorder,
    code_version,
    file_ref,
)
from vienna_daily.edit.profiles import (
    RenderProfileError,
    load_render_profiles,
    verify_output,
)
from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.settings import load_ingest_settings
from vienna_daily.render.audio import (
    LOUDNESS_I,
    LOUDNORM,
    AudioError,
    mux_audio,
)
from vienna_daily.render.chain import ChainError, load_video_settings, render_videos
from vienna_daily.render.detectors import versions
from vienna_daily.render.inputs import (
    RenderInputError,
    approved_fact,
    approved_plan,
    check_sources,
    plan_ref,
)
from vienna_daily.render.privacy_masks import MaskStore
from vienna_daily.render.privacy_settings import PrivacyConfigError, load_privacy_settings
from vienna_daily.render.proof import stream
from vienna_daily.scenes.analysis import AnalysisError, Tools

logger = logging.getLogger(__name__)

AUDIO_SYNC_SECONDS = 0.1  # audio vs picture length: one frame plus AAC framing, with margin
LOUDNESS_TOLERANCE_LU = 1.5  # one-pass loudnorm lands within about 1 LU of its target
LOUDNESS_MAX_PEAK = -1.0  # dBTP: the -1.5 ceiling plus AAC encoding overshoot
BLUR_OFF = "privacy blur is OFF (config/privacy.yaml): faces and number plates stay visible"
CONFIG_FILES = ("render.yaml", "brand.yaml", "scenes.yaml", "privacy.yaml")


class FinalRenderError(Exception):
    """The final render could not be completed."""


def config_sha256(project_root: Path) -> str:
    """SHA-256 of the Stage 7 render inputs, in this fixed order. Every file must exist: a
    hash that silently skipped one would not describe the configuration actually used."""
    digest = hashlib.sha256()
    for name in CONFIG_FILES:
        path = project_root / "config" / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise FinalRenderError(f"cannot hash render config {path}: {exc}") from exc
        digest.update(name.encode("utf-8") + b"\0" + data + b"\0")
    return digest.hexdigest()


def set_aside(clip_dirs: set[Path], stamp: str) -> list[Path]:
    """Move each clip folder of a failed run to `<name>.failed-<stamp>` beside it, so the
    files stay for inspection and a re-render can create the clip folder again. Returns the
    new paths; a folder that cannot be moved is reported and left where it is."""
    moved = []
    for clip_dir in sorted(clip_dirs):
        target = clip_dir.with_name(f"{clip_dir.name}.failed-{stamp}")
        try:
            clip_dir.rename(target)
        except OSError as exc:
            print(f"error: cannot set aside {clip_dir}: {exc}; delete it before a re-render",
                  file=sys.stderr)  # fmt: skip
            continue
        moved.append(target)
        print(f"failed output kept in {target}; a re-render can now run", file=sys.stderr)
    return moved


def qa_output(
    tools: Tools,
    path: Path,
    profile: Any,
    encoder: Encoder,
    *,
    max_black_seconds: float,
    expect_sound: bool,
) -> tuple[QaCheck, ...]:
    """Run the profile, audio, loudness and black-frame gates for one finished video.

    `max_black_seconds`: a black stretch this long or longer fails (a section fade dips to
    black for a few frames only). `expect_sound`: False when every shot has a silent track,
    so the loudness of silence is not measured.
    """
    problems = verify_output(path, profile, tools.run, True, encoder)
    profile_check = QaCheck(name="profile", ok=not problems, detail="; ".join(problems))
    duration_check = QaCheck(
        name="duration",
        ok=not any(problem.startswith("duration ") for problem in problems),
        detail=next(
            (problem for problem in problems if problem.startswith("duration ")),
            "within configured range",
        ),
    )
    return (
        profile_check,
        duration_check,
        _audio_check(tools, path),
        _loudness_check(tools, path, expect_sound),
        _black_check(tools, path, max_black_seconds),
    )


def _audio_check(tools: Tools, path: Path) -> QaCheck:
    """One AAC 48 kHz stereo stream, as long as the picture (within AUDIO_SYNC_SECONDS)."""
    try:
        done = tools.run(
            [tools.ffprobe, "-v", "error", "-show_entries",
             "stream=codec_type,codec_name,sample_rate,channels,duration",
             "-of", "json", str(path)],
            capture_output=True, timeout=120, check=False,
        )  # fmt: skip
        data = json.loads(done.stdout) if done.returncode == 0 else {}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return QaCheck(name="audio", ok=False, detail=f"ffprobe failed: {exc}")
    streams = data.get("streams", []) if isinstance(data, dict) else []
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    if len(audio) != 1 or len(video) != 1:
        detail = f"{len(audio)} audio and {len(video)} video streams, need 1 each"
        return QaCheck(name="audio", ok=False, detail=detail)
    a = audio[0]
    found = (a.get("codec_name"), str(a.get("sample_rate")), a.get("channels"))
    if found != ("aac", "48000", 2):
        return QaCheck(name="audio", ok=False,
                       detail=f"audio is {found[0]} {found[1]} Hz {found[2]} ch, "
                              "need aac 48000 Hz 2 ch")  # fmt: skip
    try:
        gap = abs(float(a["duration"]) - float(video[0]["duration"]))
    except (KeyError, TypeError, ValueError):
        return QaCheck(name="audio", ok=False, detail="audio or video duration unknown")
    if gap > AUDIO_SYNC_SECONDS:
        return QaCheck(name="audio", ok=False,
                       detail=f"audio and video lengths differ by {gap:.3f} s")  # fmt: skip
    return QaCheck(name="audio", ok=True,
                   detail=f"aac 48000 Hz stereo, {gap:.3f} s from the video length")  # fmt: skip


def _loudness_check(tools: Tools, path: Path, expect_sound: bool) -> QaCheck:
    """Measure the finished track: integrated loudness and true peak against the mux target."""
    if not expect_sound:
        return QaCheck(name="loudness", ok=True, detail="silent track (no shot has sound)")
    try:  # loudnorm prints its JSON at info level: -v error would hide it
        done = tools.run(
            [tools.ffmpeg, "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-i",
             str(path), "-map", "0:a:0", "-af", f"{LOUDNORM}:print_format=json",
             "-f", "null", "-"],
            capture_output=True, timeout=600, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        return QaCheck(name="loudness", ok=False, detail=f"cannot measure loudness: {exc}")
    stderr = (done.stderr or b"").decode("utf-8", "replace")
    start, end = stderr.rfind("{"), stderr.rfind("}")
    try:
        if done.returncode != 0 or start < 0 or end < start:
            raise ValueError("no loudnorm measurement in the ffmpeg output")
        measured = json.loads(stderr[start : end + 1])
        lufs, peak = float(measured["input_i"]), float(measured["input_tp"])
    except (KeyError, TypeError, ValueError) as exc:
        return QaCheck(name="loudness", ok=False, detail=f"{exc}: {stderr[-200:].strip()}")
    ok = abs(lufs - LOUDNESS_I) <= LOUDNESS_TOLERANCE_LU and peak <= LOUDNESS_MAX_PEAK
    return QaCheck(name="loudness", ok=ok,
                   detail=f"{lufs:.1f} LUFS (target {LOUDNESS_I:g} +/- "
                          f"{LOUDNESS_TOLERANCE_LU:g}), true peak {peak:.1f} dBTP "
                          f"(max {LOUDNESS_MAX_PEAK:g})")  # fmt: skip


def _black_check(tools: Tools, path: Path, max_black_seconds: float) -> QaCheck:
    """blackdetect at info level (its lines are not logged at -v error). pix_th: a pixel
    darker than 10 % is black; pic_th: a frame is black when 98 % of its pixels are."""
    try:
        done = tools.run(
            [tools.ffmpeg, "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-i",
             str(path), "-vf", f"blackdetect=d={max_black_seconds:g}:pix_th=0.10:pic_th=0.98",
             "-an", "-f", "null", "-"],
            capture_output=True, timeout=600, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        return QaCheck(name="no_black_frames", ok=False, detail=str(exc))
    stderr = (done.stderr or b"").decode("utf-8", "replace")
    if done.returncode != 0:
        return QaCheck(name="no_black_frames", ok=False,
                       detail=f"ffmpeg failed: {stderr[-300:].strip()}")  # fmt: skip
    black = [line.strip() for line in stderr.splitlines() if "black_start:" in line]
    if black:
        return QaCheck(name="no_black_frames", ok=False, detail="; ".join(black)[:300])
    return QaCheck(name="no_black_frames", ok=True,
                   detail=f"no black stretch of {max_black_seconds:g} s or longer")  # fmt: skip


def write_render_manifest(
    path: Path,
    *,
    date: str,
    code: str,
    config_sha256: str,
    tools: Tools,
    profile: Any,
    encoder: Encoder,
    plan_ref: Any,
    fact_ref: Any,
    sources: tuple[Any, ...],
    shots: tuple[Any, ...],
    stats: Any,
    output: Any,
    qa: tuple[QaCheck, ...],
    blur: bool = True,
) -> RenderManifest:
    """Validate and create one profile manifest beside its video."""
    manifest = RenderManifest(
        date=date,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        code=code,
        config_sha256=config_sha256,
        versions={
            "ffmpeg": tools.version,
            "numpy": __import__("numpy").__version__,
            "opencv": __import__("cv2").__version__,
        },
        profile=profile,
        encoder=encoder,
        plan=plan_ref,
        fact=fact_ref,
        sources=sources,
        shots=shots,
        models=versions() if blur else {},  # none: the blur was off
        blurred={
            kind: sum(stat.found.get(kind, 0) for stat in stats)
            for kind in sorted({kind for stat in stats for kind in stat.found})
        },
        output=output,
        qa=qa,
    )
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(manifest.model_dump_json(indent=2))
            handle.write("\n")
    except FileExistsError as exc:
        raise FinalRenderError(f"render manifest already exists: {path}") from exc
    except OSError as exc:
        raise FinalRenderError(f"cannot write render manifest {path}: {exc}") from exc
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.render",
        description="Render final profiles for an APPROVED shot plan and Daily Fact.",
    )
    parser.add_argument("--plan", required=True, help="an APPROVED shot plan file name")
    parser.add_argument(
        "--privacy-proof-reviewed",
        action="store_true",
        help="confirm that every generated privacy proof sheet was reviewed by a person "
        "(required while the privacy blur is on)",
    )
    parser.add_argument(
        "--platform",
        action="append",
        choices=("youtube", "instagram", "tiktok", "facebook"),
        help="render and distribute only this platform (repeat it for several)",
    )
    args = parser.parse_args(argv)
    platforms = tuple(dict.fromkeys(args.platform)) if args.platform else None
    try:
        privacy = load_privacy_settings()
    except PrivacyConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if privacy.enabled and not args.privacy_proof_reviewed:
        parser.error("review every privacy proof sheet first, then pass --privacy-proof-reviewed")
    if not privacy.enabled:
        print(BLUR_OFF)
        if args.privacy_proof_reviewed:
            print("--privacy-proof-reviewed has no effect: no proof masks are used")

    try:
        config = load_config()
        paths = build_paths(config, create=True)
        setup_logging(paths.log_file)
        if not privacy.enabled:
            logger.warning(BLUR_OFF)
        ingest = load_ingest_settings()
        profiles = load_render_profiles()
        content_settings = load_content_settings()
        tools = Tools.find()

        folder = paths.store_dir / "shot_plans"
        item = approved_plan(folder, args.plan)
        source_refs = check_sources(item.plan, Path(ingest.source))
        with FactStore(
            paths.store_dir / "content.db",
            content_settings.repeat_similarity_threshold,
        ) as store:
            fact = approved_fact(
                item.plan,
                store,
                paths.store_dir / "content",
            )
        plan_ref_value = plan_ref(item)
    except (
        ConfigError,
        IngestConfigError,
        RenderProfileError,
        ContentConfigError,
        RenderInputError,
        StoreError,
        ContractError,
        ToolError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    lock = lock_dir(config.project_root, paths.work_dir)
    job = f"render --plan {Path(args.plan).name}"
    for name in platforms or ():
        job += f" --platform {name}"
    try:
        with JobLock(lock, job):
            return _final_render(
                config.project_root,
                paths,
                tools,
                privacy,
                profiles,
                item,
                plan_ref_value,
                fact,
                source_refs,
                platforms,
            )
    except (JobLockError, RunManifestError, FinalRenderError, ChainError, AudioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _final_render(
    project_root: Path,
    paths: Any,
    tools: Tools,
    privacy: Any,
    profiles: Any,
    item: Any,
    plan_ref_value: Any,
    fact: Any,
    source_refs: dict[str, Any],
    platforms: tuple[str, ...] | None,
) -> int:
    plan = item.plan
    runs_dir = paths.work_dir / "runs"
    command = [
        "python",
        "-m",
        "vienna_daily.render",
        "--plan",
        Path(item.path).name,
    ]
    for name in platforms or ():
        command.extend(["--platform", name])
    blur = privacy is None or privacy.enabled
    recorder = RunRecorder(
        "render",
        runs_dir,
        project_root,
        command,
        datetime.now,
        tools=("ffmpeg", "ffprobe"),
        models={"privacy": tuple(versions().keys()) if blur else ()},
    )
    recorder.detail("privacy_blur", blur)
    recorder.add_input(plan_ref_value)
    recorder.add_input(fact.file)
    for ref in source_refs.values():
        recorder.add_input(ref)

    try:
        with recorder:
            video_settings = load_video_settings()
            config_hash = config_sha256(project_root)  # before rendering: fail early
            chain = render_videos(
                plan,
                profiles,
                stream(tools),
                MaskStore.for_plan(
                    paths.work_dir,
                    item.path,
                    item.sha256,
                    privacy,
                    tools,
                )
                if blur
                else None,
                privacy,
                video_settings,
                tools,
                paths.work_dir / "render" / item.path.stem,
                overlay=fact.spec,
                output_dir=paths.output_dir,
                platforms=platforms,
            )
            try:
                outputs = _finish_outputs(
                    project_root, tools, profiles, plan, chain, video_settings, config_hash,
                    plan_ref_value, fact, source_refs, blur,
                )  # fmt: skip
            except BaseException:  # Ctrl+C too: a half-muxed folder must not stay either
                # a silent or failed MP4 must not stay where review looks, nor block a re-run;
                # the run record names where the files went, never the old (now empty) paths
                clip_dirs = {
                    video.parent
                    for platform_profiles in chain.platform_videos.values()
                    for video in platform_profiles.values()
                }
                moved = set_aside(clip_dirs, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
                recorder.detail("set_aside", [str(path) for path in moved])
                raise
            for output in outputs:  # only a run whose every output passed QA records them
                recorder.add_output(output)
            for platform, platform_profiles in chain.platform_videos.items():
                for profile_name, video in platform_profiles.items():
                    print(f"{platform}/{profile_name}: {video}")
            if not blur:
                print(BLUR_OFF)
    except AudioError:
        raise
    except ChainError:
        raise
    except (OSError, AnalysisError) as exc:
        raise FinalRenderError(str(exc)) from exc
    return 0


def _finish_outputs(
    project_root: Path,
    tools: Tools,
    profiles: Any,
    plan: Any,
    chain: Any,
    video_settings: Any,
    config_hash: str,
    plan_ref_value: Any,
    fact: Any,
    source_refs: dict[str, Any],
    blur: bool = True,
) -> list[Any]:
    """Mux the normalised audio into every distributed video, run QA and write its manifest;
    raise FinalRenderError on the first failed QA (its manifest is written first). Returns
    the finished videos' file references."""
    outputs = []
    shot_by_id = {shot.id: shot for shot in plan.shots}
    for platform_profiles in chain.platform_videos.values():
        for profile_name, video in platform_profiles.items():
            profile = profiles[profile_name]
            shots = tuple(shot_by_id[shot_id] for shot_id in plan.profiles[profile_name].shots)
            temp = video.with_name(video.stem + ".audio.tmp.mp4")
            if temp.exists():
                temp.unlink()
            mux_audio(tools, video, shots, temp)
            temp.replace(video)

            profile_video = chain.videos[profile_name]
            qa = qa_output(
                tools,
                video,
                profile,
                profile_video.encoder,
                # a section fade is black for a few frames only, never this long
                max_black_seconds=max(0.1, video_settings.fade_seconds),
                expect_sound=any(shot.audio_lufs is not None for shot in shots),
            )
            used_shots = tuple(
                RenderedShot(id=shot.id, clip=shot.clip, start=shot.start, end=shot.end)
                for shot in shots
            )
            output = file_ref("video", video)
            write_render_manifest(
                video.with_suffix(".json"),
                date=plan.date,
                code=code_version(project_root),
                config_sha256=config_hash,
                tools=tools,
                profile=profile,
                encoder=profile_video.encoder,
                plan_ref=plan_ref_value,
                fact_ref=fact.file,
                sources=tuple(source_refs.values()),
                shots=used_shots,
                stats=chain.shots,
                output=output,
                qa=qa,
                blur=blur,
            )
            failed = [f"{check.name} ({check.detail})" for check in qa if not check.ok]
            if failed:
                raise FinalRenderError(f"QA failed for {video}: {', '.join(failed)}")
            outputs.append(output)
    return outputs
