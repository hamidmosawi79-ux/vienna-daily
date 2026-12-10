"""Final render CLI: render, mux normalised audio, run QA and write render manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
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
from vienna_daily.render.audio import AudioError, mux_audio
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


class FinalRenderError(Exception):
    """The final render could not be completed."""


def config_sha256(project_root: Path) -> str:
    """SHA-256 of the Stage 7 render inputs, ordered by file name."""
    digest = hashlib.sha256()
    for name in ("render.yaml", "brand.yaml", "scenes.yaml", "privacy.yaml"):
        path = project_root / "config" / name
        if path.is_file():
            digest.update(name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def qa_output(
    tools: Tools,
    path: Path,
    profile: Any,
    encoder: Encoder,
) -> tuple[QaCheck, ...]:
    """Run the profile, audio and black-frame gates for one finished video."""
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

    try:
        done = tools.run(
            [
                tools.ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,sample_rate,channels",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        audio_data = json.loads(done.stdout) if done.returncode == 0 else {}
        streams = audio_data.get("streams", []) if isinstance(audio_data, dict) else []
        audio_ok = len(streams) == 1
        audio_detail = "AAC audio stream present" if audio_ok else "no usable AAC audio stream"
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        audio_ok = False
        audio_detail = str(exc)
    audio_check = QaCheck(name="audio", ok=audio_ok, detail=audio_detail)

    try:
        done = tools.run(
            [
                tools.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vf",
                "blackdetect=d=0.1:pix_th=0.98",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        stderr = (done.stderr or b"").decode("utf-8", "replace")
        no_black = done.returncode == 0 and "black_start:" not in stderr
        black_check = QaCheck(
            name="no_black_frames",
            ok=no_black,
            detail="no black frame sequence detected" if no_black else stderr[-300:].strip(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        black_check = QaCheck(name="no_black_frames", ok=False, detail=str(exc))

    return profile_check, duration_check, audio_check, black_check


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
        models=versions(),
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
        help="confirm that every generated privacy proof sheet was reviewed by a person",
    )
    parser.add_argument(
        "--platform",
        choices=("youtube", "instagram", "tiktok", "facebook"),
        help="render and distribute only this platform",
    )
    args = parser.parse_args(argv)
    if not args.privacy_proof_reviewed:
        parser.error("review every privacy proof sheet first, then pass --privacy-proof-reviewed")

    try:
        config = load_config()
        paths = build_paths(config, create=True)
        setup_logging(paths.log_file)
        ingest = load_ingest_settings()
        profiles = load_render_profiles()
        privacy = load_privacy_settings()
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
        PrivacyConfigError,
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
    if args.platform:
        job += f" --platform {args.platform}"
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
                args.platform,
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
    platform: str | None,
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
    if platform:
        command.extend(["--platform", platform])
    recorder = RunRecorder(
        "render",
        runs_dir,
        project_root,
        command,
        datetime.now,
        tools=("ffmpeg", "ffprobe"),
        models={"privacy": tuple(versions().keys())},
    )
    recorder.add_input(plan_ref_value)
    recorder.add_input(fact.file)
    for ref in source_refs.values():
        recorder.add_input(ref)

    try:
        with recorder:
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
                ),
                privacy,
                load_video_settings(),
                tools,
                paths.work_dir / "render" / item.path.stem,
                overlay=fact.spec,
                output_dir=paths.output_dir,
                platforms=(platform,) if platform else None,
            )
            for _platform, platform_profiles in chain.platform_videos.items():
                for profile_name, video in platform_profiles.items():
                    profile = profiles[profile_name]
                    pick = plan.profiles[profile_name]
                    shot_by_id = {shot.id: shot for shot in plan.shots}
                    shots = tuple(shot_by_id[shot_id] for shot_id in pick.shots)
                    temp = video.with_name(video.stem + ".audio.tmp.mp4")
                    if temp.exists():
                        temp.unlink()
                    mux_audio(tools, video, shots, temp)
                    temp.replace(video)

                    profile_video = chain.videos[profile_name]
                    qa = qa_output(tools, video, profile, profile_video.encoder)
                    manifest_path = video.with_suffix(".json")
                    used_shots = tuple(
                        RenderedShot(id=shot.id, clip=shot.clip, start=shot.start, end=shot.end)
                        for shot in shots
                    )
                    output = file_ref("video", video)
                    write_render_manifest(
                        manifest_path,
                        date=plan.date,
                        code=code_version(project_root),
                        config_sha256=config_sha256(project_root),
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
                    )
                    recorder.add_output(output)
                    failed = [check.name for check in qa if not check.ok]
                    if failed:
                        raise FinalRenderError(f"QA failed for {video}: {', '.join(failed)}")
            for platform, platform_profiles in chain.platform_videos.items():
                for profile_name, video in platform_profiles.items():
                    print(f"{platform}/{profile_name}: {video}")
    except AudioError:
        raise
    except ChainError:
        raise
    except (OSError, AnalysisError) as exc:
        raise FinalRenderError(str(exc)) from exc
    return 0
