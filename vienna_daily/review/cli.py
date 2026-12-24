"""Prepare a per-platform, per-output review package without network access or credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from vienna_daily.content.settings import (
    ContentConfigError,
    ContentSettings,
    load_content_settings,
)
from vienna_daily.content.store import ApprovalError, FactStore, StoreError
from vienna_daily.contracts import (
    Contract,
    ContractError,
    FactFile,
    FileRef,
    PublishJob,
    PublishPlan,
    PublishResult,
    RenderManifest,
    ReviewDecision,
    ReviewPackage,
    fact_file_path,
    publish_key,
    validate,
)
from vienna_daily.contracts.render import RenderProfile
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.run_manifest import RunManifestError, RunRecorder, file_ref
from vienna_daily.edit.profiles import (
    RenderProfileError,
    load_render_platforms,
    load_render_profiles,
)


class ReviewError(Exception):
    """The review package could not be prepared safely."""


@dataclass(frozen=True)
class PlannedFile:
    path: Path
    content: str


@dataclass(frozen=True)
class ReviewedOutput:
    platform: str
    profile: str
    directory: Path
    video: FileRef
    manifest: FileRef
    successful_qa: tuple[str, ...]
    blurred: bool  # False: rendered with the privacy blur switched off


BLUR_OFF = "OFF: faces and number plates are visible"


def _unblurred(manifest: Path) -> bool:
    """The (already checked) render manifest says the blur was switched off."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return not validate(RenderManifest, data, str(manifest)).privacy_blur


def _checked_day(value: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ReviewError(f"invalid date {value!r}; expected YYYY-MM-DD") from None
    if parsed.isoformat() != value:
        raise ReviewError(f"invalid date {value!r}; expected YYYY-MM-DD")
    return value


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _reviewed_output(
    project_root: Path,
    output_dir: Path,
    day: str,
    platform: str,
    profile_name: str,
    profile: RenderProfile,
) -> ReviewedOutput:
    clip_dir = output_dir / platform / f"daily_fact_{day}"
    video = clip_dir / f"{profile_name}.mp4"
    manifest_path = video.with_suffix(".json")
    try:
        for folder in (output_dir, output_dir / platform, clip_dir):
            if _is_link(folder):
                raise ReviewError(f"render output path must not be a link: {folder}")
            if not folder.is_dir():
                raise ReviewError(f"render output folder not found: {folder}")
        if _is_link(video) or _is_link(manifest_path):
            raise ReviewError(f"rendered video and manifest must not be links: {video}")
        video_before = video.stat()
        manifest_before = manifest_path.stat()
        manifest = validate(
            RenderManifest,
            json.loads(manifest_path.read_text(encoding="utf-8")),
            str(manifest_path),
        )
        video_ref = file_ref("video", video)
        manifest_ref = file_ref("render_manifest", manifest_path)
        video_after = video.stat()
        manifest_after = manifest_path.stat()
    except ReviewError:
        raise
    except FileNotFoundError as exc:
        raise ReviewError(f"rendered video or manifest not found: {exc.filename}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError, ContractError) as exc:
        raise ReviewError(f"render output cannot be verified for {video}: {exc}") from exc

    if (
        video_before.st_size != video_after.st_size
        or video_before.st_mtime_ns != video_after.st_mtime_ns
        or manifest_before.st_size != manifest_after.st_size
        or manifest_before.st_mtime_ns != manifest_after.st_mtime_ns
    ):
        raise ReviewError(f"render output changed while being checked: {video}")
    expected_video = video.resolve()
    manifest_video = Path(manifest.output.path)
    if not manifest_video.is_absolute():
        manifest_video = project_root / manifest_video
    if manifest.date != day or manifest.profile != profile:
        raise ReviewError(
            f"render manifest date/profile do not match {day} / {profile_name}: {video}"
        )
    if manifest.output.role != "video" or manifest_video.resolve() != expected_video:
        raise ReviewError(f"render manifest points to a different video: {manifest_path}")
    if (
        manifest.output.sha256 is None
        or video_ref.sha256 != manifest.output.sha256
        or video_ref.size != manifest.output.size
    ):
        raise ReviewError(f"rendered video checksum/size does not match its manifest: {video}")
    if not manifest.qa:
        raise ReviewError(f"render manifest has no QA checks: {manifest_path}")
    failed = [check.name for check in manifest.qa if not check.ok]
    if failed:
        raise ReviewError(f"render QA failed for {video}: {', '.join(failed)}")
    return ReviewedOutput(
        platform=platform,
        profile=profile_name,
        directory=clip_dir,
        video=video_ref,
        manifest=manifest_ref,
        successful_qa=tuple(check.name for check in manifest.qa),
        blurred=manifest.privacy_blur,
    )


def _json_text(model: Contract) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def _description(fact: FactFile) -> str:
    lines = [fact.english, fact.persian]
    sources = [f"- {source.title}: {source.url}" for source in fact.sources if source.resolved]
    if sources:
        lines.extend(("", "Sources:", *sources))
    return "\n\n".join(lines)


def _plan_file(
    fact: FactFile,
    fact_path: Path,
    reviewed: ReviewedOutput,
    created_at: str,
) -> tuple[PlannedFile, PlannedFile]:
    job = validate(
        PublishJob,
        {
            "fact_date": fact.date,
            "video": reviewed.video.path,
            "platform": reviewed.platform,
            "profile": reviewed.profile,
            "title": fact.topic,
            "description": _description(fact),
            "tags": (fact.category,),
        },
        f"publish job {reviewed.platform}/{reviewed.profile}",
    )
    result = validate(
        PublishResult,
        {
            "key": publish_key(reviewed.video.sha256 or "", reviewed.platform, reviewed.profile),
            "video_sha256": reviewed.video.sha256,
            "platform": reviewed.platform,
            "profile": reviewed.profile,
            "status": "dry_run",
        },
        f"dry-run result {reviewed.platform}/{reviewed.profile}",
    )
    caption_path = reviewed.directory / f"caption_{reviewed.profile}.txt"
    caption_content = f"{job.title}\n\n{job.description}\n"
    caption_ref = validate(
        FileRef,
        {
            "role": "caption",
            "path": str(caption_path),
            "size": len(caption_content.encode("utf-8")),
            "sha256": hashlib.sha256(caption_content.encode("utf-8")).hexdigest(),
        },
        f"caption reference {caption_path}",
    )
    path = reviewed.directory / f"publish_plan_{reviewed.profile}.json"
    plan = validate(
        PublishPlan,
        {
            "schema_version": PublishPlan.VERSION,
            "created_at": created_at,
            "job": job,
            "result": result,
            "fact": file_ref("fact", fact_path),
            "caption": caption_ref,
            "video": reviewed.video,
            "render_manifest": reviewed.manifest,
            "successful_qa": reviewed.successful_qa,
            "approval_status": "pending",
        },
        str(path),
    )
    return PlannedFile(path, _json_text(plan)), PlannedFile(caption_path, caption_content)


def _package_files(
    fact_path: Path,
    fact_ref: FileRef,
    fact: FactFile,
    platform: str,
    reviewed: Sequence[ReviewedOutput],
    created_at: str,
) -> tuple[PlannedFile, ...]:
    output_files = tuple(_plan_file(fact, fact_path, output, created_at) for output in reviewed)
    plans = tuple(pair[0] for pair in output_files)
    captions = tuple(pair[1] for pair in output_files)
    plan_refs = tuple(
        validate(
            FileRef,
            {
                "role": "publish_plan",
                "path": str(plan.path),
                "size": len(plan.content.encode("utf-8")),
                "sha256": hashlib.sha256(plan.content.encode("utf-8")).hexdigest(),
            },
            f"publish plan reference {plan.path}",
        )
        for plan in plans
    )
    package_path = reviewed[0].directory / "review_package.json"
    package = validate(
        ReviewPackage,
        {
            "schema_version": ReviewPackage.VERSION,
            "date": fact.date,
            "created_at": created_at,
            "platform": platform,
            "fact": fact_ref,
            "plans": plan_refs,
            "status": "pending_review",
        },
        str(package_path),
    )
    report_lines = [
        f"# Review package: {platform} / {fact.date}",
        "",
        "Initial status: pending review. Each output requires a separate decision record.",
        "Mode: dry run only; no platform API or credential was accessed and nothing was uploaded.",
        f"Fact: {fact_path}",
        f"Topic: {fact.topic}",
        "",
        "## Outputs",
    ]
    for output, plan in zip(reviewed, plans, strict=True):
        report_lines.extend(
            (
                "",
                f"### {output.profile}",
                f"- Video: {output.video.path}",
                f"- Caption: {output.directory / f'caption_{output.profile}.txt'}",
                f"- Render manifest: {output.manifest.path}",
                f"- Successful QA: {', '.join(output.successful_qa)}",
                "- Privacy blur: " + ("on" if output.blurred else BLUR_OFF),
                f"- Would-upload plan: {plan.path}",
                f"- Decision record: review_decision_{output.profile}.json "
                "(written only after an explicit decision)",
            )
        )
    return (
        *plans,
        *captions,
        PlannedFile(package_path, _json_text(package)),
        PlannedFile(reviewed[0].directory / "review.md", "\n".join(report_lines) + "\n"),
    )


def _write_create_only(files: Sequence[PlannedFile]) -> tuple[Path, ...]:
    existing = [str(file.path) for file in files if file.path.exists() or _is_link(file.path)]
    if existing:
        raise ReviewError(
            "review output already exists; nothing was overwritten: " + ", ".join(existing)
        )

    created: list[Path] = []
    try:
        for file in files:
            with file.path.open("x", encoding="utf-8", newline="\n") as handle:
                created.append(file.path)
                handle.write(file.content)
                handle.flush()
                os.fsync(handle.fileno())
    except OSError as exc:
        rollback_errors: list[str] = []
        for path in reversed(created):
            try:
                path.unlink()
            except OSError as rollback_exc:
                rollback_errors.append(f"{path}: {rollback_exc}")
        message = f"could not create review package: {exc}"
        if rollback_errors:
            message += "; rollback failed: " + "; ".join(rollback_errors)
        else:
            message += "; files created by this attempt were removed"
        raise ReviewError(message) from exc
    return tuple(file.path for file in files)


def prepare(
    project_root: Path,
    output_dir: Path,
    fact_path: Path,
    fact: FactFile,
    platforms: Sequence[str],
    configured_platforms: Sequence[str],
    profiles: Mapping[str, RenderProfile],
) -> tuple[Path, ...]:
    return _write_create_only(
        plan_package_files(
            project_root,
            output_dir,
            fact_path,
            fact,
            platforms,
            configured_platforms,
            profiles,
        )
    )


def plan_package_files(
    project_root: Path,
    output_dir: Path,
    fact_path: Path,
    fact: FactFile,
    platforms: Sequence[str],
    configured_platforms: Sequence[str],
    profiles: Mapping[str, RenderProfile],
) -> tuple[PlannedFile, ...]:
    """Validate every requested render before writing any create-only review output."""
    if not platforms:
        raise ReviewError("no platforms were selected")
    if len(set(platforms)) != len(platforms):
        raise ReviewError("platforms must not be repeated")
    unavailable = [platform for platform in platforms if platform not in configured_platforms]
    if unavailable:
        raise ReviewError(f"platforms are not configured in render.yaml: {', '.join(unavailable)}")
    if not profiles:
        raise ReviewError("no render profiles are configured")

    fact_ref = file_ref("fact", fact_path)
    reviewed = tuple(
        _reviewed_output(project_root, output_dir, fact.date, platform, name, profile)
        for platform in platforms
        for name, profile in profiles.items()
    )
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    planned: list[PlannedFile] = []
    for platform in platforms:
        platform_outputs = tuple(output for output in reviewed if output.platform == platform)
        planned.extend(
            _package_files(fact_path, fact_ref, fact, platform, platform_outputs, created_at)
        )
    return tuple(planned)


def _validate_plan_for_decision(
    plan_path: Path,
    output_dir: Path,
    project_root: Path,
    content_dir: Path,
    fact_store: FactStore,
    configured_platforms: Sequence[str],
    profiles: Mapping[str, RenderProfile],
    expected_platform: str | None,
) -> tuple[PublishPlan, FileRef]:
    try:
        if _is_link(plan_path) or not plan_path.is_file():
            raise ReviewError(f"publish plan not found or is a link: {plan_path}")
        plan = validate(
            PublishPlan,
            json.loads(plan_path.read_text(encoding="utf-8")),
            str(plan_path),
        )
    except ReviewError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ContractError) as exc:
        raise ReviewError(f"publish plan cannot be verified: {exc}") from exc

    video_path = Path(plan.job.video)
    expected_plan = video_path.parent / f"publish_plan_{plan.job.profile}.json"
    if plan_path.resolve() != expected_plan.resolve():
        raise ReviewError("publish plan is not beside its matching platform/profile video")
    if plan.job.platform not in configured_platforms:
        raise ReviewError(f"platform {plan.job.platform!r} is no longer configured")
    if expected_platform and plan.job.platform != expected_platform:
        raise ReviewError(f"plan is for {plan.job.platform}, not {expected_platform}")
    profile = profiles.get(plan.job.profile)
    if profile is None:
        raise ReviewError(f"render profile {plan.job.profile!r} is no longer configured")
    fact_path = fact_file_path(content_dir, plan.job.fact_date)
    fact = fact_store.approved(plan.job.fact_date, content_dir)
    if fact is None:
        raise ReviewError(f"Daily Fact {plan.job.fact_date} is no longer approved")
    fact_ref = file_ref("fact", fact_path)
    if fact_ref != plan.fact:
        raise ReviewError("approved Daily Fact changed after this publish plan was prepared")
    reviewed = _reviewed_output(
        project_root,
        output_dir,
        plan.job.fact_date,
        plan.job.platform,
        plan.job.profile,
        profile,
    )
    caption_path = plan_path.parent / f"caption_{plan.job.profile}.txt"
    expected_caption = f"{plan.job.title}\n\n{plan.job.description}\n"
    if (
        reviewed.video != plan.video
        or reviewed.manifest != plan.render_manifest
        or file_ref("caption", caption_path) != plan.caption
        or caption_path.read_text(encoding="utf-8") != expected_caption
    ):
        raise ReviewError(
            "video, caption or render manifest changed after this publish plan was prepared"
        )
    if (
        plan.job.title != fact.topic
        or plan.job.description != _description(fact)
        or plan.result.key
        != publish_key(reviewed.video.sha256 or "", plan.job.platform, plan.job.profile)
    ):
        raise ReviewError("publish plan metadata no longer matches the approved Daily Fact")
    return plan, file_ref("publish_plan", plan_path)


def _record_decision(
    plan_path: Path,
    decision: str,
    note: str,
    config_root: Path,
    output_dir: Path,
    store_dir: Path,
    work_dir: Path,
    content_settings: ContentSettings,
    configured_platforms: Sequence[str],
    profiles: Mapping[str, RenderProfile],
    expected_platform: str | None,
    command: Sequence[str],
) -> Path:
    with FactStore(
        store_dir / "content.db",
        content_settings.repeat_similarity_threshold,
    ) as store:
        plan, plan_ref = _validate_plan_for_decision(
            plan_path,
            output_dir,
            config_root,
            store_dir / "content",
            store,
            configured_platforms,
            profiles,
            expected_platform,
        )

    output = plan_path.parent / f"review_decision_{plan.job.profile}.json"
    model = validate(
        ReviewDecision,
        {
            "schema_version": ReviewDecision.VERSION,
            "plan": plan_ref,
            "decision": decision,
            "decided_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "note": note,
        },
        str(output),
    )
    recorder = RunRecorder(
        "review",
        work_dir / "runs" / "review",
        config_root,
        command,
        datetime.now,
        databases={"content.db": store_dir / "content.db"},
        create_only=True,
    )
    recorder.add_input(plan_ref)
    recorder.add_input(plan.fact)
    recorder.add_input(plan.caption)
    recorder.add_input(plan.video)
    recorder.add_input(plan.render_manifest)
    with recorder as run:
        _write_create_only((PlannedFile(output, _json_text(model)),))
        run.add_output(file_ref("review_decision", output))
        run.count("decisions", 1)
        run.detail("decision", decision)
        run.detail("platform", plan.job.platform)
        run.detail("profile", plan.job.profile)
        if _unblurred(Path(plan.render_manifest.path)):
            run.detail("privacy_blur", False)
            print(f"Privacy blur of this output: {BLUR_OFF}")
    return output


def _decision_plan_path(value: str, project_root: Path, output_dir: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    try:
        resolved = path.resolve(strict=True)
        output_root = output_dir.resolve()
    except OSError as exc:
        raise ReviewError(f"cannot resolve publish plan {path}: {exc}") from exc
    if _is_link(path) or (resolved != output_root and output_root not in resolved.parents):
        raise ReviewError("publish plan must be a regular file inside data/output")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.review",
        description="Prepare or decide a review plan; this command never uploads.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--date", help="prepare a package for this approved Daily Fact date")
    mode.add_argument("--approve", metavar="PLAN", help="approve one output plan")
    mode.add_argument("--reject", metavar="PLAN", help="reject one output plan")
    parser.add_argument("--platform", help="prepare only this configured platform")
    parser.add_argument("--confirm", help="type APPROVE or REJECT to record a human decision")
    parser.add_argument("--note", default="", help="optional decision note (maximum 1000 chars)")
    args = parser.parse_args(argv)

    try:
        day = _checked_day(args.date) if args.date else None
        if args.confirm and day is not None:
            raise ReviewError("--confirm is only valid with --approve or --reject")
        config = load_config(include_secrets=False)
        paths = build_paths(config, create=False)
        setup_logging(paths.log_file)
        content_settings = load_content_settings()
        profiles = load_render_profiles()
        configured_platforms = load_render_platforms()
        if not (paths.store_dir / "content.db").is_file():
            raise ReviewError("content.db was not found; no approved Daily Fact can be verified")
        paths.output_dir.mkdir(parents=True, exist_ok=True)
        paths.work_dir.mkdir(parents=True, exist_ok=True)
        selected = (args.platform,) if args.platform else configured_platforms
        plan_path = (
            _decision_plan_path(args.approve or args.reject, config.project_root, paths.output_dir)
            if args.approve or args.reject
            else None
        )
        decision = "approved" if args.approve else "rejected" if args.reject else None
        required_confirmation = "APPROVE" if decision == "approved" else "REJECT"
        if decision and args.confirm != required_confirmation:
            raise ReviewError(f"recording this decision requires --confirm {required_confirmation}")
    except (
        ConfigError,
        ContentConfigError,
        RenderProfileError,
        OSError,
        ReviewError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    command = [
        "python",
        "-m",
        "vienna_daily.review",
        *(sys.argv[1:] if argv is None else argv),
    ]
    job = f"review --date {day}" if day else f"review --{decision} {plan_path}"
    if args.platform:
        job += f" --platform {args.platform}"
    try:
        with JobLock(lock_dir(config.project_root, paths.work_dir), job):
            if day is None:
                if plan_path is None or decision is None:
                    raise ReviewError("a plan and decision are required")
                result = _record_decision(
                    plan_path,
                    decision,
                    args.note,
                    config.project_root,
                    paths.output_dir,
                    paths.store_dir,
                    paths.work_dir,
                    content_settings,
                    configured_platforms,
                    profiles,
                    args.platform,
                    command,
                )
                print(f"Decision recorded ({decision}): {result}")
                print("No platform API was called and nothing was uploaded.")
                return 0

            with FactStore(
                paths.store_dir / "content.db",
                content_settings.repeat_similarity_threshold,
            ) as store:
                fact = store.approved(day, paths.store_dir / "content")
            if fact is None:
                raise ReviewError(f"no approved Daily Fact exists for {day}")
            fact_path = fact_file_path(paths.store_dir / "content", day)
            planned = plan_package_files(
                config.project_root,
                paths.output_dir,
                fact_path,
                fact,
                selected,
                configured_platforms,
                profiles,
            )
            recorder = RunRecorder(
                "review",
                paths.work_dir / "runs" / "review",
                config.project_root,
                command,
                datetime.now,
                databases={"content.db": paths.store_dir / "content.db"},
                create_only=True,
            )
            recorder.add_input(file_ref("fact", fact_path))
            for platform in selected:
                for profile_name in profiles:
                    video = (
                        paths.output_dir / platform / f"daily_fact_{day}" / f"{profile_name}.mp4"
                    )
                    recorder.add_input(file_ref("video", video))
                    recorder.add_input(file_ref("render_manifest", video.with_suffix(".json")))
            with recorder as run:
                outputs = _write_create_only(planned)
                for output in outputs:
                    run.add_output(file_ref("review_output", output))
                run.count("platforms", len(selected))
                run.count("outputs", len(selected) * len(profiles))
                run.detail("dry_run", True)
                run.detail("network_access", False)
            print(
                f"Review packages created: {len(selected)} platform(s), "
                f"{len(selected) * len(profiles)} output plan(s)"
            )
            for output in outputs:
                print(output)
            for platform in selected:
                for profile_name in profiles:
                    clip = paths.output_dir / platform / f"daily_fact_{day}"
                    if _unblurred(clip / f"{profile_name}.json"):
                        print(f"Privacy blur of {platform}/{profile_name}: {BLUR_OFF}")
            print("Status: pending review; nothing was uploaded.")
            return 0
    except (
        ApprovalError,
        ContractError,
        JobLockError,
        OSError,
        ReviewError,
        RunManifestError,
        StoreError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
