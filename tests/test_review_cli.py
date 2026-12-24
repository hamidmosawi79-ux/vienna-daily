from __future__ import annotations

import json
from pathlib import Path

import pytest

from vienna_daily.content.settings import load_content_settings
from vienna_daily.content.store import FactStore
from vienna_daily.contracts import (
    FactFile,
    FactVerification,
    FileRef,
    PublishPlan,
    QaCheck,
    RenderedShot,
    RenderManifest,
    ReviewDecision,
    ReviewPackage,
    SourceRef,
    StoredFact,
    content_sha256,
    validate,
)
from vienna_daily.core.run_manifest import file_ref
from vienna_daily.edit.profiles import load_render_profiles
from vienna_daily.review.cli import (
    ReviewError,
    _record_decision,
    _reviewed_output,
    _write_create_only,
    plan_package_files,
    prepare,
)

DAY = "2026-12-07"
PROFILE = load_render_profiles()["long_16x9"]


def fact_file(path: Path) -> FactFile:
    source = SourceRef(title="City archive", url="https://example.test/source", resolved=True)
    fact = FactFile(
        schema_version=1,
        date=DAY,
        category="history",
        topic="A Vienna fact",
        english="A verified fact.",
        persian="یک واقعیت تأییدشده.",
        research_answer="Verified from the city archive.",
        sources=(source,),
        screen_source="https://example.test/source",
        verification=FactVerification(
            verdict="SUPPORTED",
            answer="Verified",
            sources=(source,),
            official_source=True,
        ),
        models={},
        token_usage={},
        created_at="2026-12-07T10:00:00+01:00",
        status="approved",
        approved_at="2026-12-07T10:01:00+01:00",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(fact.model_dump_json(), encoding="utf-8")
    return fact


def render_output(root: Path, qa_ok: bool = True) -> tuple[Path, Path, FactFile]:
    fact_path = root / "data" / "store" / "content" / f"{DAY}_daily_fact.json"
    fact = fact_file(fact_path)
    clip = root / "data" / "output" / "youtube" / f"daily_fact_{DAY}"
    clip.mkdir(parents=True)
    video = clip / f"{PROFILE.name}.mp4"
    video.write_bytes(b"finished video")
    manifest_path = video.with_suffix(".json")
    manifest = RenderManifest(
        schema_version=1,
        date=DAY,
        created_at="2026-12-07T10:00:00+01:00",
        code="test",
        config_sha256="0" * 64,
        versions={"ffmpeg": "test"},
        profile=PROFILE,
        encoder="libx264",
        plan=FileRef(role="shot_plan", path=str(root / "plan.json"), size=1, sha256="1" * 64),
        fact=file_ref("fact", fact_path),
        sources=(FileRef(role="source", path=str(root / "source.mp4"), size=1, sha256="2" * 64),),
        shots=(RenderedShot(id="s001", clip="clip.mp4", start=0, end=2),),
        output=file_ref("video", video),
        qa=(QaCheck(name="profile", ok=qa_ok), QaCheck(name="audio", ok=True)),
    )
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    return video, fact_path, fact


def test_reviewed_output_checks_hash_manifest_identity_and_qa(tmp_path: Path) -> None:
    video, _, _ = render_output(tmp_path)

    reviewed = _reviewed_output(
        tmp_path,
        tmp_path / "data" / "output",
        DAY,
        "youtube",
        PROFILE.name,
        PROFILE,
    )

    assert reviewed.video.sha256 == file_ref("video", video).sha256
    assert reviewed.successful_qa == ("profile", "audio")
    assert not reviewed.blurred


@pytest.mark.parametrize(
    ("qa_ok", "mutate", "message"),
    [
        (False, False, "render QA failed"),
        (True, True, "checksum/size does not match"),
    ],
)
def test_reviewed_output_rejects_failed_qa_or_changed_video(
    tmp_path: Path, qa_ok: bool, mutate: bool, message: str
) -> None:
    video, _, _ = render_output(tmp_path, qa_ok)
    if mutate:
        video.write_bytes(b"changed video")

    with pytest.raises(ReviewError, match=message):
        _reviewed_output(
            tmp_path,
            tmp_path / "data" / "output",
            DAY,
            "youtube",
            PROFILE.name,
            PROFILE,
        )


def test_prepare_writes_one_create_only_plan_per_profile_and_platform(tmp_path: Path) -> None:
    _, fact_path, fact = render_output(tmp_path)
    output_dir = tmp_path / "data" / "output"
    paths = prepare(
        tmp_path,
        output_dir,
        fact_path,
        fact,
        ("youtube",),
        ("youtube",),
        {PROFILE.name: PROFILE},
    )
    folder = output_dir / "youtube" / f"daily_fact_{DAY}"
    plan_path = folder / f"publish_plan_{PROFILE.name}.json"
    caption_path = folder / f"caption_{PROFILE.name}.txt"
    package_path = folder / "review_package.json"
    assert set(paths) == {plan_path, caption_path, package_path, folder / "review.md"}

    plan = validate(PublishPlan, json.loads(plan_path.read_text(encoding="utf-8")), str(plan_path))
    package = validate(
        ReviewPackage,
        json.loads(package_path.read_text(encoding="utf-8")),
        str(package_path),
    )
    assert plan.job.platform == "youtube" and plan.job.profile == PROFILE.name
    assert plan.result.status == "dry_run" and plan.approval_status == "pending"
    assert plan.caption.sha256 == file_ref("caption", caption_path).sha256
    assert package.status == "pending_review"
    assert package.plans[0].sha256 == file_ref("publish_plan", plan_path).sha256
    report = (folder / "review.md").read_text(encoding="utf-8")
    assert "nothing was uploaded" in report.lower()
    assert "Privacy blur: OFF" in report  # the manifest names no detection models

    original = plan_path.read_bytes()
    with pytest.raises(ReviewError, match="nothing was overwritten"):
        prepare(
            tmp_path,
            output_dir,
            fact_path,
            fact,
            ("youtube",),
            ("youtube",),
            {PROFILE.name: PROFILE},
        )
    assert plan_path.read_bytes() == original


def test_prepare_refuses_unconfigured_platform_before_writing(tmp_path: Path) -> None:
    _, fact_path, fact = render_output(tmp_path)
    with pytest.raises(ReviewError, match="not configured"):
        prepare(
            tmp_path,
            tmp_path / "data" / "output",
            fact_path,
            fact,
            ("tiktok",),
            ("youtube",),
            {PROFILE.name: PROFILE},
        )
    assert not list((tmp_path / "data" / "output").rglob("publish_plan_*.json"))


def test_decision_is_per_output_create_only_and_bound_to_approved_fact(
    tmp_path: Path,
) -> None:
    _, fact_path, fact = render_output(tmp_path)
    output_dir = tmp_path / "data" / "output"
    store_dir = tmp_path / "data" / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    with FactStore(store_dir / "content.db", 0.6) as store:
        store.add(
            StoredFact(
                date=fact.date,
                topic=fact.topic,
                english=fact.english,
                persian=fact.persian,
                sources=fact.sources,
                status="draft",
                created_at=fact.created_at,
                research_answer=fact.research_answer,
                verification=fact.verification,
            )
        )
        store.set_status(
            fact.date,
            "approved",
            fact.approved_at,
            content_sha256(fact),
        )

    planned = plan_package_files(
        tmp_path,
        output_dir,
        fact_path,
        fact,
        ("youtube",),
        ("youtube",),
        {PROFILE.name: PROFILE},
    )
    _write_create_only(planned)
    plan_path = output_dir / "youtube" / f"daily_fact_{DAY}" / f"publish_plan_{PROFILE.name}.json"

    decision_path = _record_decision(
        plan_path,
        "approved",
        "Reviewed for this output.",
        tmp_path,
        output_dir,
        store_dir,
        tmp_path / "data" / "work",
        load_content_settings(),
        ("youtube",),
        {PROFILE.name: PROFILE},
        "youtube",
        ["python", "-m", "vienna_daily.review", "--approve", str(plan_path)],
    )

    decision = validate(
        ReviewDecision,
        json.loads(decision_path.read_text(encoding="utf-8")),
        str(decision_path),
    )
    assert decision.decision == "approved"
    assert decision.plan.sha256 == file_ref("publish_plan", plan_path).sha256
    with pytest.raises(ReviewError, match="already exists"):
        _record_decision(
            plan_path,
            "rejected",
            "",
            tmp_path,
            output_dir,
            store_dir,
            tmp_path / "data" / "work",
            load_content_settings(),
            ("youtube",),
            {PROFILE.name: PROFILE},
            "youtube",
            ["python", "-m", "vienna_daily.review", "--reject", str(plan_path)],
        )
