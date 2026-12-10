"""render.cli (Stage 7 first cut): `python -m vienna_daily.render --plan PLAN`."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from test_approval import draft
from test_render_inputs import a_plan

from vienna_daily.content.daily_fact import review
from vienna_daily.content.store import FactStore
from vienna_daily.contracts import ROW_CONTENT_FIELDS, StoredFact, validate, write_fact_file
from vienna_daily.contracts.fact import fact_file_path
from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.core.config import Config
from vienna_daily.ingest.settings import load_ingest_settings
from vienna_daily.render import cli
from vienna_daily.render import privacy_masks as mask_module
from vienna_daily.render.chain import ChainResult, ProfileVideo
from vienna_daily.render.privacy_masks import (
    ShotMasks,
    mask_key,
    proof_folder,
    shot_masks,
    write_all,
)
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.proof import OUTPUT_FPS
from vienna_daily.scenes.analysis import Tools
from vienna_daily.scenes.plan import decide, write_plan

FACT_DAY = "2026-11-30"  # the date of the test fact (test_approval.DAY)
AT = "2026-12-07T09:00:00+01:00"
FFMPEG = "ffmpeg version 9.1 (test)"  # what the fake `ffmpeg -version` prints
PLAN = f"shot-plan-{FACT_DAY}-01.json"
S = load_privacy_settings()


def fake_render(
    plan: ShotPlan,
    profiles: Mapping[str, Any],
    frames: Any,
    masks: Any,
    privacy: Any,
    video: Any,
    tools: Any,
    work: Path,
    encoders: Any = None,
) -> ChainResult:
    """The chain without ffmpeg: one small file per profile, as `render_videos` would."""
    work.mkdir(parents=True, exist_ok=True)
    videos: dict[str, ProfileVideo] = {}
    for name in plan.profiles:
        path = work / f"{name}-video.mp4"
        path.write_bytes(b"video " + name.encode())
        videos[name] = ProfileVideo(name, "libx264", path, 10)
    return ChainResult(videos, [])


def fake_sound(*args: Any, **kwargs: Any) -> Path:
    """The sound of a profile without ffmpeg (`test_render_audio` tests the real steps)."""
    return Path("sound.wav")


def fake_mux(video: Path, sound: Path, target: Path, profile: Any, tools: Any) -> Path:
    """The mux without ffmpeg: the picture's bytes, so the output can be checked."""
    target.write_bytes(video.read_bytes())
    return target


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    config = Config(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "data" / "work",
        store_dir=tmp_path / "data" / "store",
        output_dir=tmp_path / "data" / "output",
        timezone="Europe/Vienna",
    )
    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "setup_logging", lambda path: None)
    monkeypatch.setattr(cli, "code_version", lambda root: "abc1234")
    monkeypatch.setattr(
        Tools, "find", classmethod(lambda cls: cls("ffmpeg", "ffprobe", version="9.1"))
    )
    monkeypatch.setattr(mask_module, "ffmpeg_build", lambda tools: FFMPEG)
    source = dataclasses.replace(load_ingest_settings(), source=tmp_path / "used")
    monkeypatch.setattr(cli, "load_ingest_settings", lambda: source)
    monkeypatch.setattr(cli, "render_videos", fake_render)
    monkeypatch.setattr(cli, "build_sound", fake_sound)
    monkeypatch.setattr(cli, "mux_sound", fake_mux)
    return config


def a_stored_plan(config: Config, approve: bool = True) -> ShotPlan:
    """An (APPROVED) plan of the fact's date, from tiny real files in <project_root>/used."""
    plan = a_plan(config.project_root / "used").model_copy(update={"date": FACT_DAY})
    path = config.store_dir / "shot_plans" / PLAN
    write_plan(path, plan)
    if approve:
        decide(path, "approved", 30, AT)
    return plan


def a_fact(config: Config) -> None:
    """The test fact of test_approval, stored as a draft and approved by the review."""
    content = config.store_dir / "content"
    config.store_dir.mkdir(parents=True, exist_ok=True)
    with FactStore(config.store_dir / "content.db", 0.6) as store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        store.add(validate(StoredFact, row, "row"))
        write_fact_file(fact_file_path(content, FACT_DAY), fact)
        assert review(
            FACT_DAY, "approve", store, content, lambda: datetime.fromisoformat(AT), lambda _: "y"
        )


def plan_sha256(config: Config) -> str:
    return hashlib.sha256((config.store_dir / "shot_plans" / PLAN).read_bytes()).hexdigest()


def proof_masks(config: Config, plan: ShotPlan, short: int = 0) -> Path:
    """The proof's masks of every shot, with the key this configuration renders with
    (`short`: that many detected frames fewer, as a shot the proof read only in part)."""
    path = config.store_dir / "shot_plans" / PLAN
    key = mask_key(plan_sha256(config), S, FFMPEG)
    every = S.detection.every_nth_frame
    masks: list[ShotMasks] = []
    for shot in plan.shots:
        total = round((shot.end - shot.start) * OUTPUT_FPS)
        count = math.ceil(total / every) - short
        masks.append(shot_masks(key, shot, [[]] * count, [[]] * count))
    folder = proof_folder(config.work_dir, path) / "masks"
    write_all(folder, masks)
    return folder


# ------------------------------------------------------------------------------------- ok

def test_a_dry_run_checks_everything_and_writes_no_video(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    folder = proof_masks(project, plan)
    assert cli.main(["--plan", PLAN, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Code: abc1234" in out and f"Plan {PLAN}: " in out
    assert f"Daily Fact for {FACT_DAY}: approved" in out
    assert f"Proof masks: {len(plan.shots)} shots checked in {folder}" in out
    assert "inside its safe zone" in out and "Text long_16x9: frames " in out
    assert "Would write " in out and "Dry run: no video written." in out
    assert not (project.output_dir / "video").exists()  # nothing written, not even the folder


def test_the_video_of_every_profile_is_written(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    proof_masks(project, plan)
    assert cli.main(["--plan", PLAN]) == 0
    out = capsys.readouterr().out
    for name in sorted(plan.profiles):
        target = project.output_dir / "video" / f"daily_fact_{FACT_DAY}_{name}.mp4"
        assert target.read_bytes() == b"video " + name.encode()
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert f"SHA-256 {digest}" in out  # the exact copy, named with its hash
    assert "Segments: " in out and "Review the videos before anything is published" in out
    assert "sound -14 LUFS" in out  # the loudness the sound was normalised to


def test_a_second_run_replaces_the_same_outputs(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    proof_masks(project, plan)
    assert cli.main(["--plan", PLAN]) == 0
    capsys.readouterr()
    assert cli.main(["--plan", PLAN]) == 0  # a re-render, never refused
    target = project.output_dir / "video" / f"daily_fact_{FACT_DAY}_long_16x9.mp4"
    assert target.is_file() and not list(target.parent.glob(".*.tmp"))


# ------------------------------------------------------------------------------- refusals

def test_the_plan_name_is_asked_for_when_it_is_not_given(
    project: Config,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    proof_masks(project, plan)
    monkeypatch.setattr("builtins.input", lambda prompt: f"  {PLAN}  ")  # the menu: no arguments
    assert cli.main(["--dry-run"]) == 0
    assert f"Plan {PLAN}: " in capsys.readouterr().out


def test_an_empty_answer_renders_nothing(
    project: Config,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "  ")
    assert cli.main([]) == 1
    assert "no shot plan was given" in capsys.readouterr().err
    assert not (project.output_dir / "video").exists()


def test_an_unapproved_plan_is_refused(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    a_stored_plan(project, approve=False)
    a_fact(project)
    assert cli.main(["--plan", PLAN, "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "is not decided: only an APPROVED shot plan is rendered" in err


def test_a_date_without_an_approved_fact_is_refused(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    a_stored_plan(project)
    assert cli.main(["--plan", PLAN, "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "no Daily Fact store at" in err and "approve it first" in err
    assert not (project.store_dir / "content.db").exists()  # precious: never created to look


def test_a_missing_proof_is_refused(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    a_stored_plan(project)
    a_fact(project)
    assert cli.main(["--plan", PLAN]) == 1
    err = capsys.readouterr().err
    assert "no proof masks for shot" in err and "re-run the proof" in err
    assert not (project.output_dir / "video").exists()


def test_a_proof_made_for_other_settings_is_refused(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    folder = proof_masks(project, plan)
    for path in folder.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["key"]["plan_sha256"] = "0" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["--plan", PLAN]) == 1
    assert "were made for another plan_sha256" in capsys.readouterr().err


def test_a_proof_that_read_less_of_a_shot_is_refused(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = a_stored_plan(project)
    a_fact(project)
    proof_masks(project, plan, short=1)
    assert cli.main(["--plan", PLAN]) == 1
    assert "detected frames, the shot needs" in capsys.readouterr().err
    assert not (project.output_dir / "video").exists()


def test_an_unknown_plan_is_refused(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--plan", "shot-plan-2026-11-30-09.json"]) == 1
    assert "no shot plan shot-plan-2026-11-30-09.json" in capsys.readouterr().err
