"""python -m vienna_daily.publish: dry run by default, a real upload only with --confirm."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest

from vienna_daily.contracts.publish import PublishJob, PublishPlan, PublishResult
from vienna_daily.core.config import Config
from vienna_daily.publish import cli
from vienna_daily.publish.log import PublishError

SHA = "a" * 64


def plan_text(video: Path) -> str:
    from vienna_daily.contracts.publish import publish_key
    from vienna_daily.contracts.run import FileRef

    def ref(role: str, path: Path, sha: str | None = SHA) -> FileRef:
        return FileRef(role=role, path=str(path), size=1, sha256=sha)

    plan = PublishPlan(
        created_at="2026-12-15T10:00:00+01:00",
        job=PublishJob(
            fact_date="2026-12-07",
            video=str(video),
            platform="youtube",
            profile="long_16x9",
            title="T",
        ),
        result=PublishResult(
            key=publish_key(SHA, "youtube", "long_16x9"),
            video_sha256=SHA,
            platform="youtube",
            profile="long_16x9",
            status="dry_run",
        ),
        fact=ref("fact", video.parent / "fact.json"),
        caption=ref("caption", video.parent / "caption_long_16x9.txt"),
        video=ref("video", video),
        render_manifest=ref("render_manifest", video.with_suffix(".json")),
        successful_qa=("duration",),
    )
    return plan.model_dump_json()


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    video = tmp_path / "long_16x9.mp4"
    video.write_bytes(b"v")
    plan = tmp_path / "publish_plan_long_16x9.json"
    plan.write_text(plan_text(video), encoding="utf-8")
    state: dict[str, Any] = {"real": False, "secrets_loaded": [], "published": [], "plan": plan}

    def config(include_secrets: bool = True) -> Config:
        state["secrets_loaded"].append(include_secrets)
        return Config(
            project_root=tmp_path,
            data_dir=tmp_path / "d",
            work_dir=tmp_path / "w",
            store_dir=tmp_path / "s",
            output_dir=tmp_path / "o",
            timezone="Europe/Vienna",
            dry_run=not state["real"],
        )

    def publish(job: PublishJob, config: Config, *rest: Any) -> PublishResult:
        state["published"].append(job)
        status: Literal["published", "dry_run"] = "published" if state["real"] else "dry_run"
        return PublishResult(
            key=f"{SHA}:youtube:long_16x9",
            video_sha256=SHA,
            platform="youtube",
            profile="long_16x9",
            status=status,
            remote_id="VID" if state["real"] else "",
            url="https://www.youtube.com/watch?v=VID" if state["real"] else "",
        )

    monkeypatch.setattr(cli, "load_config", config)
    monkeypatch.setattr(cli, "is_real", lambda c, f: state["real"])
    monkeypatch.setattr(cli, "publish", publish)
    monkeypatch.setattr(cli, "load_plugins", lambda: None)
    monkeypatch.setattr(cli, "load_render_profiles", lambda: {})
    return state


def test_a_dry_run_reads_no_secrets(setup: dict[str, Any], capsys: Any) -> None:
    assert cli.main(["--plan", str(setup["plan"])]) == 0
    assert setup["secrets_loaded"] == [False]
    assert len(setup["published"]) == 1
    assert "Dry run: nothing was uploaded." in capsys.readouterr().out


def test_confirm_on_a_dry_run_is_refused(setup: dict[str, Any], capsys: Any) -> None:
    assert cli.main(["--plan", str(setup["plan"]), "--confirm", "PUBLISH"]) == 1
    assert setup["published"] == []
    assert "only for a real publish" in capsys.readouterr().err


def test_a_real_publish_needs_the_confirm_word(setup: dict[str, Any], capsys: Any) -> None:
    setup["real"] = True
    assert cli.main(["--plan", str(setup["plan"])]) == 1
    assert cli.main(["--plan", str(setup["plan"]), "--confirm", "yes"]) == 1
    assert setup["published"] == []
    assert setup["secrets_loaded"] == [False, False]
    assert "REAL upload" in capsys.readouterr().err


def test_a_confirmed_real_publish_loads_secrets_and_reports(
    setup: dict[str, Any], capsys: Any
) -> None:
    setup["real"] = True
    assert cli.main(["--plan", str(setup["plan"]), "--confirm", "PUBLISH"]) == 0
    assert setup["secrets_loaded"] == [False, True]
    out = capsys.readouterr().out
    assert "youtube/long_16x9 (publish_plan_long_16x9.json): published" in out
    assert "https://www.youtube.com/watch?v=VID" in out


def test_a_relative_plan_is_read_from_the_project(setup: dict[str, Any]) -> None:
    assert cli.main(["--plan", setup["plan"].name]) == 0


@pytest.mark.parametrize("content", ["{not json", '{"schema_version": 1}'])
def test_a_broken_plan_is_an_error(setup: dict[str, Any], content: str, capsys: Any) -> None:
    setup["plan"].write_text(content, encoding="utf-8")
    assert cli.main(["--plan", str(setup["plan"])]) == 1
    assert setup["published"] == []
    assert capsys.readouterr().err.startswith("error:")


def test_a_file_that_is_not_a_plan_is_refused(setup: dict[str, Any], tmp_path: Path) -> None:
    other = tmp_path / "review_decision_long_16x9.json"
    other.write_text("{}", encoding="utf-8")
    assert cli.main(["--plan", str(other)]) == 1
    assert cli.main(["--plan", str(tmp_path / "publish_plan_missing.json")]) == 1


def test_a_publish_error_is_reported(
    setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    def refuse(*args: Any) -> PublishResult:
        raise PublishError("No enabled publisher 'tiktok' in plugins.yaml")

    monkeypatch.setattr(cli, "publish", refuse)
    assert cli.main(["--plan", str(setup["plan"])]) == 1
    assert "No enabled publisher" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("models", "line"),
    [({"yunet.onnx": SHA}, "on"), ({}, "OFF: faces and number plates are visible")],
)
def test_the_blur_state_of_the_video_is_shown(
    tmp_path: Path, setup: dict[str, Any], capsys: Any, models: dict[str, str], line: str
) -> None:
    from test_review_cli import render_output

    from vienna_daily.contracts import RenderManifest

    assert cli.main(["--plan", str(setup["plan"])]) == 0
    assert "Privacy blur: unknown" in capsys.readouterr().out  # no manifest beside the video
    video, _, _ = render_output(tmp_path / "other")
    manifest = RenderManifest.model_validate_json(video.with_suffix(".json").read_bytes())
    (tmp_path / "long_16x9.json").write_text(
        manifest.model_copy(update={"models": models}).model_dump_json(), encoding="utf-8"
    )
    assert cli.main(["--plan", str(setup["plan"])]) == 0
    assert f"Privacy blur: {line}" in capsys.readouterr().out
