"""python -m vienna_daily.scenes (6d): the command around the planner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_scenes_plan import CLIPS, clip, fake_measures
from test_scenes_sheet import grey

from vienna_daily.core.config import Config
from vienna_daily.core.media_tools import ToolError
from vienna_daily.ingest.index import ClipIndex
from vienna_daily.scenes import cli
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.plan import stored_plans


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
    monkeypatch.setattr(cli, "versions", lambda: {"numpy": "2.0"})
    monkeypatch.setattr(
        Tools, "find", classmethod(lambda cls: cls("ffmpeg", "ffprobe", version="9.1"))
    )
    monkeypatch.setattr(cli, "analyse", lambda record, *args: fake_measures(record))
    monkeypatch.setattr(cli, "proxy_frames", lambda proxies, tools: grey)
    return config


def index(config: Config, records: list[Any]) -> None:
    with ClipIndex(config.work_dir / "clips.db") as clips:
        for record in records:
            clips.put(record)


def test_a_dry_run_writes_no_plan(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    gone = clip("DJI_y.MP4").model_copy(update={"status": "missing"})
    index(project, [*CLIPS, clip("DJI_x.MP4").model_copy(update={"proxy_status": "failed"}), gone])
    assert cli.main(["--date", "2026-12-10", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Skipped DJI_x.MP4: no valid proxy" in out and "Skipped DJI_y.MP4: status missing" in out
    assert "Analysing DJI_20250101_0012.MP4 (1/5)" in out
    assert "Plan for 2026-12-10:" in out and "long_16x9:" in out and "vertical_9x16:" in out
    assert (
        "9:16 upscaled: " in out and " vertical shots (1.2516x)" in out and "min unused left" in out
    )
    assert "(no usable-area rule)" in out and "long_16x9 per clip: " in out
    assert "Dry run: no plan written." in out and "16:9 windows: " in out
    assert (project.output_dir / "shot_plans" / "dry-run-2026-12-10.png").is_file()
    assert stored_plans(project.store_dir / "shot_plans") == []


def test_a_plan_is_written_once(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    index(project, CLIPS)
    assert cli.main(["--date", "2026-12-10"]) == 0
    out = capsys.readouterr().out
    assert "Plan written (draft, to approve or reject):" in out
    assert (project.output_dir / "shot_plans" / "shot-plan-2026-12-10-01.png").is_file()
    (stored,) = stored_plans(project.store_dir / "shot_plans")
    assert stored.plan.versions == {"numpy": "2.0", "ffmpeg": "9.1"}
    assert stored.plan.code == "abc1234" and len(stored.plan.config_sha256) == 64
    assert cli.main(["--date", "2026-12-10"]) == 1
    assert "not decided yet" in capsys.readouterr().err
    assert cli.main(["--date", "2026-12-10", "--dry-run"]) == 0  # a dry run is never refused


def test_errors_are_reported(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--date", "2026-12-10"]) == 1
    assert "run ingest --scan --proxies first" in capsys.readouterr().err
    index(project, CLIPS[:1])
    assert cli.main(["--date", "2026-12-10"]) == 1
    assert "PlanError: long_16x9: only" in capsys.readouterr().err


def test_a_missing_tool_is_an_error_not_a_traceback(
    project: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    index(project, CLIPS)

    def missing(cls: type[Tools]) -> Tools:
        raise ToolError("ffmpeg was not found")

    monkeypatch.setattr(Tools, "find", classmethod(missing))
    assert cli.main(["--date", "2026-12-10"]) == 1
    assert "ToolError: ffmpeg was not found" in capsys.readouterr().err


def test_the_summary_without_flags() -> None:
    from test_scenes_plan import make

    plan = make([clip(f"DJI_x_{n}.MP4") for n in range(5)])
    plain = plan.model_copy(update={"shots": tuple(
        s.model_copy(update={"face_closeup": n == 0}) for n, s in enumerate(plan.shots)
    )})  # fmt: skip
    lines = cli.summary(plain)
    assert "  face close-ups (penalised): 1" in lines
    assert not any(line.startswith("  9:16 upscaled") for line in lines)  # 4K, no dashboard
    assert "  time of day: day only (clips: 5 day)" in lines
    assert "Shots (id clip in-out total):" in lines
    first = plain.shots[0]
    assert any(line.startswith(f"  {first.id} {Path(first.clip).name} ") for line in lines)
    per_clip = next(line for line in lines if line.startswith("  long_16x9 per clip: "))
    assert per_clip.count(".MP4 ") == 5  # 30 shots, at most 7 (25 %) from each clip
    old = plain.model_copy(update={"time_of_day": None})
    assert not any(line.startswith("  time of day") for line in cli.summary(old))


PLAN = "shot-plan-2026-12-10-01.json"


def test_approve_reject_sheet_and_test_crop(
    project: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    index(project, CLIPS)
    assert cli.main(["--date", "2026-12-10"]) == 0
    assert cli.main(["--date", "2026-12-11"]) == 0  # drafts never block each other
    capsys.readouterr()
    (project.output_dir / "shot_plans" / "shot-plan-2026-12-10-01.png").unlink()
    assert cli.main(["--sheet", PLAN]) == 0
    out = capsys.readouterr().out
    assert "9:16 windows:" in out and "Contact sheet:" in out
    assert (project.output_dir / "shot_plans" / "shot-plan-2026-12-10-01.png").is_file()

    calls: list[tuple[Any, ...]] = []

    def fake_crop(plan: Any, shot: str, out_dir: Path, name: str, tools: Any,
                  seconds: float) -> tuple[Path, list[str]]:  # fmt: skip
        calls.append((shot, out_dir, name, seconds))
        return out_dir / f"{name}-{shot}-9x16.mp4", ["s001: a note"]

    monkeypatch.setattr(cli, "crop_preview", fake_crop)
    assert cli.main(["--test-crop", PLAN, "--shot", "s001", "--seconds", "4"]) == 0
    assert calls == [("s001", project.output_dir / "test_crops", PLAN[:-5], 4.0)]
    assert "s001: a note" in capsys.readouterr().out

    assert cli.main(["--approve", f"D:/elsewhere/{PLAN}", "--note", "looks good"]) == 0
    assert f"{PLAN}: approved" in capsys.readouterr().out
    assert cli.main(["--approve", "shot-plan-2026-12-11-01.json"]) == 1
    err = capsys.readouterr().err
    assert "reuses shots of approved plans" in err and "(date 2026-12-10)" in err
    assert cli.main(["--reject", "shot-plan-2026-12-11-01.json"]) == 0
    assert cli.main(["--approve", "shot-plan-2026-12-12-01.json"]) == 1
    assert "no shot plan shot-plan-2026-12-12-01.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--approve", PLAN, "--dry-run"], "--dry-run is only used with --date"),
        (["--date", "2026-12-10", "--note", "x"], "--note is only used with"),
        (["--test-crop", PLAN], "--test-crop needs --shot"),
        (["--date", "2026-12-10", "--shot", "s001"], "--test-crop needs --shot"),
        (["--date", "2026-12-10", "--seconds", "5"], "--seconds is only used with --test-crop"),
        (["--test-crop", PLAN, "--shot", "s001", "--seconds", "0"], "more than 0 and at most 60"),
    ],
)
def test_option_mistakes(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert message in capsys.readouterr().err


def test_the_sheet_needs_valid_proxies(project: Config, capsys: pytest.CaptureFixture[str]) -> None:
    index(project, CLIPS)
    assert cli.main(["--date", "2026-12-10"]) == 0
    with ClipIndex(project.work_dir / "clips.db") as clips:
        clips.set_proxy_status(CLIPS[0].path, "failed", "test")
    capsys.readouterr()
    assert cli.main(["--sheet", PLAN]) == 1
    assert "no valid proxy for DJI_20261112_0010.MP4 (contact sheet)" in capsys.readouterr().err


def test_no_plan_is_written_when_its_sheet_fails(
    project: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    index(project, CLIPS)

    def broken(proxies: Any, tools: Any) -> Any:
        def frame_at(clip: str, seconds: float) -> Any:
            raise AnalysisError("no frame at 3.0 s")

        return frame_at

    monkeypatch.setattr(cli, "proxy_frames", broken)
    assert cli.main(["--date", "2026-12-10"]) == 1
    assert "no frame at 3.0 s" in capsys.readouterr().err
    assert stored_plans(project.store_dir / "shot_plans") == []  # nothing half-done


def test_supersede_writes_a_draft_and_a_record(
    project: Config, capsys: pytest.CaptureFixture[str]
) -> None:
    index(project, CLIPS)
    folder = project.store_dir / "shot_plans"
    assert cli.main(["--date", "2026-12-10"]) == 0
    assert cli.main(["--approve", PLAN]) == 0
    assert cli.main(["--date", "2026-12-10"]) == 1  # the guard, without --supersede
    assert "already approved" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--date", "2026-12-10", "--supersede", PLAN])  # no reason
    with pytest.raises(SystemExit):
        cli.main(["--approve", PLAN, "--supersede", PLAN, "--reason", "x"])
    args = ["--date", "2026-12-10", "--supersede", PLAN, "--reason", "person penalty"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert len(stored_plans(folder)) == 1
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "superseded-by-02.json (in force once shot-plan-2026-12-10-02.json is approved)" in out
    assert cli.main(["--approve", "shot-plan-2026-12-10-02.json"]) == 0
    first, second = stored_plans(folder)
    assert first.superseded_by == second.path.name and second.approved
    assert cli.main([*args, "--dry-run"]) == 1  # -01 is no longer the approved plan
    assert "is not the approved plan of 2026-12-10" in capsys.readouterr().err
