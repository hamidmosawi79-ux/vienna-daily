"""The lead's rejected clip ranges (scenes/rejects.py) and --reject-range."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_scenes_cli import index, project  # noqa: F401  (the fixture)
from test_scenes_plan import CLIPS

from vienna_daily.core.config import Config
from vienna_daily.scenes import cli
from vienna_daily.scenes.plan import PlanError, Rejected
from vienna_daily.scenes.rejects import file_name, find_clip, load_rejects, write_reject

NOW = "2026-12-07T09:00:00+01:00"


def test_a_clip_is_found_by_name_or_a_unique_part() -> None:
    assert find_clip(CLIPS, "DJI_20261112_0011.MP4") is CLIPS[1]
    assert find_clip(CLIPS, "0012") is CLIPS[2]
    with pytest.raises(PlanError, match="exactly one clip"):
        find_clip(CLIPS, "DJI_2026")
    with pytest.raises(PlanError, match=r"matches: none"):
        find_clip(CLIPS, "9999")
    twin = CLIPS[1].model_copy(update={"path": "E:/b/DJI_20261112_0011.MP4", "fingerprint": "f"})
    with pytest.raises(PlanError, match="exactly one clip"):  # the same name on two cards
        find_clip([*CLIPS, twin], "DJI_20261112_0011.MP4")
    gone = twin.model_copy(update={"status": "missing"})
    assert find_clip([*CLIPS, gone], "DJI_20261112_0011.MP4") is CLIPS[1]  # usable clips only


def test_rejections_are_create_only_and_read_back(tmp_path: Path) -> None:
    folder = tmp_path / "shot_rejects"
    assert load_rejects(folder) == {}
    path = write_reject(folder, CLIPS[0], 232, 260, " A-pillar ", NOW)
    assert path.name == file_name(CLIPS[0], 232, 260)
    assert path.name == f"reject-DJI_20261112_0010-{CLIPS[0].fingerprint[:8]}-232-260.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["reason"] == "A-pillar" and (data["start"], data["end"]) == (232, 260)
    assert data["fingerprint"] == CLIPS[0].fingerprint
    write_reject(folder, CLIPS[0], 10, 20.5, "wiper", NOW)
    with pytest.raises(PlanError, match="already exists"):
        write_reject(folder, CLIPS[0], 232, 260, "again", NOW)
    assert load_rejects(folder) == {
        CLIPS[0].fingerprint: [Rejected(10, 20.5, "wiper"), Rejected(232, 260, "A-pillar")]
    }


@pytest.mark.parametrize(
    ("start", "end", "reason", "message"),
    [
        (30, 20, "x", "must be after start"),
        (1, 2, "  ", "not a valid rejection"),
        (400, 410, "x", "is only 300.0 s long"),
        (290, 302, "x", "is only 300.0 s long"),
        (1, float("inf"), "x", "not a valid rejection"),
    ],
)
def test_bad_rejections_are_refused(tmp_path: Path, start: float, end: float, reason: str,
                                    message: str) -> None:  # fmt: skip
    with pytest.raises(PlanError, match=message):
        write_reject(tmp_path, CLIPS[0], start, end, reason, NOW)
    assert not list(tmp_path.iterdir())


def test_any_other_file_in_the_folder_stops_the_run(tmp_path: Path) -> None:
    (tmp_path / "renamed-by-hand.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PlanError, match="is not a rejection file"):
        load_rejects(tmp_path)


def test_an_unreadable_rejection_stops_the_run(tmp_path: Path) -> None:
    (tmp_path / "reject-x-1-2.json").write_text('{"clip": "x"}', encoding="utf-8")
    with pytest.raises(PlanError, match=r"cannot read the rejection reject-x-1-2\.json"):
        load_rejects(tmp_path)


def test_reject_range_then_the_next_dry_run_leaves_it_out(
    project: Config,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    index(project, CLIPS)
    argv = ["--reject-range", "0010", "0", "150", "--reason", "A-pillar"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "DJI_20261112_0010.MP4: rejected 0-150 s (A-pillar): " in out
    (stored,) = (project.store_dir / "shot_rejects").iterdir()
    assert stored.name == file_name(CLIPS[0], 0, 150)
    assert cli.main(argv) == 1 and "already exists" in capsys.readouterr().err
    assert cli.main(["--date", "2026-12-10", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "lead rejected 0-150 s (A-pillar): " in out
    for line in out.splitlines():
        if line.startswith("  s0") and "DJI_20261112_0010.MP4" in line:
            assert float(line.split()[2].split("-")[0]) >= 150


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--reject-range", "0010", "1", "2"], "--reject-range needs --reason"),
        (["--date", "2026-12-10", "--reason", "x"], "--reject-range needs --reason"),
        (["--reject-range", "0010", "a", "2", "--reason", "x"], "START and END are seconds"),
    ],
)
def test_reject_range_mistakes(argv: list[str], message: str,
                               capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert message in capsys.readouterr().err
