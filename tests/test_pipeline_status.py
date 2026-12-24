"""python -m vienna_daily.pipeline: where a date stands, read only."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vienna_daily.pipeline import status
from vienna_daily.pipeline.status import Step, Where, next_step, steps
from vienna_daily.render.privacy_masks import mask_key
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.scenes.plan import PlanError

DAY = "2026-12-07"
PLAN = "shot-plan-2026-12-07-03.json"
SHA = "b" * 64
VIDEO = "d" * 64


@pytest.fixture
def where(tmp_path: Path) -> Where:
    for name in ("work", "store", "output"):
        (tmp_path / name).mkdir()
    return Where(
        tmp_path / "work",
        tmp_path / "store",
        tmp_path / "output",
        ("youtube", "tiktok"),
        ("long_16x9", "vertical_9x16"),
        load_privacy_settings().model_copy(update={"enabled": True}),
    )


def make_db(path: Path, schema: str, rows: list[tuple[Any, ...]], insert: str) -> None:
    conn = sqlite3.connect(path)
    conn.execute(schema)
    conn.executemany(insert, rows)
    conn.commit()
    conn.close()


def clips(where: Where, rows: list[tuple[str, str]]) -> None:
    make_db(
        where.work_dir / "clips.db",
        "CREATE TABLE clips (status TEXT, proxy_status TEXT)",
        rows,
        "INSERT INTO clips VALUES (?, ?)",
    )


def facts(where: Where, state: str) -> None:
    make_db(
        where.store_dir / "content.db",
        "CREATE TABLE facts (date TEXT, status TEXT, topic TEXT)",
        [(DAY, state, "Tap water")],
        "INSERT INTO facts VALUES (?, ?, ?)",
    )


def plans(monkeypatch: pytest.MonkeyPatch, where: Where, decision: str | None) -> None:
    item = SimpleNamespace(
        path=where.store_dir / "shot_plans" / PLAN,
        plan=SimpleNamespace(
            date=DAY, shots=[SimpleNamespace(id="s001"), SimpleNamespace(id="s002")]
        ),
        sha256=SHA,
        decision=SimpleNamespace(decision=decision) if decision else None,
        approved=decision == "approved",
    )
    monkeypatch.setattr(status, "stored_plans", lambda folder: [item])


def proof_done(where: Where, sha: str = SHA) -> Path:
    key = mask_key(sha, where.privacy, "ffmpeg version x")
    folder = where.work_dir / "privacy_proof" / Path(PLAN).stem
    (folder / "masks").mkdir(parents=True)
    for shot in ("s001", "s002"):
        (folder / "masks" / f"{shot}.json").write_text(json.dumps({"key": key}))
    (folder / "proof-01.png").write_bytes(b"png")
    return folder


def rendered(
    where: Where, sha: str = SHA, platforms: tuple[str, ...] | None = None, blur: bool = True
) -> None:
    models = {"yunet.onnx": "e" * 64} if blur else {}
    for platform in platforms or where.platforms:
        folder = where.output_dir / platform / f"daily_fact_{DAY}"
        folder.mkdir(parents=True)
        for profile in where.profiles:
            (folder / f"{profile}.mp4").write_bytes(b"v")
            (folder / f"{profile}.json").write_text(
                json.dumps({"plan": {"sha256": sha}, "models": models})
            )


def reviewed(
    where: Where, decisions: dict[str, str], platforms: tuple[str, ...] | None = None
) -> None:
    for platform in platforms or where.platforms:
        folder = where.output_dir / platform / f"daily_fact_{DAY}"
        for profile in where.profiles:
            key = f"{VIDEO}:{platform}:{profile}"
            (folder / f"publish_plan_{profile}.json").write_text(
                json.dumps({"result": {"key": key}})
            )
            verdict = decisions.get(f"{platform}/{profile}")
            if verdict:
                (folder / f"review_decision_{profile}.json").write_text(
                    json.dumps({"decision": verdict})
                )


def published(where: Where, rows: list[tuple[str, str]]) -> None:
    make_db(
        where.store_dir / "publish.db",
        "CREATE TABLE publish_log (key TEXT, status TEXT, fact_date TEXT)",
        [(key, state, DAY) for key, state in rows],
        "INSERT INTO publish_log VALUES (?, ?, ?)",
    )


def all_decided(where: Where, verdict: str) -> dict[str, str]:
    return {f"{a}/{b}": verdict for a in where.platforms for b in where.profiles}


def ready(where: Where, monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything up to a full proof is there."""
    clips(where, [("ok", "ok")])
    facts(where, "approved")
    plans(monkeypatch, where, "approved")
    proof_done(where)


def states(found: list[Step]) -> list[str]:
    return [s.state for s in found]


def test_an_empty_machine_starts_with_ingest(where: Where) -> None:
    found = steps(where, DAY)
    assert states(found) == ["TODO", "TODO", "TODO", "WAIT", "WAIT", "WAIT", "WAIT"]
    assert "ingest --scan" in found[0].command
    assert f"daily_fact --date {DAY}" in found[1].command
    assert f"scenes --date {DAY}" in found[2].command
    first = next_step(found)
    assert first is not None and first.name == "footage"


def test_footage_without_proxies_needs_them(where: Where) -> None:
    clips(where, [("ok", "failed"), ("missing", "ok")])
    step = status.footage(where)
    assert (step.state, step.detail) == ("TODO", "1 clips, 0 proxies")
    assert step.command.endswith("--scan --proxies")


def test_a_broken_clips_db_is_reported(where: Where) -> None:
    (where.work_dir / "clips.db").write_bytes(b"not a database at all, really not")
    assert status.footage(where).state == "TODO"


def test_a_draft_fact_and_draft_plan_wait_for_the_lead(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips(where, [("ok", "ok")])
    facts(where, "draft")
    plans(monkeypatch, where, None)
    found = steps(where, DAY)
    assert states(found) == ["DONE", "LEAD", "LEAD", "WAIT", "WAIT", "WAIT", "WAIT"]
    assert found[1].command.endswith(f"--approve {DAY}")
    assert found[2].command.endswith(f"--approve {PLAN}")


def test_a_rejected_fact_needs_a_new_draft(where: Where) -> None:
    facts(where, "rejected")
    step, ok = status.fact(where, DAY)
    assert (step.state, ok) == ("TODO", False)
    assert "rejected" in step.detail


def test_a_broken_content_db_is_reported(where: Where) -> None:
    (where.store_dir / "content.db").write_bytes(b"x" * 200)
    assert status.fact(where, DAY)[0].state == "TODO"


def test_a_rejected_plan_needs_a_new_plan(where: Where, monkeypatch: pytest.MonkeyPatch) -> None:
    plans(monkeypatch, where, "rejected")
    step, item = status.plan(where, DAY)
    assert (step.state, item) == ("TODO", None)


def test_unreadable_plans_are_reported(where: Where, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(folder: Path) -> list[Any]:
        raise PlanError("bad plan")

    monkeypatch.setattr(status, "stored_plans", broken)
    assert "bad plan" in status.plan(where, DAY)[0].detail


def test_the_proof_runs_on_an_approved_plan_before_the_fact_is_approved(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts(where, "draft")
    plans(monkeypatch, where, "approved")
    found = steps(where, DAY)
    assert found[3].state == "TODO"
    assert found[3].command.endswith(f"render.proof --plan {PLAN}")
    assert "2 of 2 shots without current masks" in found[3].detail
    assert found[4].state == "WAIT"  # render needs the approved fact


def test_masks_of_another_plan_version_are_not_current(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans(monkeypatch, where, "approved")
    folder = proof_done(where, sha="c" * 64)
    (folder / "masks" / "s002.json").write_text("not json")
    assert "2 of 2" in steps(where, DAY)[3].detail


def test_a_full_proof_waits_for_the_lead_then_render(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts(where, "approved")
    plans(monkeypatch, where, "approved")
    proof_done(where)
    found = steps(where, DAY)
    assert states(found)[1:5] == ["DONE", "DONE", "LEAD", "TODO"]
    assert found[4].command.endswith("--privacy-proof-reviewed")
    assert "4 outputs missing" in found[4].detail


def test_rendered_outputs_need_review_packages_then_decisions(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts(where, "approved")
    plans(monkeypatch, where, "approved")
    proof_done(where)
    rendered(where)
    found = steps(where, DAY)
    assert (found[3].state, found[4].state, found[5].state) == ("DONE", "DONE", "TODO")
    assert found[5].command.endswith(f"review --date {DAY}")
    reviewed(where, {"youtube/long_16x9": "approved"})
    found = steps(where, DAY)
    assert found[5].state == "LEAD"
    assert "3 of 4 outputs waiting" in found[5].detail
    assert found[5].command.endswith("--confirm APPROVE")
    assert found[6].state == "LEAD"  # the approved one can already be published


def test_publish_is_done_when_every_approved_output_succeeded(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips(where, [("ok", "ok")])
    facts(where, "approved")
    plans(monkeypatch, where, "approved")
    proof_done(where)
    rendered(where)
    reviewed(
        where,
        {
            "youtube/long_16x9": "approved",
            "youtube/vertical_9x16": "approved",
            "tiktok/long_16x9": "rejected",
            "tiktok/vertical_9x16": "rejected",
        },
    )
    found = steps(where, DAY)
    assert found[5].detail == "2 approved, 2 rejected"
    assert found[6].state == "LEAD"
    published(
        where,
        [
            (f"{VIDEO}:youtube:long_16x9", "succeeded"),
            (f"{VIDEO}:youtube:vertical_9x16", "succeeded"),
        ],
    )
    found = steps(where, DAY)
    assert found[6].state == "DONE"
    assert next_step(found) is None


def test_an_upload_needing_review_is_shown(where: Where) -> None:
    folder = where.output_dir / "youtube" / f"daily_fact_{DAY}"
    folder.mkdir(parents=True)
    plan_path = folder / "publish_plan_long_16x9.json"
    published(where, [(f"{VIDEO}:youtube:long_16x9", "needs_review")])
    step = status.publish(where, DAY, [plan_path])
    assert (step.state, step.command) == ("LEAD", "")
    assert "need a person" in step.detail


def test_a_broken_publish_db_is_reported(where: Where) -> None:
    (where.store_dir / "publish.db").write_bytes(b"x" * 200)
    assert "unreadable" in status.publish(where, DAY, [where.output_dir / "p.json"]).detail


def test_main_prints_every_step(
    where: Where, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        status,
        "build_paths",
        lambda config, create: SimpleNamespace(
            work_dir=where.work_dir, store_dir=where.store_dir, output_dir=where.output_dir
        ),
    )
    monkeypatch.setattr(status, "load_config", lambda include_secrets: None)
    assert status.main(["--date", DAY]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"Pipeline for {DAY} (read only")
    assert "Next: footage (TODO)" in out
    assert "       > " in out


def test_main_refuses_a_bad_date(capsys: pytest.CaptureFixture[str]) -> None:
    assert status.main(["--date", "2026-13-01"]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_every_suggested_module_can_be_run(where: Where, monkeypatch: pytest.MonkeyPatch) -> None:
    found = steps(where, DAY)
    facts(where, "draft")
    plans(monkeypatch, where, None)
    found += steps(where, DAY)
    (where.store_dir / "content.db").unlink()
    ready(where, monkeypatch)
    found += steps(where, DAY)
    rendered(where)
    found += steps(where, DAY)
    reviewed(where, {"youtube/long_16x9": "approved"})
    found += steps(where, DAY)
    modules = {m for s in found for m in re.findall(r"-m (vienna_daily\S*)", s.detail + s.command)}
    assert {"vienna_daily.render", "vienna_daily.review", "vienna_daily.scenes"} <= modules
    for module in modules:
        spec = importlib.util.find_spec(module)
        assert spec is not None, module
        if spec.submodule_search_locations is not None:  # a package needs a __main__
            assert importlib.util.find_spec(f"{module}.__main__") is not None, module


@pytest.mark.parametrize("exists", [True, False])
def test_publish_is_suggested_only_when_it_exists(
    where: Where, monkeypatch: pytest.MonkeyPatch, exists: bool
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if exists else None)
    step = status.publish(where, DAY, [where.output_dir / "publish_plan_long_16x9.json"])
    assert step.state == "LEAD"
    assert ("publish --plan" in step.command) is exists
    assert ("no publish command yet" in step.detail) is not exists


def test_a_render_of_another_plan_is_not_this_plans_render(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready(where, monkeypatch)
    rendered(where, sha="c" * 64)
    found = steps(where, DAY)
    assert found[3].state == "LEAD"  # nobody confirmed the sheets of this plan
    assert (found[4].state, found[4].command) == ("LEAD", "")
    assert "another plan" in found[4].detail
    assert found[5].state == "WAIT"


def test_a_finished_render_does_not_need_the_masks_again(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts(where, "approved")
    plans(monkeypatch, where, "approved")
    rendered(where)  # the rebuildable proof folder is gone
    assert states(steps(where, DAY))[3:6] == ["DONE", "DONE", "TODO"]


def test_all_outputs_rejected_is_not_all_done(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready(where, monkeypatch)
    rendered(where)
    reviewed(where, all_decided(where, "rejected"))
    first = next_step(steps(where, DAY))
    assert first is not None
    assert (first.name, first.state) == ("publish", "LEAD")
    assert "rejected" in first.detail


def test_a_waiting_step_is_not_all_done() -> None:
    waiting = Step("render", "WAIT", "x")
    assert next_step([Step("footage", "DONE", "x"), waiting]) is waiting


def test_an_earlier_video_of_the_date_does_not_count_as_published(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready(where, monkeypatch)
    rendered(where)
    reviewed(where, all_decided(where, "approved"))
    old = "e" * 64
    published(
        where, [(f"{old}:{k.replace('/', ':')}", "succeeded") for k in all_decided(where, "")]
    )
    step = steps(where, DAY)[6]
    assert step.state == "LEAD"
    assert "4 approved outputs not published" in step.detail


def test_a_partly_done_date_names_the_missing_platform(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready(where, monkeypatch)
    rendered(where, platforms=("youtube",))
    step = steps(where, DAY)[4]
    assert step.state == "TODO"
    assert step.command.endswith("--platform tiktok")
    rendered(where, platforms=("tiktok",))
    reviewed(where, {}, platforms=("youtube",))
    step = steps(where, DAY)[5]
    assert step.state == "TODO"
    assert step.command.endswith("--platform tiktok")


def test_an_incomplete_review_package_is_for_the_lead(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready(where, monkeypatch)
    rendered(where)
    reviewed(where, {})
    (where.output_dir / "tiktok" / f"daily_fact_{DAY}" / "publish_plan_long_16x9.json").unlink()
    step = steps(where, DAY)[5]
    assert (step.state, step.command) == ("LEAD", "")
    assert "tiktok is incomplete" in step.detail


@pytest.mark.parametrize("part", ["models", "privacy_sha256", "grid"])
def test_masks_of_other_settings_or_models_are_not_current(
    where: Where, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    ready(where, monkeypatch)
    masks = where.work_dir / "privacy_proof" / Path(PLAN).stem / "masks"
    data = json.loads((masks / "s001.json").read_text())
    data["key"][part] = {"every_nth_frame": 99} if part == "grid" else "other"
    (masks / "s001.json").write_text(json.dumps(data))
    step = steps(where, DAY)[3]
    assert step.state == "TODO"
    assert "1 of 2 shots" in step.detail


def test_output_to_a_legacy_code_page_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    status._utf8_stdout()
    print("\u010c")
    stream.flush()
    assert raw.getvalue().decode("utf-8").strip() == "\u010c"


def test_with_the_blur_off_no_proof_is_needed(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = replace(where, privacy=where.privacy.model_copy(update={"enabled": False}))
    facts(off, "approved")
    plans(monkeypatch, off, "approved")
    found = steps(off, DAY)
    assert (found[3].state, found[4].state) == ("DONE", "TODO")
    assert "switched off" in found[3].detail
    assert found[4].command.endswith(PLAN) and "without privacy blur" in found[4].detail
    rendered(off, blur=False)
    found = steps(off, DAY)
    assert "switched off" in found[3].detail  # never "reviewed"
    assert found[4].state == "DONE" and "without privacy blur" in found[4].detail
    reviewed(off, {})
    assert "privacy blur OFF" in steps(off, DAY)[5].detail
    on = replace(off, privacy=where.privacy)  # switched on again: these videos do not count
    found = steps(on, DAY)
    assert (found[4].state, found[5].state) == ("LEAD", "WAIT")
    assert "WITHOUT privacy blur" in found[4].detail and "reviewed" not in found[3].detail


def test_a_blurred_render_stays_reviewed_when_the_blur_is_switched_off(
    where: Where, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = replace(where, privacy=where.privacy.model_copy(update={"enabled": False}))
    facts(off, "approved")
    plans(monkeypatch, off, "approved")
    rendered(off)
    assert "reviewed" in steps(off, DAY)[3].detail
