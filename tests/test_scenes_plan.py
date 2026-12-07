"""scenes.plan (6d): selection, the plan and its storage."""

from __future__ import annotations

import datetime as dt
import json
import random
from itertools import groupby, pairwise
from pathlib import Path
from typing import Any, Literal

import pytest
from test_scenes_analysis import clip_record, measures

from vienna_daily.contracts.base import ContractError
from vienna_daily.contracts.clip import ClipRecord, MediaInfo
from vienna_daily.contracts.scenes import ShotPlan, ShotPlanDecision
from vienna_daily.edit.profiles import load_render_profiles
from vienna_daily.scenes import plan as plan_module
from vienna_daily.scenes.analysis import ClipMeasures
from vienna_daily.scenes.plan import (
    NO_SHOTS,
    ONLY_16X9,
    Meta,
    Option,
    PlanError,
    Rejected,
    arrange,
    build_plan,
    choose,
    conflicts,
    decision_path,
    describe,
    feasible,
    file_sha256,
    next_plan_path,
    overlaps,
    plan_text,
    stored_plans,
    unused_seconds,
    used_spans,
    write_create_only,
    write_plan,
)
from vienna_daily.scenes.settings import NO_RULE, Similar, load_scenes_settings

SETTINGS = load_scenes_settings()
PROFILES = load_render_profiles()
DAY = dt.date(2026, 12, 10)
META = Meta("2026-12-06T10:00:00+01:00", "abc1234", "0" * 64, {"numpy": "2.0"})


def clip(name: str, width: int = 3840, height: int = 2160, duration: float = 300.0) -> ClipRecord:
    info = MediaInfo(duration=duration, width=width, height=height, fps=59.94, codec="hevc",
                     pix_fmt="yuv420p10le", bit_depth=10, color_transfer="bt709",
                     color_primaries="bt709", rotation=0, has_audio=False,
                     creation_time="2026-11-12T10:00:00.000000Z")  # fmt: skip
    return clip_record(Path("p.mp4"), path=f"D:/footage/{name}", name=name, info=info,
                       fingerprint=name.ljust(64, "0"))  # fmt: skip


def fake_measures(record: ClipRecord, **changes: Any) -> ClipMeasures:
    assert record.info is not None
    count = int(record.info.duration * 2)
    samples = [(i / 2, 60.0 + (i * 37 % 400), 0.45, 0.0, 0.03 if i else 0.0)
               for i in range(count)]  # fmt: skip
    return measures(samples, clip=record.path, duration=record.info.duration, **changes)


CLIPS = [
    clip("DJI_20261112_0010.MP4"),
    clip("DJI_20261112_0011.MP4"),
    clip("DJI_20250101_0012.MP4"),
    clip("DJI_20250101_0014.MP4"),
    clip("DJI_20250101_0015.MP4"),
]


def make(clips: list[ClipRecord], used: dict[str, list[tuple[float, float]]] | None = None,
         settings: Any = SETTINGS, measures_for: Any = fake_measures) -> ShotPlan:  # fmt: skip
    return build_plan(DAY, clips, measures_for, settings, PROFILES, used or {}, META)


def most_in_a_row(plan: ShotPlan, profile: str) -> int:
    by_id = {s.id: s for s in plan.shots}
    clips = [by_id[sid].clip for sid in plan.profiles[profile].shots]
    return max(len(list(run)) for _, run in groupby(clips))


# ------------------------------------------------------------------------------- helpers


def test_overlaps_and_gaps() -> None:
    assert overlaps((0, 6), (5, 11)) and not overlaps((0, 6), (6, 12))
    assert overlaps((0, 6), (20, 26), gap=20) and not overlaps((0, 6), (26, 32), gap=20)


def test_feasible() -> None:
    assert feasible({}, 2) and feasible({"a": 2}, 2) and not feasible({"a": 3}, 2)
    assert feasible({"a": 4, "b": 1}, 2) and not feasible({"a": 5, "b": 1}, 2)


def option(clip_path: str, start: float) -> Option:
    from vienna_daily.scenes.analysis import Candidate
    from vienna_daily.scenes.framing import Framing

    candidate = Candidate(clip_path, start, start + 6, 1, 1, 0, 0, 1, 1, 1, None)
    return Option(candidate, Framing(None, None, 0.0, False, ""), 1.0)


def test_arrange_keeps_the_run_limit_and_time_order() -> None:
    picked = [option("a", t) for t in (90, 0, 30, 60)] + [option("b", 0)]
    ordered = [(o.clip, o.candidate.start) for o in arrange(picked, 2)]
    assert ordered == [("a", 0), ("a", 30), ("b", 0), ("a", 60), ("a", 90)]
    with pytest.raises(PlanError, match="at most 2 in a row"):
        arrange([option("a", t) for t in (0, 30, 60)], 2)


def test_choose_never_passes_the_maximum() -> None:
    options = [option(name, 0) for name in ("a", "b", "c")]
    assert len(choose(options, 5, 8, SETTINGS, "test")) == 1  # 6 s; a second would be 12


def test_unused_seconds() -> None:
    assert unused_seconds([(0, 6), (2, 8), (20, 26)], [(4, 10)]) == 10.0
    assert unused_seconds([(0, 6)], []) == 6.0 and unused_seconds([], [(0, 6)]) == 0.0


# ---------------------------------------------------------------------------------- plans


def test_a_plan_keeps_every_rule() -> None:
    plan = make(CLIPS)
    long, short = plan.profiles["long_16x9"], plan.profiles["vertical_9x16"]
    assert 180 <= long.seconds <= 210 and 45 <= short.seconds <= 60
    assert set(short.shots) <= set(long.shots)
    assert [s.id for s in plan.shots] == list(long.shots)  # ids in the long order
    assert most_in_a_row(plan, "long_16x9") <= 2 and most_in_a_row(plan, "vertical_9x16") <= 2
    for _, shots in groupby(sorted(plan.shots, key=lambda s: (s.clip, s.start)), lambda s: s.clip):
        ordered = list(shots)
        assert all(b.start - a.end >= 20 for a, b in pairwise(ordered))
    dashboard = [s for s in plan.shots if "20261112" in s.clip]
    assert dashboard and all(s.crop_16x9.y + s.crop_16x9.height <= 1534 for s in dashboard)
    assert {s.crop_9x16.upscale for s in dashboard if s.crop_9x16} == {1.2516}
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert notes["DJI_20250101_0012.MP4"] == (NO_RULE,) and notes["DJI_20261112_0010.MP4"] == ()
    strict = make(CLIPS, settings=SETTINGS.model_copy(update={"warn_below_plans": 365}))
    assert strict.warnings and strict.warnings[0].startswith("unused footage left: ")
    assert "(below 365)" in strict.warnings[0]
    used = sum(s.seconds for s in plan.shots)
    assert sum(c.unused_seconds for c in plan.clips) == pytest.approx(300 * len(CLIPS) - used)


def test_the_same_inputs_give_the_same_plan() -> None:
    assert make(CLIPS) == make(list(reversed(CLIPS)))


def test_no_warning_when_enough_is_left() -> None:
    relaxed = SETTINGS.model_copy(update={"warn_below_plans": 0})
    assert make(CLIPS, settings=relaxed).warnings == ()


def test_1080p_clips_are_16x9_only() -> None:
    plan = make([*CLIPS, clip("DJI_20250101_0009.MP4", 1920, 1080)])
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert ONLY_16X9.format(limit=1.26) in notes["DJI_20250101_0009.MP4"]
    by_id = {s.id: s for s in plan.shots}
    assert all(by_id[sid].crop_9x16 is not None for sid in plan.profiles["vertical_9x16"].shots)


def test_approved_shots_are_not_used_again() -> None:
    long_clips = [clip(c.name, duration=600.0) for c in CLIPS]
    first = make(long_clips)
    used: dict[str, list[tuple[float, float]]] = {}
    prints = {c.path: c.fingerprint for c in first.clips}
    for shot in first.shots:
        used.setdefault(prints[shot.clip], []).append((shot.start, shot.end))
    second = make(long_clips, used)
    assert not any(
        overlaps((s.start, s.end), span) for s in second.shots for span in used[prints[s.clip]]
    )


def test_clips_with_only_faces_have_no_shots() -> None:
    def faces_in_0012(record: ClipRecord) -> ClipMeasures:
        if "0012" not in record.name:
            return fake_measures(record)
        count = 300 * 2
        return fake_measures(record, faces=[[(0.0, 0.0, 0.5, 0.5)]] * count)

    plan = make([*CLIPS, clip("DJI_20250101_0013.MP4")], measures_for=faces_in_0012)
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert NO_SHOTS in notes["DJI_20250101_0012.MP4"]
    assert not any("0012" in s.clip for s in plan.shots)


def test_too_little_footage_gives_no_plan() -> None:
    with pytest.raises(PlanError, match=r"long_16x9: only 12 s .*\(needs 150 s"):
        make([clip("DJI_20250101_0012.MP4")])  # one clip: 2 shots at most (variety)
    wide_only = [clip(f"DJI_x_{n}.MP4", 1920, 1080) for n in range(4)]
    with pytest.raises(PlanError, match="vertical_9x16: only 0 s"):
        make(wide_only)


def test_a_plan_needs_one_profile_per_orientation() -> None:
    with pytest.raises(PlanError, match="one horizontal and one vertical"):
        build_plan(DAY, CLIPS, fake_measures, SETTINGS,
                   {"long_16x9": PROFILES["long_16x9"]}, {}, META)  # fmt: skip


def test_a_clip_without_media_info_is_refused() -> None:
    broken = CLIPS[0].model_copy(update={"info": None})
    with pytest.raises(PlanError, match="no media info"):
        make([broken])


# -------------------------------------------------------------------------------- storage


@pytest.fixture(scope="module")
def plan() -> ShotPlan:
    return make(CLIPS)


def decide(
    path: Path,
    decision: Literal["approved", "rejected"],
    sha: str | None = None,
    date: str = "2026-12-10",
) -> None:
    data = ShotPlanDecision(
        date=date,
        plan_sha256=sha or file_sha256(path),
        decision=decision,
        decided_at="2026-12-07T09:00:00+01:00",
    )
    decision_path(path).write_text(json.dumps(data.model_dump(mode="json")), encoding="utf-8")


def test_plans_are_numbered_and_create_only(tmp_path: Path, plan: ShotPlan) -> None:
    assert stored_plans(tmp_path / "missing") == []
    first = next_plan_path(tmp_path, [], DAY)
    assert first.name == "shot-plan-2026-12-10-01.json"
    write_create_only(first, plan_text(plan))
    with pytest.raises(PlanError, match="never replaced"):
        write_create_only(first, "other")
    assert [p.name for p in tmp_path.iterdir()] == [first.name]  # no temp file left
    with pytest.raises(PlanError, match="not decided yet"):
        next_plan_path(tmp_path, stored_plans(tmp_path), DAY)
    decide(first, "rejected")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (stored,) = stored_plans(tmp_path)
    assert stored.plan == plan and not stored.approved
    second = next_plan_path(tmp_path, [stored], DAY)
    assert second.name == "shot-plan-2026-12-10-02.json"
    write_create_only(second, plan_text(plan))
    decide(second, "approved")
    with pytest.raises(PlanError, match="already approved"):
        next_plan_path(tmp_path, stored_plans(tmp_path), DAY)


def test_only_approved_plans_in_the_look_back_count(tmp_path: Path, plan: ShotPlan) -> None:
    path = tmp_path / "shot-plan-2026-12-10-01.json"
    write_create_only(path, plan_text(plan))
    assert used_spans(stored_plans(tmp_path), DAY, 30) == {}  # undecided
    decide(path, "approved")
    stored = stored_plans(tmp_path)
    used = used_spans(stored, dt.date(2026, 11, 20), 30)  # 20 days before: counts
    assert sum(len(spans) for spans in used.values()) == len(plan.shots)
    assert used_spans(stored, dt.date(2027, 1, 10), 30) == {}  # 31 days later: free again


def test_bad_files_are_reported(tmp_path: Path, plan: ShotPlan) -> None:
    path = tmp_path / "shot-plan-2026-12-10-01.json"
    write_create_only(path, plan_text(plan))
    decide(path, "approved", sha="0" * 64)
    with pytest.raises(PlanError, match="does not belong to"):
        stored_plans(tmp_path)
    decision_path(path).write_text("{}", encoding="utf-8")
    with pytest.raises(PlanError, match="not a valid decision"):
        stored_plans(tmp_path)
    decision_path(path).unlink()
    (tmp_path / "shot-plan-2026-12-11-01.json").write_text(plan_text(plan), encoding="utf-8")
    with pytest.raises(PlanError, match="holds the plan of 2026-12-10"):
        stored_plans(tmp_path)
    (tmp_path / "shot-plan-2026-12-11-01.json").write_text("{", encoding="utf-8")
    with pytest.raises(PlanError, match="not a valid shot plan"):
        stored_plans(tmp_path)


# ------------------------------------------------------------------- approving (no reuse)

AT = "2026-12-07T09:00:00+01:00"


def test_drafts_never_block_each_other_approving_does(tmp_path: Path, plan: ShotPlan) -> None:
    first = next_plan_path(tmp_path, [], DAY)
    write_plan(first, plan)
    later = plan.model_copy(update={"date": "2026-12-11"})  # the same shots, the next day
    second = next_plan_path(tmp_path, stored_plans(tmp_path), dt.date(2026, 12, 11))
    write_plan(second, later)  # a draft for another date is never refused
    assert plan_module.decide(first, "approved", 30, AT).name.endswith("-01.decision.json")
    with pytest.raises(PlanError, match="reuses shots of approved plans") as refused:
        plan_module.decide(second, "approved", 30, AT)
    assert "s001 (" in str(refused.value) and "(date 2026-12-10)" in str(refused.value)
    assert not decision_path(second).exists()  # nothing written: the draft is made again
    plan_module.decide(second, "rejected", 30, AT, note="reuses 12-10")
    (rejected,) = [s for s in stored_plans(tmp_path) if s.plan.date == "2026-12-11"]
    assert rejected.decision is not None and rejected.decision.note == "reuses 12-10"


def test_the_check_looks_both_ways_in_time_and_only_at_approved(
    tmp_path: Path, plan: ShotPlan
) -> None:
    later = tmp_path / "shot-plan-2026-12-30-01.json"
    write_plan(later, plan.model_copy(update={"date": "2026-12-30"}))
    earlier = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(earlier, plan)
    assert conflicts(plan, stored_plans(tmp_path), 30) == []  # drafts do not count
    plan_module.decide(later, "approved", 30, AT)  # 20 days AFTER the earlier plan
    assert len(conflicts(plan, stored_plans(tmp_path), 30)) == len(plan.shots)
    assert conflicts(plan, stored_plans(tmp_path), 10) == []  # outside a 10-day window


def test_decisions_are_refused_when_they_make_no_sense(tmp_path: Path, plan: ShotPlan) -> None:
    with pytest.raises(PlanError, match="is not a shot plan"):
        plan_module.decide(tmp_path / "shot-plan-2026-12-10-01.json", "approved", 30, AT)
    first = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(first, plan)
    plan_module.decide(first, "rejected", 30, AT)
    with pytest.raises(PlanError, match="already rejected"):
        plan_module.decide(first, "approved", 30, AT)
    other = tmp_path / "shot-plan-2026-12-10-02.json"
    write_plan(other, plan.model_copy(update={"shots": plan.shots}))
    third = tmp_path / "shot-plan-2026-12-10-03.json"
    write_plan(third, plan)
    plan_module.decide(other, "approved", 0, AT)
    with pytest.raises(PlanError, match="already approved for 2026-12-10"):
        plan_module.decide(third, "approved", 0, AT)


def test_a_plan_that_breaks_its_contract_is_a_plan_error(
    tmp_path: Path, plan: ShotPlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(PlanError, match="breaks its contract"):
        plan_module._plan(date="not a date")

    def unreadable(*args: Any) -> Any:
        raise ContractError("too new")

    monkeypatch.setattr(plan_module, "validate", unreadable)
    with pytest.raises(PlanError, match="would not read back: too new"):
        write_plan(tmp_path / "shot-plan-2026-12-10-01.json", plan)
    assert list(tmp_path.iterdir()) == []


def test_overexposed_candidates_are_never_used_and_noted() -> None:
    def glaring(record: ClipRecord) -> ClipMeasures:
        assert record.info is not None
        count = int(record.info.duration * 2)
        blown = 0.5 if record.name.endswith("0010.MP4") else 0.0  # 0010: all blown
        return fake_measures(record, exposure=[(0.0, blown)] * count)

    plan = make([*CLIPS, clip("DJI_20250101_0013.MP4")], measures_for=glaring)
    assert all(not shot.clip.endswith("0010.MP4") for shot in plan.shots)
    notes = {c.path: c.notes for c in plan.clips}
    glare = next(n for p, n in notes.items() if p.endswith("0010.MP4"))
    assert any(n.startswith("exposure: ") and n.endswith(" excluded") for n in glare)
    assert plan_module.NO_SHOTS in glare


def test_a_plan_uses_only_clips_of_its_time_of_day() -> None:
    night = clip("DJI_20261104184633_0005_D.MP4")  # 18:46 in November: night
    assert CLIPS[0].info is not None
    unknown = clip_record(Path("p.mp4"), path="D:/footage/x.MP4", name="x.MP4",
                          info=CLIPS[0].info.model_copy(update={"creation_time": ""}),
                          fingerprint="u" * 64)  # fmt: skip
    seen: list[str] = []

    def counting(record: ClipRecord) -> ClipMeasures:
        seen.append(record.name)
        return fake_measures(record)

    plan = make([*CLIPS, night, unknown], measures_for=counting)
    assert plan.time_of_day == "day"
    tags = {Path(c.path).name: c.time_of_day for c in plan.clips}
    assert tags["DJI_20261104184633_0005_D.MP4"] == "night" and tags["x.MP4"] == "unknown"
    assert {"DJI_20261104184633_0005_D.MP4", "x.MP4"}.isdisjoint(seen)  # not even analysed
    assert all(not s.clip.endswith(("0005_D.MP4", "x.MP4")) for s in plan.shots)
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert "night clip: not used in a day plan" in notes["DJI_20261104184633_0005_D.MP4"]
    assert all(s.scores.exposure == 1 for s in plan.shots)


def test_no_clip_of_the_plans_time_of_day_is_refused_plainly() -> None:
    night = clip("DJI_20261104184633_0005_D.MP4")
    with pytest.raises(PlanError, match=r"no day clips to plan from \(night: 1;"):
        make([night])


def test_one_clip_gives_at_most_its_share_of_the_shots() -> None:
    from collections import Counter

    from vienna_daily.scenes.plan import clip_cap

    plan = make(CLIPS)
    long = plan.profiles["long_16x9"]
    by_id = {s.id: s for s in plan.shots}
    counts = Counter(by_id[sid].clip for sid in long.shots)
    assert max(counts.values()) <= 7 == clip_cap(150, 210, SETTINGS)  # 25 % of 30 windows
    assert clip_cap(1, 2, SETTINGS) == 1  # never 0
    with pytest.raises(PlanError, match=r"only .* s of usable footage"):
        make(CLIPS[:3])  # 3 clips x 7 shots x 6 s = 126 s < 150 s


def test_shots_with_the_sun_in_frame_are_not_used_and_noted() -> None:
    def sunny(record: ClipRecord) -> ClipMeasures:
        assert record.info is not None
        count = int(record.info.duration * 2)
        flag = 1 if record.name.endswith("0010.MP4") else 0  # 0010: the sun all the time
        return fake_measures(record, sun=[flag] * count)

    plan = make(CLIPS, measures_for=sunny)
    assert all(not shot.clip.endswith("0010.MP4") for shot in plan.shots)
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert any(
        n.startswith("sun: ") and n.endswith(" excluded") for n in notes["DJI_20261112_0010.MP4"]
    )


def test_rejected_ranges_are_never_used_and_noted() -> None:
    target = CLIPS[0]
    rejected = {target.fingerprint: [Rejected(0.0, 150.0, "A-pillar")]}
    plan = build_plan(DAY, CLIPS, fake_measures, SETTINGS, PROFILES, {}, META, rejected)
    mine = [s for s in plan.shots if s.clip == target.path]
    assert mine and all(s.start >= 150.0 for s in mine)
    (notes,) = [c.notes for c in plan.clips if c.path == target.path]
    assert any(n.startswith("lead rejected 0-150 s (A-pillar): ") for n in notes)
    assert describe([Rejected(232, 260.5, "wiper")]) == ["232-260.5 s (wiper)"]


def test_near_duplicates_are_skipped_and_counted() -> None:
    def same_look(record: ClipRecord) -> ClipMeasures:
        assert record.info is not None
        count = int(record.info.duration * 2)
        if record.name.endswith("0010.MP4"):  # 0010: one still view all the time
            return fake_measures(record, looks=["0" * 64] * count)
        rng = random.Random(record.name)  # the others: a new view every sample
        return fake_measures(record, looks=[f"{rng.getrandbits(256):064x}" for _ in range(count)])

    plan = make(CLIPS, measures_for=same_look)
    # 0010 looks the same all the time (a car at a light): one shot of it at most
    assert sum(s.clip.endswith("0010.MP4") for s in plan.shots) == 1
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    assert any(n.startswith("near-duplicate: ") for n in notes["DJI_20261112_0010.MP4"])
    off = SETTINGS.model_copy(update={"similar": Similar(min_look_distance=0)})
    assert sum(s.clip.endswith("0010.MP4") for s in make(CLIPS, settings=off,
               measures_for=same_look).shots) > 1  # fmt: skip


def test_a_draft_with_a_shot_in_a_range_rejected_later_is_not_approved(
    tmp_path: Path, plan: ShotPlan
) -> None:
    draft = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(draft, plan)
    shot = plan.shots[0]
    (clip_of_shot,) = [c for c in plan.clips if c.path == shot.clip]
    rejected = {clip_of_shot.fingerprint: [Rejected(shot.start + 1, shot.start + 2, "wiper")]}
    with pytest.raises(PlanError, match=r"rejected ranges") as refused:
        plan_module.decide(draft, "approved", 30, AT, rejected=rejected)
    assert f"{shot.id} " in str(refused.value) and "lead rejected" in str(refused.value)
    assert not decision_path(draft).exists()
    elsewhere = {"0" * 64: [Rejected(0, 9999, "a clip this plan does not use")]}
    plan_module.decide(draft, "approved", 30, AT, rejected=elsewhere)
    assert decision_path(draft).exists()


def test_rejected_footage_is_not_counted_as_footage_left() -> None:
    target = CLIPS[0]
    plain = make(CLIPS)
    rejected = {target.fingerprint: [Rejected(0.0, 300.0, "all of it")]}
    plan = build_plan(DAY, CLIPS, fake_measures, SETTINGS, PROFILES, {}, META, rejected)
    left = {c.path: c.unused_seconds for c in plan.clips}
    assert left[target.path] == 0.0
    assert {c.path: c.unused_seconds for c in plain.clips}[target.path] > 0


def test_people_close_to_the_camera_are_noted_and_excluded() -> None:
    def people_in_0012(record: ClipRecord) -> ClipMeasures:
        if "0012" not in record.name:
            return fake_measures(record)
        count = 300 * 2
        tall = [[(0.4, 0.1, 0.2, 0.6)]] * (count // 2)  # 1152 px in 9:16: excluded
        near = [[(0.4, 0.1, 0.1, 0.25)]] * (count - count // 2)  # 480 px: penalised
        return fake_measures(record, people=tall + near)

    plan = make([*CLIPS, clip("DJI_20250101_0013.MP4")], measures_for=people_in_0012)
    notes = {Path(c.path).name: c.notes for c in plan.clips}
    note = [n for n in notes["DJI_20250101_0012.MP4"] if n.startswith("people close")]
    assert (
        len(note) == 1
        and " excluded, " in note[0]
        and not note[0].startswith("people close to the camera: 0 of")
    )
    assert not any(
        "0012" in s.clip and s.start < 150 for s in plan.shots
    )  # no shot from the half with the tall person


# ---------------------------------------------------------------------------- superseding


def test_a_superseded_plan_counts_until_its_replacement_is_approved(
    tmp_path: Path, plan: ShotPlan
) -> None:
    old = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(old, plan)
    plan_module.decide(old, "approved", 30, AT)
    # the guard: a second plan for the date is refused without an explicit supersede
    with pytest.raises(PlanError, match="already approved"):
        next_plan_path(tmp_path, stored_plans(tmp_path), DAY)
    (approved,) = stored_plans(tmp_path)
    new = next_plan_path(tmp_path, [approved], DAY, supersede=approved)
    assert new.name == "shot-plan-2026-12-10-02.json"
    write_plan(new, plan)  # the same shots: free for the replacement
    record = plan_module.write_supersede(approved, new, AT, " person penalty, PR #49 ")
    assert record.name == "shot-plan-2026-12-10-01.superseded-by-02.json"
    first, second = stored_plans(tmp_path)
    assert first.approved and first.replaced_by == {new.name} and not second.approved
    assert used_spans([first, second], DAY, 30) != {}  # pending: the old plan still counts
    # the normal approval: the replaced plan's shots do not block it
    plan_module.decide(new, "approved", 30, AT)
    first, second = stored_plans(tmp_path)
    assert not first.approved and first.was_approved and first.superseded_by == new.name
    assert second.approved and first.supersedes[0].reason == "person penalty, PR #49"
    assert old.read_text(encoding="utf-8") == plan_text(plan)  # never changed
    with pytest.raises(PlanError, match="already approved"):  # still one approved plan
        next_plan_path(tmp_path, [first, second], DAY)


def test_a_rejected_replacement_leaves_the_old_plan_approved(
    tmp_path: Path, plan: ShotPlan
) -> None:
    old = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(old, plan)
    plan_module.decide(old, "approved", 30, AT)
    (approved,) = stored_plans(tmp_path)
    new = next_plan_path(tmp_path, [approved], DAY, supersede=approved)
    write_plan(new, plan)
    plan_module.write_supersede(approved, new, AT, "test")
    with pytest.raises(PlanError, match="not decided yet"):  # one draft at a time
        next_plan_path(tmp_path, stored_plans(tmp_path), DAY, supersede=approved)
    plan_module.decide(new, "rejected", 30, AT)
    first, second = stored_plans(tmp_path)
    assert first.approved and first.superseded_by is None and not second.approved


def test_only_an_approved_plan_of_the_date_is_superseded(tmp_path: Path, plan: ShotPlan) -> None:
    draft = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(draft, plan)
    (stored,) = stored_plans(tmp_path)
    with pytest.raises(PlanError, match="only an approved plan of the same date"):
        next_plan_path(tmp_path, [stored], DAY, supersede=stored)
    plan_module.decide(draft, "approved", 30, AT)
    (approved,) = stored_plans(tmp_path)
    with pytest.raises(PlanError, match="only an approved plan of the same date"):
        next_plan_path(tmp_path, [approved], dt.date(2026, 12, 11), supersede=approved)
    new = next_plan_path(tmp_path, [approved], DAY, supersede=approved)
    write_plan(new, plan)
    with pytest.raises(PlanError, match="needs a reason"):
        plan_module.write_supersede(approved, new, AT, "  ")


def test_a_supersede_record_must_match_both_plans(tmp_path: Path, plan: ShotPlan) -> None:
    old = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(old, plan)
    plan_module.decide(old, "approved", 30, AT)
    (approved,) = stored_plans(tmp_path)
    new = next_plan_path(tmp_path, [approved], DAY, supersede=approved)
    write_plan(new, plan)
    record = plan_module.write_supersede(approved, new, AT, "test")
    data = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**data, "by_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(PlanError, match="does not belong to the plans"):
        stored_plans(tmp_path)
    record.write_text("{", encoding="utf-8")
    with pytest.raises(PlanError, match="not a valid supersede record"):
        stored_plans(tmp_path)
    record.unlink()
    (tmp_path / "shot-plan-x.superseded-by-02.json").write_text("{", encoding="utf-8")
    assert len(stored_plans(tmp_path)) == 2  # not a record name: ignored


def _supersede(tmp_path: Path, plan: ShotPlan, reason: str = "test") -> Path:
    stored = stored_plans(tmp_path)
    (current,) = [s for s in stored if s.approved]
    new = next_plan_path(tmp_path, stored, DAY, supersede=current)
    write_plan(new, plan)
    plan_module.write_supersede(current, new, AT, reason)
    return new


def test_chains_and_retries_leave_exactly_one_counting_plan(tmp_path: Path, plan: ShotPlan) -> None:
    first = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(first, plan)
    plan_module.decide(first, "approved", 30, AT)
    second = _supersede(tmp_path, plan)
    plan_module.decide(second, "rejected", 30, AT)  # a rejected replacement ...
    third = _supersede(tmp_path, plan)  # ... then another one, approved
    plan_module.decide(third, "approved", 30, AT)
    fourth = _supersede(tmp_path, plan)  # a replacement of the replacement
    plan_module.decide(fourth, "approved", 30, AT)
    stored = stored_plans(tmp_path)
    assert [s.path.name[-7:-5] for s in stored if s.approved] == ["04"]
    assert {s.path.name[-7:-5]: s.superseded_by for s in stored} == {
        "01": third.name, "02": None, "03": fourth.name, "04": None,
    }  # fmt: skip


def test_a_replacement_without_its_record_says_how_to_recover(
    tmp_path: Path, plan: ShotPlan
) -> None:
    first = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(first, plan)
    plan_module.decide(first, "approved", 30, AT)
    (approved,) = stored_plans(tmp_path)
    orphan = next_plan_path(tmp_path, [approved], DAY, supersede=approved)
    write_plan(orphan, plan)  # a crash before the record was written
    with pytest.raises(PlanError, match="already approved"):
        plan_module.decide(orphan, "approved", 30, AT)
    with pytest.raises(PlanError, match="reject it, then run --supersede again"):
        next_plan_path(tmp_path, stored_plans(tmp_path), DAY, supersede=approved)
    plan_module.decide(orphan, "rejected", 30, AT)
    assert _supersede(tmp_path, plan).name.endswith("-03.json")


def test_a_reversed_or_self_record_is_refused(tmp_path: Path, plan: ShotPlan) -> None:
    first = tmp_path / "shot-plan-2026-12-10-01.json"
    write_plan(first, plan)
    plan_module.decide(first, "approved", 30, AT)
    second = _supersede(tmp_path, plan)
    record = tmp_path / "shot-plan-2026-12-10-01.superseded-by-02.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    record.unlink()
    sha = {p.name: file_sha256(p) for p in (first, second)}
    backwards = tmp_path / "shot-plan-2026-12-10-02.superseded-by-01.json"
    swapped = {"plan": second.name, "by": first.name, "plan_sha256": sha[second.name],
               "by_sha256": sha[first.name]}  # fmt: skip
    backwards.write_text(json.dumps({**data, **swapped}), encoding="utf-8")
    with pytest.raises(PlanError, match="does not belong to the plans"):
        stored_plans(tmp_path)
