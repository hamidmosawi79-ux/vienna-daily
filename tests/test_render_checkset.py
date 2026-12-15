"""Stage 7b: the labelled check set and the recall gate (no real footage: fakes)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from test_render_inputs import AT, a_plan

from vienna_daily.ingest.index import fingerprint
from vienna_daily.render import checkset
from vienna_daily.render.checkset import (
    CheckFrame,
    CheckSetError,
    Frames,
    Label,
    Labels,
    Outcome,
    areas_at,
    check_clip,
    judge,
    load,
    pages,
    pick_times,
    recall,
    tile,
)
from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.windows import Window
from vienna_daily.scenes import plan as plan_module
from vienna_daily.scenes.analysis import Tools
from vienna_daily.scenes.plan import write_plan

S = load_privacy_settings()
FACE = Box("face", 100, 100, 90, 90, 0.9)
CAR = Box("vehicle", 1900, 1300, 400, 300, 0.9)


class FakeDetectors:
    def __init__(self, boxes: list[Box] | None = None) -> None:
        self.boxes = boxes if boxes is not None else [FACE]
        self.seen = 0

    def detect(self, frame: Any) -> list[Box]:
        """The boxes in full-frame pixels, moved into `frame` when it is a crop of a frame."""
        self.seen += 1
        dx = dy = 0
        if frame.base is not None and frame.base.ndim == 3:  # a view: find where it starts
            offset = (
                frame.__array_interface__["data"][0] - frame.base.__array_interface__["data"][0]
            )
            dy, rest = divmod(offset, frame.base.strides[0])
            dx = rest // frame.base.strides[1]
        return [Box(b.kind, b.x - dx, b.y - dy, b.w, b.h, b.score) for b in self.boxes]

    def objects(self, frame: Any) -> list[Box]:
        return [Box("vehicle", 0, 0, 10, 10, 0.9)] * int(frame[0, 0, 0])


def image(value: int = 0) -> np.ndarray[Any, Any]:
    return np.full((540, 960, 3), value, np.uint8)


def a_clip(tmp_path: Path, name: str = "a.MP4") -> tuple[Path, CheckFrame]:
    path = tmp_path / name
    path.write_bytes(b"x" * 1000)
    size = path.stat().st_size
    frame = CheckFrame(id="f001", clip=str(path), size=size, fingerprint=fingerprint(path, size),
                       time=1.0)  # fmt: skip
    return path, frame


def test_labels_count_by_their_size_in_the_output_where_they_appear() -> None:
    wide = Window("16:9", 0, 0, 3840, 2160, 0.5)  # 4K into 1920x1080
    tall = Window("9:16", 1000, 0, 1216, 2160, 0.9)  # 1080x1920 from 1216 x 2160 (rounded)
    face = Label(kind="face", box=(1100, 100, 30, 50))  # 25 px tall in 16:9, 45 px in 9:16
    assert judge(face, [wide], [], S) == (False, 0.0)  # 25 px < 40 px: not identifiable
    assert judge(face, [wide, tall], [], S) == (True, 0.0)  # the larger output counts
    assert judge(face, [wide, tall], [(1090, 90, 1140, 160)], S) == (True, 1.0)
    plate = Label(kind="plate", box=(3000, 100, 80, 16))  # 40 px wide in 16:9, outside 9:16
    assert judge(plate, [wide, tall], [], S) == (True, 0.0)
    assert judge(Label(kind="plate", box=(3000, 100, 78, 30)), [wide], [], S)[0] is False
    outside = Label(kind="face", box=(5000, 100, 90, 90))  # in no window: never in a video
    assert judge(outside, [wide, tall], [], S) == (False, 0.0)
    half = Label(kind="face", box=(990, 100, 40, 50))  # the part inside 9:16
    assert judge(half, [tall], [(1000, 90, 1040, 160)], S) == (True, 1.0)


def test_false_areas_hold_no_label() -> None:
    face = Label(kind="face", box=(100, 100, 20, 20))
    on, off = (90, 90, 130, 130), (500, 500, 600, 600)
    assert checkset.false_areas([on, off], [face]) == [off]
    assert checkset.false_areas([on, off], []) == [on, off]


def test_recall_counts_hidden_counted_labels_of_a_kind() -> None:
    face = Label(kind="face", box=(0, 0, 20, 20))
    plate = Label(kind="plate", box=(0, 0, 60, 14))
    outcomes = [Outcome("f001", face, True, 1.0), Outcome("f001", face, True, 0.5),
                Outcome("f001", face, False, 0.0), Outcome("f001", plate, True, 0.95)]  # fmt: skip
    assert recall(outcomes, "face", 0.9) == (1, 2)
    assert recall(outcomes, "plate", 0.9) == (1, 1)


def test_labels_are_stored_create_only_and_the_newest_is_used(tmp_path: Path) -> None:
    store, work = tmp_path / "store", tmp_path / "work"
    with pytest.raises(CheckSetError, match=r"check frames .* is missing"):
        load(work, store)
    _, frame = a_clip(tmp_path)
    frames = Frames(frames=(frame,))
    work.mkdir()
    (work / "frames.json").write_text(frames.model_dump_json(), "utf-8")
    with pytest.raises(CheckSetError, match="store them with 'labels' first"):
        load(work, store)
    draft = tmp_path / "draft.json"
    draft.write_text("{", encoding="utf-8")
    with pytest.raises(CheckSetError, match="cannot be read"):
        checkset.store_labels(store, frames, draft)
    draft.write_text('{"labels": {"f001": []}}', "utf-8")  # blind must be stated
    with pytest.raises(CheckSetError, match="cannot be read"):
        checkset.store_labels(store, frames, draft)
    draft.write_text(Labels(blind=True, labels={"f009": ()}).model_dump_json(), "utf-8")
    with pytest.raises(CheckSetError, match="frames that do not exist: f009"):
        checkset.store_labels(store, frames, draft)
    draft.write_text(Labels(blind=True, labels={}).model_dump_json(), "utf-8")
    first = checkset.store_labels(store, frames, draft)
    assert first.name == "labels-01.json"
    with pytest.raises(CheckSetError, match="frames without labels: f001"):
        load(work, store)
    draft.write_text(Labels(blind=True, labels={"f001": ()}).model_dump_json(), "utf-8")
    second = checkset.store_labels(store, frames, draft)
    assert second.name == "labels-02.json" and first.read_text("utf-8") != second.read_text("utf-8")
    loaded, labels = load(work, store)
    assert loaded.frames[0].id == "f001" and labels.labels["f001"] == () and labels.blind


def test_a_check_clip_must_be_there_and_unchanged(tmp_path: Path) -> None:
    path, frame = a_clip(tmp_path)
    assert check_clip(frame) == path
    path.write_bytes(b"y" * 1000)
    with pytest.raises(CheckSetError, match="changed since"):
        check_clip(frame)
    path.unlink()
    with pytest.raises(CheckSetError, match="connect the drive"):
        check_clip(frame)


def test_every_second_frame_takes_the_neighbours_areas() -> None:
    times: list[float] = []

    def frame_at(t: float) -> Any:
        times.append(t)
        return image()

    fake = FakeDetectors()
    one = areas_at(fake, frame_at, 1.0, 1, S)  # type: ignore[arg-type]  # a fake
    assert times == [1.0] and len(one) == 1
    times.clear()
    two = areas_at(fake, frame_at, 1.0, 2, S)  # type: ignore[arg-type]  # a fake
    assert times == pytest.approx([1.0, 1 - 1001 / 30000, 1 + 1001 / 30000])
    assert len(two) == 2  # the face from both neighbours


def test_tiles_and_pages_have_fixed_sizes(tmp_path: Path) -> None:
    _, frame = a_clip(tmp_path)
    big = np.full((2160, 3840, 3), 90, np.uint8)
    hit = Outcome("f001", Label(kind="face", box=(100, 100, 40, 40)), True, 1.0)
    miss = Outcome("f001", Label(kind="plate", box=(2000, 1500, 80, 20)), True, 0.0)
    small = Outcome("f001", Label(kind="plate", box=(3000, 1500, 30, 6)), False, 0.0)
    many = [hit, miss, small] + [hit] * 30  # more zooms than fit: the strip stops
    t = tile(frame, big, many, [(90, 90, 150, 150)], S, [Window("16:9", 0, 0, 3840, 2160, 0.5)])
    assert t.shape == (540 + checkset.ZOOM_HEIGHT + 8, 960, 3)
    edge = Outcome("f001", Label(kind="face", box=(5000, 5000, 10, 10)), True, 0.0)
    assert tile(frame, big, [edge], [], S).shape == t.shape  # a label outside is skipped
    (page,) = pages([t, t, t])
    assert page.shape == (2 * t.shape[0], 2 * 960, 3)


def test_two_frames_per_shot(tmp_path: Path) -> None:
    plan = a_plan(tmp_path / "used")
    times = pick_times(plan)
    assert len(times) == 2 * len(plan.shots)
    shot = plan.shots[0]
    assert times[0] == (shot.id, shot.clip, round(shot.start + (shot.end - shot.start) / 4, 3))


def test_busiest_frames_are_chosen() -> None:
    fake = FakeDetectors()
    pool = [("a", 1.0), ("b", 2.0), ("c", 3.0)]
    busy = {"a": 1, "b": 3, "c": 2}
    best = checkset.busiest(pool, 2, fake, lambda c, t: image(busy[c]))  # type: ignore[arg-type]
    assert best == [("b", 2.0), ("c", 3.0)]


# ------------------------------------------------------------------------------- the CLI


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    store, work, source = tmp_path / "store", tmp_path / "work", tmp_path / "used"
    plan = a_plan(source)
    for name in ("other1.MP4", "other2.MP4"):
        (source / name).write_bytes(name.encode() * 50)
    folder = store / "shot_plans"
    path = folder / f"shot-plan-{plan.date}-01.json"
    write_plan(path, plan)
    fake = FakeDetectors()
    monkeypatch.setattr(checkset, "load_config", lambda: None)
    monkeypatch.setattr(checkset, "build_paths", lambda config, create: SimpleNamespace(
        store_dir=store, work_dir=work))  # fmt: skip
    monkeypatch.setattr(Tools, "find", classmethod(lambda cls: None))
    monkeypatch.setattr(checkset, "Detectors", lambda settings: fake)
    frame4k = np.ones((2160, 3840, 3), np.uint8)
    monkeypatch.setattr(checkset, "grab_frame", lambda clip, t, tools: frame4k)
    return SimpleNamespace(plan=plan, path=path, folder=work / checkset.FOLDER, fake=fake)


def test_pick_needs_an_approved_plan_then_picks_once(cli: SimpleNamespace, capsys: Any) -> None:
    date = cli.plan.date
    assert checkset.main(["pick", "--date", date, "--extra", "1"]) == 1
    assert "no APPROVED shot plan" in capsys.readouterr().err
    plan_module.decide(cli.path, "approved", 30, AT)
    assert checkset.main(["pick", "--date", date, "--extra", "1"]) == 0
    frames = Frames.model_validate_json((cli.folder / "frames.json").read_text("utf-8"))
    assert len(frames.frames) == 2 * len(cli.plan.shots) + 1
    last = frames.frames[-1]
    assert last.shot == "" and not checkset.in_shot(cli.plan, last.clip, last.time)
    assert len(list((cli.folder / "frames").glob("*.jpg"))) == len(frames.frames)
    assert checkset.main(["pick", "--date", date]) == 1
    assert "is picked once" in capsys.readouterr().err


def test_pick_fails_if_a_check_frame_cannot_be_written(
    cli: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    plan_module.decide(cli.path, "approved", 30, AT)
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)

    assert checkset.main(["pick", "--date", cli.plan.date, "--extra", "0"]) == 1

    assert "cannot write check frame" in capsys.readouterr().err
    assert not (cli.folder / "frames.json").exists()


def test_measure_passes_or_fails_on_recall(cli: SimpleNamespace, capsys: Any) -> None:
    plan_module.decide(cli.path, "approved", 30, AT)
    assert checkset.main(["pick", "--date", cli.plan.date, "--extra", "0"]) == 0
    frames = Frames.model_validate_json((cli.folder / "frames.json").read_text("utf-8"))
    face = Label(kind="face", box=(105, 105, 80, 80))
    plate = Label(kind="plate", box=(2000, 1400, 88, 22))
    labels: dict[str, tuple[Label, ...]] = {f.id: (face,) for f in frames.frames}
    draft = cli.folder / "draft.json"
    draft.write_text(Labels(blind=False, labels=labels).model_dump_json(), "utf-8")
    assert checkset.main(["labels", "--file", str(draft)]) == 0
    assert "labels-01.json" in capsys.readouterr().out
    assert checkset.main(["measure"]) == 1  # faces pass, but no plate labels at all
    out = capsys.readouterr().out
    assert "all face: " in out and "100.0%" in out and "all plate: 0/0 hidden = n/a (FAIL)" in out
    assert "extra face: 0/0 hidden = n/a (report only)" in out  # no extra frames: not gated
    assert "labelled NOT blind, min_cover 0.95" in out
    labels = {f.id: (face, plate) for f in frames.frames}
    draft.write_text(Labels(blind=True, labels=labels).model_dump_json(), "utf-8")
    assert checkset.main(["labels", "--file", str(draft)]) == 0
    cli.fake.boxes = [FACE, CAR, Box("plate", 2010, 1400, 88, 22, 0.9)]  # shifted 10 px ...
    assert checkset.main(["measure"]) == 0  # ... still fully covered after the margin
    cli.fake.boxes = [FACE]  # the plate is missed: listed with its covered share
    assert checkset.main(["measure", "--every", "2"]) == 1
    out = capsys.readouterr().out
    assert "MISS f001 plate" in out and "flagged as a near miss: no" in out
    cli.fake.boxes = [FACE, Box("near_face", 1990, 1380, 100, 100, 0.74)]  # on a PLATE:
    assert checkset.main(["measure", "--every", "2"]) == 1  # never counted as a flagged face
    assert "flagged as a near miss: no" in capsys.readouterr().out
    near = Box("near_face", 105, 105, 80, 80, 0.74)  # the face nearly found: missed, flagged
    cli.fake.boxes = [near, CAR, Box("plate", 2000, 1400, 88, 22, 0.9)]
    assert checkset.main(["measure", "--every", "2"]) == 1
    out = capsys.readouterr().out
    assert "MISS f001 face" in out and "flagged as a near miss: YES" in out
    assert "near misses flagged: " in out
    cli.fake.boxes = [FACE, CAR, Box("plate", 2000, 1400, 88, 22, 0.9)]
    assert checkset.main(["measure", "--every", "2", "--also-without", "f001"]) == 0
    assert "plan_without plate: " in capsys.readouterr().out
    result = json.loads((cli.folder / "result-every2.json").read_text("utf-8"))
    assert result["all"]["plate"]["recall"] == 1.0 and result["misses"] == []
    assert result["plan"]["gated"] and not result["plan_without"]["gated"]
    assert result["plan_without"]["without"] == ["f001"]
    cost = result["plan"]["pixelated"]["16:9"]
    assert 0 < cost["mean"] <= cost["max"] < 1 and cost["false_mean"] == 0
    assert result["seconds_per_frame"] >= 0
    assert checkset.main(["measure", "--also-without", "f999"]) == 1
    assert "not in the check set: ['f999']" in capsys.readouterr().err
    assert result["labelled"] == "blind" and result["min_cover"] == 0.95
    assert list(cli.folder.glob("overview-every2-*.png"))
    (cli.folder / "frames" / "f001.jpg").unlink()
    assert checkset.main(["measure"]) == 1
    assert "f001.jpg is missing" in capsys.readouterr().err


def test_extra_frames_need_clips_and_avoid_plan_shots(
    cli: SimpleNamespace, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_module.decide(cli.path, "approved", 30, AT)
    shot = cli.plan.shots[0]
    assert checkset.in_shot(cli.plan, shot.clip, shot.start + 0.5)
    assert checkset.in_shot(cli.plan, shot.clip, shot.end + 1.0)  # within the margin
    assert not checkset.in_shot(cli.plan, "elsewhere.MP4", shot.start)
    short = tuple(
        c.model_copy(update={"info": c.info.model_copy(update={"duration": 2.0})})
        for c in cli.plan.clips
    )
    stored = SimpleNamespace(plan=cli.plan.model_copy(update={"clips": short}), approved=True)
    monkeypatch.setattr(checkset, "stored_plans", lambda folder: [stored])
    assert checkset.main(["pick", "--date", cli.plan.date, "--extra", "3"]) == 1
    assert "no clips in the plan" in capsys.readouterr().err


def test_groups_split_plan_and_extra_frames() -> None:
    def frame(i: int, shot: str) -> CheckFrame:
        return CheckFrame(id=f"f{i:03d}", clip="c.MP4", size=1, fingerprint="x", time=1, shot=shot)

    frames = Frames(frames=(frame(1, "s001"), frame(2, "s002"), frame(3, "")))
    found = checkset.groups(frames)
    assert found == {"all": {"f001", "f002", "f003"}, "plan": {"f001", "f002"}, "extra": {"f003"}}
    assert checkset.groups(frames, ["f002"])["plan_without"] == {"f001"}
    assert checkset.GATED == ("all", "plan")


def test_pixelated_share_counts_overlaps_once() -> None:
    assert checkset.pixelated_share([(0, 0, 5, 10), (0, 0, 5, 10), (5, 0, 10, 5)], (10, 10)) == 0.75
    assert checkset.pixelated_share([], (10, 10)) == 0.0


def test_only_the_output_region_is_detected_and_pixelated() -> None:
    fake = FakeDetectors([FACE, Box("face", 3000, 1000, 90, 90, 0.9)])
    full = np.zeros((2160, 3840, 3), np.uint8)
    windows = [Window("16:9", 0, 0, 2000, 1125, 0.96), Window("9:16", 500, 0, 632, 1124, 1.7)]
    found = areas_at(fake, lambda t: full, 1.0, 1, S, windows)  # type: ignore[arg-type]  # a fake
    assert len(found) == 1 and found[0][2] <= 2000  # the face at x 3000 is outside: dropped
    assert areas_at(fake, lambda t: full, 1.0, 1, S, []) == []  # type: ignore[arg-type]


def test_cost_is_the_pixelated_share_of_each_output() -> None:
    window = Window("9:16", 100, 0, 100, 200, 1.0)
    assert checkset.window_share([(50, 0, 150, 100)], window) == 0.25  # half of it is outside
    assert checkset.window_share([(0, 0, 50, 50)], window) == 0.0


def test_measure_needs_an_approved_plan_with_the_frames(tmp_path: Path) -> None:
    _, frame = a_clip(tmp_path)
    frames = Frames(frames=(frame.model_copy(update={"shot": "s999"}),))
    with pytest.raises(CheckSetError, match="no APPROVED shot plan holds"):
        checkset.check_plan(tmp_path, frames)


def test_the_check_plan_is_the_one_whose_shot_holds_the_frame_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, frame = a_clip(tmp_path)
    frames = Frames(frames=(frame.model_copy(update={"shot": "s001", "time": 5.0}),))

    def plan_with(start: float) -> Any:
        shot = SimpleNamespace(id="s001", clip=frame.clip, start=start, end=start + 6)
        return SimpleNamespace(plan=SimpleNamespace(shots=[shot]), was_approved=True)

    old, newer = plan_with(2.0), plan_with(100.0)  # the replacement reuses the id s001
    monkeypatch.setattr(checkset, "stored_plans", lambda folder: [old, newer])
    assert checkset.check_plan(tmp_path, frames) is old.plan
