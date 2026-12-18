"""Stage 7b: the lead's proof sheet of an approved plan (no real footage: fakes)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Generator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from test_render_inputs import AT, a_plan

from vienna_daily.contracts.scenes import Shot
from vienna_daily.render import privacy_masks, proof
from vienna_daily.render.detectors import Box
from vienna_daily.render.masks import near_px, output_areas
from vienna_daily.render.privacy_masks import MaskStore
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.windows import Window, shot_windows
from vienna_daily.scenes import plan as plan_module
from vienna_daily.scenes.analysis import Tools
from vienna_daily.scenes.plan import write_plan
from vienna_daily.scenes.sheet import write_png

S = load_privacy_settings()
SIZE = (3840, 2160)
WIDE = Window("16:9", 0, 0, 3840, 2160, 0.5)


class FakeDetectors:
    """Boxes in the coordinates of the image it is given (the output region)."""

    def __init__(self, boxes: list[Box]) -> None:
        self.boxes = boxes

    def detect(self, image: Any) -> list[Box]:
        return list(self.boxes)


def detected(shot: Shot, every: int) -> int:
    return math.ceil(round((shot.end - shot.start) * proof.OUTPUT_FPS) / every)


def frames_of(count: int | None = None) -> proof.Frames:
    """`count` frames (None: as many as the shot has on the grid, a complete read)."""

    def frames(
        shot: Shot, box: tuple[int, int, int, int], every: int
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        h, w = box[3] - box[1], box[2] - box[0]
        n = detected(shot, every) if count is None else count
        for i in range(n):  # small frames: only drawn
            yield i * every / proof.OUTPUT_FPS, np.full((h // 8, w // 8, 3), i, np.uint8)

    return frames


REGION = (0, 0, 3840, 2160)
# scores just below what each kind needs: flagged on the proof
NEAR_FACE = S.accept.face_alone - 0.01
NEAR_PERSON = S.accept.person - 0.01
NEAR_PLATE = S.accept.plate - 0.01


def test_near_misses_are_flagged_when_uncovered_and_large_enough() -> None:
    tall = Box("near_person", 100, 100, 200, 600, NEAR_PERSON)  # 300 px tall in the output
    small = Box("near_person", 500, 100, 50, 200, NEAR_PERSON)  # a 22 px head: too small
    face = Box("near_face", 900, 100, 100, 100, NEAR_FACE)
    sure = Box("person", 1500, 100, 200, 600, 0.9)  # found: pixelated, not a flag
    hidden = output_areas([sure], S, SIZE, [WIDE])

    def flags(boxes: list[Box], areas: list[Any], box: Any = REGION) -> list[Box]:
        return proof.flagged(boxes, areas, S, box, [WIDE])

    assert flags([tall, small, face, sure], hidden) == [tall, face]
    assert [b.kind for b in flags([sure], [])] == ["near_person"]  # found, yet visible
    head = (100, 100, 300, 100 + int(600 * S.fallback.head_share) + 1)
    assert flags([tall], [head]) == []
    assert flags([face], [(880, 80, 1010, 210)]) == []
    assert flags([tall], [], (2000, 0, 3840, 2160)) == []  # outside
    assert flags([face], [], (0, 0, 3840, 125)) == [face]  # partly visible


def test_the_same_person_is_one_track() -> None:
    a, b = Box("person", 0, 0, 100, 200, 0.9), Box("person", 1000, 0, 100, 200, 0.9)
    moved = Box("person", 10, 0, 100, 200, 0.9)
    tracks: list[proof.Track] = []
    first = proof.follow(tracks, [a, b], 1, S)
    assert len(tracks) == 2 and first == tracks
    assert proof.follow(tracks, [moved], 1 + S.proof.track_gap, S) == [tracks[0]]
    proof.follow(tracks, [b], 2 + 2 * S.proof.track_gap, S)  # seen too long ago: a new person
    assert len(tracks) == 3
    twins = proof.follow(tracks, [moved, moved], 2 + S.proof.track_gap, S)
    assert {id(t) for t in twins} == {id(tracks[0]), id(tracks[3])}  # one person per track
    assert proof.iou(a, b) == 0.0


def test_near_boxes_of_one_frame_are_grouped() -> None:
    person = Box("near_person", 100, 100, 40, 200, 0.25)
    face = Box("near_face", 110, 105, 20, 20, 0.3)  # inside the person: the same one
    twin = Box("near_person", 102, 101, 40, 198, 0.22)  # the same person from another pass
    neighbour = Box("near_person", 150, 100, 40, 200, 0.25)  # side by side: someone else
    groups = proof.group([face, person, twin, neighbour], S)
    assert sorted(len(g) for g in groups) == [1, 3]
    assert [neighbour] in groups
    merged = proof.union(next(g for g in groups if len(g) == 3), S, 0.5)
    assert (merged.x, merged.y, merged.x1, merged.y1) == (100, 100, 142, 300)
    best = max([person, face, twin], key=lambda b: near_px(b, S, 0.5))
    assert (merged.kind, merged.score) == (best.kind, best.score)
    assert proof.group([], S) == []
    assert proof.inside_share(person, neighbour) == 0.0


def test_a_small_jittering_box_stays_one_track() -> None:
    """The proof of -03 split such boxes into a new track every few frames (IoU < 0.3)."""
    rng = np.random.default_rng(7)
    tracks: list[proof.Track] = []
    for index in range(1, 91):
        if index % 7 == 0:
            continue  # missed in some frames (score flicker)
        dx, dy = rng.uniform(-0.25, 0.25, 2) * 12  # +-25 % of a 12 px box
        proof.follow(tracks, [Box("near_face", 500 + dx, 300 + dy, 12, 12, 0.3)], index, S)
    assert len(tracks) == 1
    far = Box("near_face", 900, 300, 12, 12, 0.3)  # 33 widths away: someone else
    proof.follow(tracks, [far], 91, S)
    assert len(tracks) == 2
    assert proof.distance(far, tracks[0].last) > S.proof.track_reach


def test_a_stranger_never_takes_over_a_wide_track() -> None:
    """Review of PR #66: a 400 px person box once reached a small face 300 px away."""
    tracks: list[proof.Track] = []
    wide = Box("near_person", 100, 100, 400, 800, 0.25)
    proof.follow(tracks, [wide], 1, S)
    stranger = Box("near_face", 400, 120, 20, 20, 0.3)  # inside one person-width, not the face
    proof.follow(tracks, [stranger], 2, S)  # the person's box dropped out this frame
    assert len(tracks) == 2
    big_face = Box("near_face", 410, 120, 60, 60, 0.3)  # same kind, 3x as wide, close by
    proof.follow(tracks, [big_face], 3, S)
    assert len(tracks) == 3
    assert not proof.alike(stranger, big_face)
    assert proof.alike(stranger, Box("near_face", 0, 0, 39, 39, 0.3))


def test_a_queue_of_people_never_chains_into_one_group() -> None:
    queue = [Box("near_person", 100 + 30 * i, 100, 50 - i, 200, 0.25) for i in range(3)]
    groups = proof.group(queue, S)  # each lies 0.4 inside the one before: no group
    assert len(groups) == 3
    chain = [Box("near_person", x, 100, w, 200, 0.25) for x, w in ((100, 50), (120, 49), (145, 48))]
    # B lies 0.6 inside A; C lies 0.5 inside B but only 0.1 inside A: C is someone else
    assert sorted(len(g) for g in proof.group(chain, S)) == [1, 2]


def test_short_near_misses_are_counted_and_the_shown_ones_numbered(tmp_path: Path) -> None:
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.4})  # 6 detected frames
    steady = Box("near_face", 3000, 100, 100, 100, NEAR_FACE)
    flicker = Box("near_face", 200, 900, 100, 100, NEAR_FACE)  # far away: its own track

    class Mixed(FakeDetectors):
        def __init__(self) -> None:
            super().__init__([])
            self.n = 0

        def detect(self, image: Any) -> list[Box]:
            self.n += 1
            return [flicker, steady] if self.n == 1 else [steady]

    result = proof.prove_shot(shot, [WIDE], frames_of(), Mixed(), S, SIZE)  # type: ignore[arg-type]
    assert (len(result.people), result.hidden) == (1, 1)
    shown = result.people[0]
    assert shown.last == steady and shown.tile is not None
    assert f"NEAR FACE {proof.NUMBER} " in shown.caption  # the number: drawn once known
    numbered = np.zeros_like(shown.tile)
    proof.caption(numbered, shown.caption.replace(proof.NUMBER, "1"))  # what the tile shows
    bar = slice(proof.TILE[1] - 22, proof.TILE[1])
    assert np.array_equal(numbered[bar], shown.tile[bar])  # numbered 1, not 2 (the hidden one)
    assert any(line.startswith("1 short near miss(es) NOT shown")
               for line in proof.summary_lines([result]))  # fmt: skip


def test_a_found_face_seen_briefly_is_counted_with_its_time(tmp_path: Path) -> None:
    """Shown only from proof.min_seen frames on (lead 2026-12-14), but never silently dropped."""
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.6})  # 9 detected frames
    small = Box("face", 3000, 100, 30, 40, S.accept.face_alone)  # 20 px: found, not pixelated
    few = S.proof.min_seen - 1
    brief = proof.prove_shot(shot, [WIDE], frames_of(), FirstFrames([small], few), S, SIZE)  # type: ignore[arg-type]
    assert (brief.people, brief.hidden, brief.hidden_found) == ([], 1, [shot.start])
    assert any(line.startswith("1 of these are faces") for line in proof.summary_lines([brief]))
    steady = proof.prove_shot(shot, [WIDE], frames_of(), FirstFrames([small], few + 1), S, SIZE)  # type: ignore[arg-type]
    assert (len(steady.people), steady.hidden_found) == (1, [])
    doubtful = Box("near_face", 3000, 100, 100, 100, NEAR_FACE)
    weak = proof.prove_shot(shot, [WIDE], frames_of(), FirstFrames([doubtful], few), S, SIZE)  # type: ignore[arg-type]
    assert (weak.hidden, weak.hidden_found) == (1, [])
    path = tmp_path / "shot.npz"
    proof.save_shot(path, "key", brief)
    kept = proof.load_shot(path, "key", shot)
    assert kept is not None and kept.hidden_found == brief.hidden_found


def test_grouping_changes_only_the_flags_never_the_masks(tmp_path: Path) -> None:
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.3})
    crowd = [
        Box("near_person", 2000, 100, 200, 600, NEAR_PERSON),
        Box("near_person", 2002, 101, 200, 598, NEAR_PERSON),  # a second pass of the same person
        Box("near_face", 2050, 105, 100, 100, NEAR_FACE),
        Box("person", 100, 100, 200, 600, 0.9),  # found: pixelated
    ]
    grouped = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors(crowd), S, SIZE)  # type: ignore[arg-type]
    loose = S.model_copy(update={"proof": S.proof.model_copy(update={"group_overlap": 1.0})})
    apart = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors(crowd), loose, SIZE)  # type: ignore[arg-type]
    assert len(grouped.people) == 1 and len(apart.people) >= 2  # one tile, not one per box
    assert grouped.boxes == apart.boxes and grouped.areas == apart.areas  # masks identical


class FirstFrames(FakeDetectors):
    """Gives its boxes in the first `frames` detected frames only (a flicker)."""

    def __init__(self, boxes: list[Box], frames: int) -> None:
        super().__init__(boxes)
        self.left = frames

    def detect(self, image: Any) -> list[Box]:
        self.left -= 1
        return list(self.boxes) if self.left >= 0 else []


@pytest.mark.parametrize("seen", [S.proof.min_seen - 1, S.proof.min_seen])
def test_a_near_miss_is_shown_only_when_seen_often_enough(tmp_path: Path, seen: int) -> None:
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.4})  # 12 output frames: 6 detected
    near = Box("near_face", 3000, 100, 100, 100, NEAR_FACE)
    result = proof.prove_shot(shot, [WIDE], frames_of(), FirstFrames([near], seen), S, SIZE)  # type: ignore[arg-type]
    shown = seen >= S.proof.min_seen
    assert len(result.people) == int(shown)
    assert len(result.tiles) == 3 + int(shown)  # the 3 sample frames always
    assert len(result.flagged_frames) == (seen if shown else 0)
    assert len(result.boxes) == result.detected  # the masks keep every detected frame


def test_a_near_plate_in_a_larger_near_face_is_its_own_flag(tmp_path: Path) -> None:
    """Review of PR #71: the plate joined the wall's track and was on no tile and in no count."""
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.4})  # 6 detected frames
    boxes = [
        Box("vehicle", 1400, 800, 190, 500, 0.9),  # too narrow for its zone: 95 px
        Box("near_face", 1000, 400, 1200, 1200, NEAR_FACE),
        Box("plate", 1420, 1000, 130, 30, NEAR_PLATE),
    ]
    result = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors(boxes), S, SIZE)  # type: ignore[arg-type]
    assert [t.last.kind for t in result.people] == ["near_face", "near_plate"]
    assert "NEAR PLATE" in result.people[1].caption and "plate 65px" in result.people[1].caption


def test_the_summary_page_ranks_shots_by_flagged_people() -> None:
    shots = [proof.ShotProof(f"s{i:02d}", "C:/x/clip.MP4", 0, 6) for i in range(80)]
    for i, p in enumerate(shots[:75]):
        p.people = [proof.Track(Box("person", 0, 0, 1, 1, 1), 0, 20, 1)] * (i % 3 + 1)
    pages = proof.summary_pages(shots)
    assert len(pages) == 2 and pages[0].shape == (3 * 360 + proof.LEGEND_H, 4 * 640, 3)
    assert len(proof.summary_pages(shots[75:])) == 1  # nothing flagged: still one page


def test_a_shot_gives_three_frames_and_one_tile_per_near_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long = a_plan(tmp_path).shots[0]
    shot = long.model_copy(update={"end": long.start + 0.3})  # 9 output frames: 5 detected
    person = Box("person", 100, 100, 200, 600, 0.9)  # found: pixelated, never flagged
    plain = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    assert plain.detected == 5 and plain.flagged_frames == []
    assert (
        len(plain.boxes) == len(plain.areas) == 5
    )  # the masks the render reuses and len(plain.tiles) == 3
    assert all(t.shape == (proof.TILE[1], proof.TILE[0], 3) for t in plain.tiles)
    covered = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors([person]), S, SIZE)  # type: ignore[arg-type]
    assert covered.flagged_frames == [] and len(covered.tiles) == 3  # the fallbacks cover it
    near = Box("near_person", 2000, 100, 200, 600, NEAR_PERSON)
    face = Box("near_face", 3000, 100, 100, 100, NEAR_FACE)
    busy = proof.prove_shot(shot, [WIDE], frames_of(), FakeDetectors([person, near, face]), S, SIZE)  # type: ignore[arg-type]
    assert len(busy.flagged_frames) == 5 and len(busy.people) == 2
    assert len(busy.tiles) == 3 + 2  # one tile per near miss, not per frame
    assert busy.flagged_frames[0] == pytest.approx(shot.start)
    short = shot.model_copy(update={"end": shot.start + 0.05})  # less than one frame expected
    one = proof.prove_shot(short, [WIDE], frames_of(1), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    assert len(one.tiles) == 3  # start, middle and end are the same frame
    with pytest.raises(proof.ProofError, match=r"2 frames were read .* the shot needs 5"):
        proof.prove_shot(shot, [WIDE], frames_of(2), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    one_short = frames_of(4)  # 4 of 5: the old rule (up to 10 % short) accepted this
    with pytest.raises(proof.ProofError, match=r"4 frames were read .* the shot needs 5"):
        proof.prove_shot(shot, [WIDE], one_short, FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    assert proof.prove_shot(shot, [], frames_of(3), FakeDetectors([]), S, SIZE).detected == 0  # type: ignore[arg-type]
    with pytest.raises(proof.ProofError, match="no frame could be read"):
        proof.prove_shot(shot, [WIDE], frames_of(0), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]


def test_pages_hold_twelve_tiles() -> None:
    tile = np.zeros((proof.TILE[1], proof.TILE[0], 3), np.uint8)
    sheets = proof.pages([tile] * 13)
    assert len(sheets) == 2 and sheets[0].shape == (3 * 360 + proof.LEGEND_H, 4 * 640, 3)
    assert proof.summary_pages([])[0].shape == sheets[0].shape  # every page the same size


def test_every_page_has_a_legend_and_each_kind_its_own_colour() -> None:
    """Lead 2026-12-18: with one colour for every blurred area the sheet could not be read."""
    tile = np.zeros((proof.TILE[1], proof.TILE[0], 3), np.uint8)
    (sheet,) = proof.pages([tile])
    strip = sheet[-proof.LEGEND_H :]
    assert np.array_equal(strip, proof.legend(sheet.shape[1])) and strip.any()
    assert np.array_equal(proof.summary_pages([])[0][-proof.LEGEND_H :], strip)
    colours = [c for c, _ in proof.LEGEND]
    assert len(set(colours)) == len(colours) == 6  # four kinds, the flag, the video's edge
    for colour in colours:  # each colour is drawn in the legend
        assert (strip == colour).all(axis=2).any()
    image = np.zeros((1080, 1920, 3), np.uint8)
    window = Window("16:9", 0, 0, 1920, 1080, 1.0)
    areas = [("face", (100, 100, 200, 200)), ("plate_zone", (900, 500, 1300, 700))]
    drawn = proof._tile(image, (0, 0), [window], areas, [], "x")  # type: ignore[arg-type]
    for kind in ("face", "plate_zone"):
        assert (drawn == proof.AREA_COLOURS[kind][0]).all(axis=2).any()
    assert not (drawn == proof.AREA_COLOURS["plate"][0]).all(axis=2).any()


def test_the_page_spool_writes_each_page_as_soon_as_it_is_full(tmp_path: Path) -> None:
    folder = tmp_path / proof.SPOOL
    folder.mkdir()
    (folder / "page-00009.png").write_bytes(b"stale")  # from a run that stopped
    spool = proof.PageSpool(folder)
    assert list(folder.iterdir()) == []
    tile = np.zeros((proof.TILE[1], proof.TILE[0], 3), np.uint8)
    spool.add([tile] * (proof.COLUMNS * proof.ROWS))
    assert [p.name for p in folder.iterdir()] == ["page-00001.png"]  # on disk at once
    spool.add([tile])
    assert len(list(folder.iterdir())) == 1  # a partly filled page waits
    assert [p.name for p in spool.close()] == ["page-00001.png", "page-00002.png"]
    assert spool.close() == spool.files  # nothing left to write


def test_prove_keeps_no_tile_in_memory_and_puts_the_summary_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = a_plan(tmp_path / "used")
    near = Box("near_person", 2000, 100, 200, 600, NEAR_PERSON)  # one flagged near miss per shot
    folder = tmp_path / "proof"
    folder.mkdir()
    (folder / "proof-99.png").write_bytes(b"old")  # a re-run replaces the sheets
    proved: list[proof.ShotProof] = []
    real = proof.prove_shot

    def keep(*args: Any) -> proof.ShotProof:
        proved.append(real(*args))
        return proved[-1]

    monkeypatch.setattr(proof, "prove_shot", keep)
    key = privacy_masks.mask_key("0" * 64, S, "ffmpeg version test")
    summary = proof.prove(plan, key, frames_of(), FakeDetectors([near]), S, folder)  # type: ignore[arg-type]  # the fake has detect() only
    assert len(proved) == len(plan.shots)
    assert all(p.tiles == [] and all(t.tile is None for t in p.people) for p in proved)
    first = len(proof.summary_pages(proved))
    expected = first + math.ceil(len(plan.shots) * (3 + 1) / (proof.COLUMNS * proof.ROWS))
    names = sorted(p.name for p in folder.glob("proof-*.png"))
    assert names == [f"proof-{i:02d}.png" for i in range(1, expected + 1)]
    assert summary["sheets"] == expected and summary["near_misses"] == len(plan.shots)
    assert not (folder / proof.SPOOL).exists() and not (folder / "proof-99.png").exists()
    reference = tmp_path / "summary.png"
    write_png(reference, proof.summary_pages(proved)[0])
    assert (folder / names[0]).read_bytes() == reference.read_bytes()  # the summary is first


class StopAfter(FakeDetectors):
    """Detects like FakeDetectors, then fails (a crash or Ctrl+C mid-run)."""

    def __init__(self, boxes: list[Box], calls: int, error: BaseException) -> None:
        super().__init__(boxes)
        self.calls, self.error = calls, error

    def detect(self, image: Any) -> list[Box]:
        self.calls -= 1
        if self.calls < 0:
            raise self.error
        return super().detect(image)


@pytest.mark.parametrize("error", [RuntimeError("crash"), KeyboardInterrupt()])
def test_a_stopped_run_leaves_the_last_proof_exactly_as_it_was(
    tmp_path: Path, error: BaseException
) -> None:
    plan = a_plan(tmp_path / "used")
    crowd = [Box("near_person", 100 + 120 * i, 100, 100, 600, NEAR_PERSON) for i in range(30)]
    key = privacy_masks.mask_key("0" * 64, S, "ffmpeg version test")
    folder = tmp_path / "proof"
    proof.prove(plan, key, frames_of(), FakeDetectors(crowd), S, folder)  # type: ignore[arg-type]  # the fake has detect() only
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert any(p.parts[0] == "masks" for p in before) and Path("proof.json") in before
    first_shot = detected(plan.shots[0], S.detection.every_nth_frame)
    stop = StopAfter(crowd, first_shot + 1, error)  # fails in the 2nd shot: pages are spooled
    with pytest.raises(type(error)):
        proof.prove(plan, key, frames_of(), stop, S, folder)  # type: ignore[arg-type]  # the fake has detect() only
    after = {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    kept = [p for p in after if p.parts[0] == proof.SAVED]
    assert [p.name for p in kept] == [f"{plan.shots[0].id}.npz"]  # the finished shot
    for p in kept:
        del after[p]
    assert after == before  # the old sheets, masks and proof.json, together and unchanged
    assert not (folder / proof.SPOOL).exists()


def files_of(folder: Path) -> dict[Path, bytes]:
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def stopped_run(tmp_path: Path) -> tuple[Any, dict[str, Any], list[Box], Path]:
    """A run that crashed in its 2nd shot: (plan, key, boxes, folder)."""
    plan = a_plan(tmp_path / "used")
    crowd = [Box("near_person", 100 + 120.3 * i, 100, 100, 600, NEAR_PERSON) for i in range(5)]
    crowd.append(Box("face", 3000.7, 500, 90, 90, 0.9))  # pixelated: areas are kept too
    key = privacy_masks.mask_key("0" * 64, S, "ffmpeg version test")
    folder = tmp_path / "proof"
    calls = detected(plan.shots[0], S.detection.every_nth_frame) + 1
    stop = StopAfter(crowd, calls, RuntimeError("crash"))
    with pytest.raises(RuntimeError):
        proof.prove(plan, key, frames_of(), stop, S, folder)  # type: ignore[arg-type]  # the fake has detect() only
    return plan, key, crowd, folder


def proved_shots(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The ids of the shots detected from now on."""
    ids: list[str] = []
    real = proof.prove_shot

    def note(shot: Shot, *args: Any) -> proof.ShotProof:
        ids.append(shot.id)
        return real(shot, *args)

    monkeypatch.setattr(proof, "prove_shot", note)
    return ids


def test_a_stopped_run_goes_on_and_gives_the_same_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan, key, crowd, folder = stopped_run(tmp_path)
    ids = proved_shots(monkeypatch)
    proof.prove(plan, key, frames_of(), FakeDetectors(crowd), S, folder)  # type: ignore[arg-type]  # the fake has detect() only
    assert ids == [s.id for s in plan.shots[1:]]  # the finished shot is not detected again
    assert capsys.readouterr().out.count("kept from the stopped run") == 1
    proof.prove(plan, key, frames_of(), FakeDetectors(crowd), S, tmp_path / "whole")  # type: ignore[arg-type]  # the fake has detect() only
    resumed, whole = files_of(folder), files_of(tmp_path / "whole")
    a, b = (json.loads(f.pop(Path("proof.json"))) for f in (resumed, whole))
    assert a.pop("seconds_per_frame") > 0 and b.pop("seconds_per_frame") > 0
    assert a == b and resumed == whole  # sheets and masks, byte for byte; nothing left over


@pytest.mark.parametrize("change", ["plan", "settings", "code", "damaged", "empty"])
def test_a_kept_shot_is_detected_again_when_anything_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    plan, key, crowd, folder = stopped_run(tmp_path)
    (kept,) = (folder / proof.SAVED).glob("*.npz")
    settings = S
    if change == "plan":
        key = privacy_masks.mask_key("1" * 64, S, "ffmpeg version test")
    elif change == "settings":  # not part of the mask key, but it changes the sheets
        shown = S.proof.model_copy(update={"min_seen": S.proof.min_seen + 1})
        settings = S.model_copy(update={"proof": shown})
    elif change == "code":
        monkeypatch.setattr(proof, "CODE_SHA256", "0" * 64)
    elif change == "damaged":
        data = bytearray(kept.read_bytes())
        data[len(data) // 2 :] = bytes(len(data) - len(data) // 2)  # zeros after a power cut
        kept.write_bytes(data)
    else:
        kept.write_bytes(b"")
    ids = proved_shots(monkeypatch)
    proof.prove(plan, key, frames_of(), FakeDetectors(crowd), settings, folder)  # type: ignore[arg-type]  # the fake has detect() only
    assert ids == [s.id for s in plan.shots]


def test_a_shot_without_tiles_is_kept_too(tmp_path: Path) -> None:
    shot = a_plan(tmp_path / "used").shots[0]
    path = tmp_path / "s.npz"
    empty = proof.ShotProof(shot.id, shot.clip, shot.start, shot.end)  # no output window
    proof.save_shot(path, "key", empty)
    assert proof.load_shot(path, "key", shot) == empty


def test_numpy_detections_can_be_saved(tmp_path: Path) -> None:
    """YuNet gives numpy float32 values: proof.json failed on them after a full run."""
    plan = a_plan(tmp_path / "used")
    f = np.float32
    boxes = [
        Box("near_face", f(2000), f(100), f(100), f(100), f(NEAR_FACE)),  # type: ignore[arg-type]  # what the model really gives
        Box("face", f(3000), f(100), f(90), f(90), f(0.9)),  # type: ignore[arg-type]  # what the model really gives
    ]
    assert all(type(v) is float for b in boxes for v in (b.x, b.y, b.w, b.h, b.score))
    key = privacy_masks.mask_key("0" * 64, S, "ffmpeg version test")
    summary = proof.prove(plan, key, frames_of(), FakeDetectors(boxes), S, tmp_path / "proof")  # type: ignore[arg-type]  # the fake has detect() only
    assert summary["near_misses"] == len(plan.shots)
    assert (tmp_path / "proof" / "proof.json").is_file()


def test_over_99_sheets_are_named_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = a_plan(tmp_path / "used")
    crowd = [Box("near_person", 100 + 120 * i, 100, 100, 600, NEAR_PERSON) for i in range(30)]
    monkeypatch.setattr(proof, "COLUMNS", 1)  # one tile per sheet
    monkeypatch.setattr(proof, "ROWS", 1)
    key = privacy_masks.mask_key("0" * 64, S, "ffmpeg version test")
    summary = proof.prove(plan, key, frames_of(), FakeDetectors(crowd), S, tmp_path / "proof")  # type: ignore[arg-type]  # the fake has detect() only
    count = summary["sheets"]
    assert count >= 100
    names = sorted(p.name for p in (tmp_path / "proof").glob("proof-*.png"))
    assert names == [f"proof-{i:0{len(str(count))}d}.png" for i in range(1, count + 1)]


def test_frames_are_streamed_from_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shot = a_plan(tmp_path).shots[0]
    calls: list[list[str]] = []

    code = [0]

    class Process:
        def __init__(self, args: list[str], **kwargs: Any) -> None:
            calls.append(args)
            data = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).tobytes() + b"x"  # 2 frames + rest
            self.stdout = SimpleNamespace(read=_reader(data))
            kwargs["stderr"].write(b"broken NAL unit")
            self.returncode: int | None = None

        def kill(self) -> None:
            self.returncode = -9

        def poll(self) -> int | None:
            return self.returncode

        def wait(self) -> int:
            self.returncode = code[0] if self.returncode is None else self.returncode
            return self.returncode

    tools = SimpleNamespace(ffmpeg="ffmpeg", popen=Process)
    got = list(proof.stream(tools)(shot, (10, 20, 16, 24), 2))  # type: ignore[arg-type]
    assert [t for t, _ in got] == [0.0, 2 / proof.OUTPUT_FPS] and got[0][1].shape == (4, 6, 3)
    args = calls[0]
    assert (
        args[args.index("-ss") + 1] == f"{shot.start:.3f}"
        and args[args.index("-i") + 1] == shot.clip
    )
    vf = args[args.index("-vf") + 1]
    assert vf == r"fps=30000/1001,select=not(mod(n\,2)),format=bgr24,crop=6:4:10:20"
    assert args[args.index("-fps_mode") + 1] == "passthrough"  # no frame doubled for the gaps
    list(proof.stream(tools)(shot, (10, 20, 16, 24), 1))  # type: ignore[arg-type]
    assert calls[-1][calls[-1].index("-vf") + 1].startswith("fps=30000/1001,format=bgr24")
    code[0] = 1  # ffmpeg failed part-way: never a quiet, shorter shot
    with pytest.raises(proof.ProofError, match=r"ffmpeg stopped \(exit 1\) after 2 frames.*NAL"):
        list(proof.stream(tools)(shot, (10, 20, 16, 24), 2))  # type: ignore[arg-type]
    code[0] = 0
    early = cast(Generator[Any, None, None], proof.stream(tools)(shot, (10, 20, 16, 24), 2))  # type: ignore[arg-type]
    next(early)
    early.close()  # the consumer stops early: ffmpeg is killed
    timer_kill: list[Any] = []
    monkeypatch.setattr(proof, "TIMEOUT", 0.0)  # the timer fires at once: a hung ffmpeg

    class Hung(Process):
        def kill(self) -> None:
            timer_kill.append(1)
            super().kill()

    hung = SimpleNamespace(ffmpeg="ffmpeg", popen=Hung)
    with pytest.raises(proof.ProofError, match="ffmpeg stopped"):
        for _ in proof.stream(hung)(shot, (10, 20, 16, 24), 2):  # type: ignore[arg-type]
            time.sleep(0.05)  # let the timer run
    assert timer_kill


def _reader(data: bytes) -> Any:
    position = [0]

    def read(size: int) -> bytes:
        chunk = data[position[0] : position[0] + size]
        position[0] += size
        return chunk

    return read


def test_the_cli_proves_an_approved_plan_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    store, work, source = tmp_path / "store", tmp_path / "work", tmp_path / "used"
    plan = a_plan(source)
    path = store / "shot_plans" / f"shot-plan-{plan.date}-01.json"
    write_plan(path, plan)
    monkeypatch.setattr(proof, "load_config", lambda: None)
    monkeypatch.setattr(proof, "build_paths", lambda config, create: SimpleNamespace(
        store_dir=store, work_dir=work))  # fmt: skip
    monkeypatch.setattr(proof, "load_ingest_settings", lambda: SimpleNamespace(source=source))
    monkeypatch.setattr(Tools, "find", classmethod(lambda cls: None))
    monkeypatch.setattr(proof, "ffmpeg_build", lambda tools: "ffmpeg version test")
    monkeypatch.setattr(privacy_masks, "ffmpeg_build", lambda tools: "ffmpeg version test")
    person = Box("person", 100, 100, 40, 400, 0.9)
    monkeypatch.setattr(proof, "Detectors", lambda settings: FakeDetectors([person]))
    monkeypatch.setattr(proof, "stream", lambda tools: frames_of())
    assert proof.main(["--plan", path.name]) == 1
    assert "only an APPROVED shot plan" in capsys.readouterr().err
    plan_module.decide(path, "approved", 30, AT)
    folder = work / proof.FOLDER / path.stem
    folder.mkdir(parents=True)
    (folder / "proof-old.png").write_bytes(b"old")  # a re-run replaces the sheets
    assert proof.main(["--plan", path.name]) == 0
    out = capsys.readouterr().out
    assert "PROOF: " in out and "review them before any render is accepted" in out
    summary = json.loads((folder / "proof.json").read_text("utf-8"))
    assert summary["frames_detected"] == sum(detected(s, 2) for s in plan.shots)
    assert summary["mask_key"]["plan_sha256"] == item_sha(path)
    saved = MaskStore.for_plan(work, path, item_sha(path), S, None)  # type: ignore[arg-type]
    first = plan.shots[0]
    total = round((first.end - first.start) * proof.OUTPUT_FPS)
    assert saved.load(first, 2, total).shot == first.id  # the render finds the proof's masks
    assert sorted(f.stem for f in (folder / "masks").glob("*.json")) == sorted(
        s.id for s in plan.shots
    )
    assert summary["every_nth_frame"] == S.detection.every_nth_frame
    assert summary["near_misses"] == 0  # a found person is pixelated, not flagged
    assert all(s["near_misses"] == [] for s in summary["shots"])
    assert not (folder / "proof-old.png").exists() and (folder / "proof-01.png").exists()
    before = files_of(folder)  # a sample of one shot goes beside it and changes nothing here
    assert proof.main(["--plan", path.name, "--shots", first.id]) == 0
    assert "a SAMPLE, not the proof" in capsys.readouterr().out
    sample = folder.with_name(folder.name + "-sample")
    assert [f.stem for f in (sample / "masks").glob("*.json")] == [first.id]
    assert files_of(folder) == before
    assert proof.main(["--plan", path.name, "--shots", f"{first.id},s999"]) == 1
    assert "not in the plan: s999" in capsys.readouterr().err
    for none in (",", ""):  # never the full proof
        assert proof.main(["--plan", path.name, "--shots", none]) == 1
        assert "names no shot" in capsys.readouterr().err and files_of(folder) == before
    title = proof.summary_pages([], "SAMPLE (not the proof)")[0]
    assert not np.array_equal(title, proof.summary_pages([])[0])  # said on the sheet too
    assert [w.profile for w in shot_windows(plan, plan.shots[0].id)]  # the plan has windows


def test_tracks_match_the_best_overlap_first() -> None:
    left, right = Box("person", 0, 0, 100, 200, 0.9), Box("person", 60, 0, 100, 200, 0.9)
    tracks: list[proof.Track] = []
    proof.follow(tracks, [left, right], 1, S)
    near_right = Box("person", 50, 0, 100, 200, 0.9)  # overlaps both; best with the right one
    near_left = Box("person", 5, 0, 100, 200, 0.9)
    got = proof.follow(tracks, [near_right, near_left], 2, S)
    assert got == [tracks[1], tracks[0]] and len(tracks) == 2


def test_after_the_fallbacks_only_a_small_head_is_left_flagged() -> None:
    people = [Box("person", 100 + 300 * i, 100, 40 + 20 * i, 200 + 150 * i, 0.9) for i in range(6)]
    areas = output_areas(people, S, SIZE, [WIDE])
    small = Box("near_person", 100, 100, 40, 200, 0.9)  # a 22 px head: found, left visible
    assert proof.flagged(people, areas, S, REGION, [WIDE]) == [small]


def item_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_proof_reads_the_render_frames_with_real_ffmpeg(tmp_path: Path) -> None:
    """Every 2nd frame of the proof's stream is the render's frame 0, 2, 4 ... (real ffmpeg on
    a 119.88 fps test clip, like the DJI sources)."""
    tools = Tools.find()
    clip = tmp_path / "clip.mp4"
    subprocess.run([tools.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=160x96:rate=120000/1001:duration=1.5", "-c:v", "libx264",
                    "-qp", "0", "-pix_fmt", "yuv444p", str(clip)], check=True)  # fmt: skip
    shot = a_plan(tmp_path).shots[0].model_copy(update={"clip": str(clip), "start": 0.2,
                                                        "end": 1.2})  # fmt: skip
    box = (16, 8, 144, 88)
    full = [f.copy() for _, f in proof.stream(tools)(shot, box, 1)]
    half = [(t, f.copy()) for t, f in proof.stream(tools)(shot, box, 2)]
    assert len(full) == 30 and len(half) == 15
    assert all(np.array_equal(f, full[2 * k]) for k, (_, f) in enumerate(half))
    assert half[1][0] == pytest.approx(2 / proof.OUTPUT_FPS)
