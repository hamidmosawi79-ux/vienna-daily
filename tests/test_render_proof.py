"""Stage 7b: the lead's proof sheet of an approved plan (no real footage: fakes)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_render_inputs import AT, a_plan

from vienna_daily.contracts.scenes import Shot
from vienna_daily.render import proof
from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.windows import Window, shot_windows
from vienna_daily.scenes import plan as plan_module
from vienna_daily.scenes.analysis import Tools
from vienna_daily.scenes.plan import write_plan

S = load_privacy_settings()
SIZE = (3840, 2160)
WIDE = Window("16:9", 0, 0, 3840, 2160, 0.5)


class FakeDetectors:
    """Boxes in the coordinates of the image it is given (the output region)."""

    def __init__(self, boxes: list[Box]) -> None:
        self.boxes = boxes

    def detect(self, image: Any) -> list[Box]:
        return list(self.boxes)


def frames_of(count: int) -> proof.Frames:
    def frames(
        shot: Shot, box: tuple[int, int, int, int], fps: float
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        h, w = box[3] - box[1], box[2] - box[0]
        for i in range(count):
            yield i / fps, np.full((h // 8, w // 8, 3), i, np.uint8)  # small: only drawn

    return frames


def test_people_are_flagged_when_their_head_area_is_not_pixelated() -> None:
    tall = Box("person", 100, 100, 40, 200, 0.9)  # 100 px in the output (scale 0.5)
    small = Box("person", 500, 100, 10, 60, 0.9)  # 30 px: below proof.min_person_px
    assert proof.flagged([tall, small], [], S, 0.5) == [tall]
    head = (100, 100, 140, 100 + int(200 * S.fallback.head_share) + 1)
    assert proof.flagged([tall], [head], S, 0.5) == []


def test_a_shot_gives_three_frames_and_every_flagged_frame(tmp_path: Path) -> None:
    shot = a_plan(tmp_path).shots[0]
    person = Box("person", 100, 100, 40, 150, 0.9)  # 75 px out: checked, no head fallback
    plain = proof.prove_shot(shot, [WIDE], frames_of(5), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    assert plain.detected == 5 and plain.flagged_frames == [] and len(plain.tiles) == 3
    assert all(t.shape == (proof.TILE[1], proof.TILE[0], 3) for t in plain.tiles)
    busy = proof.prove_shot(shot, [WIDE], frames_of(4), FakeDetectors([person]), S, SIZE)  # type: ignore[arg-type]
    assert len(busy.flagged_frames) == 4 and len(busy.tiles) == 3 + 4
    assert busy.flagged_frames[0] == pytest.approx(shot.start)
    one = proof.prove_shot(shot, [WIDE], frames_of(1), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]
    assert len(one.tiles) == 3  # start, middle and end are the same frame
    assert proof.prove_shot(shot, [], frames_of(3), FakeDetectors([]), S, SIZE).detected == 0  # type: ignore[arg-type]
    with pytest.raises(proof.ProofError, match="no frame could be read"):
        proof.prove_shot(shot, [WIDE], frames_of(0), FakeDetectors([]), S, SIZE)  # type: ignore[arg-type]


def test_pages_hold_twelve_tiles() -> None:
    tile = np.zeros((proof.TILE[1], proof.TILE[0], 3), np.uint8)
    sheets = proof.pages([tile] * 13)
    assert len(sheets) == 2 and sheets[0].shape == (3 * 360, 4 * 640, 3)


def test_frames_are_streamed_from_the_source(tmp_path: Path) -> None:
    shot = a_plan(tmp_path).shots[0]
    calls: list[list[str]] = []

    class Process:
        def __init__(self, args: list[str], **kwargs: Any) -> None:
            calls.append(args)
            data = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).tobytes() + b"x"  # 2 frames + rest
            self.stdout = SimpleNamespace(read=_reader(data))

        def kill(self) -> None:
            pass

        def wait(self) -> int:
            return 0

    tools = SimpleNamespace(ffmpeg="ffmpeg", popen=Process)
    got = list(proof.stream(tools)(shot, (10, 20, 16, 24), 15.0))  # type: ignore[arg-type]
    assert [t for t, _ in got] == [0.0, 1 / 15] and got[0][1].shape == (4, 6, 3)
    args = calls[0]
    assert (
        args[args.index("-ss") + 1] == f"{shot.start:.3f}"
        and args[args.index("-i") + 1] == shot.clip
    )
    assert "crop=6:4:10:20" in args[args.index("-vf") + 1]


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
    person = Box("person", 100, 100, 40, 150, 0.9)
    monkeypatch.setattr(proof, "Detectors", lambda settings: FakeDetectors([person]))
    monkeypatch.setattr(proof, "stream", lambda tools: frames_of(2))
    assert proof.main(["--plan", path.name]) == 1
    assert "only an APPROVED shot plan" in capsys.readouterr().err
    plan_module.decide(path, "approved", 30, AT)
    folder = work / proof.FOLDER / path.stem
    folder.mkdir(parents=True)
    (folder / "proof-99.png").write_bytes(b"old")  # a re-run replaces the sheets
    assert proof.main(["--plan", path.name]) == 0
    out = capsys.readouterr().out
    assert "PROOF: " in out and "review them before any render is accepted" in out
    summary = json.loads((folder / "proof.json").read_text("utf-8"))
    assert summary["frames_detected"] == 2 * len(plan.shots)
    assert summary["every_nth_frame"] == S.detection.every_nth_frame
    assert {len(s["flagged_frames"]) for s in summary["shots"]} <= {0, 2}  # per shot: all or none
    assert any(s["flagged_frames"] for s in summary["shots"])  # the 16:9-only shots (scale < 0.66)
    assert not (folder / "proof-99.png").exists() and (folder / "proof-01.png").exists()
    assert [w.profile for w in shot_windows(plan, plan.shots[0].id)]  # the plan has windows
