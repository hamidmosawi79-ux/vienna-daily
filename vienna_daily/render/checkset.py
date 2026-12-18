"""The labelled privacy check set and the recall gate (Stage 7b).

The check frames are real footage (faces, plates): they live only in
data/work/privacy_check and never go into git.

  python -m vienna_daily.render.checkset pick --date 2026-12-07 [--extra 22]
      picks frames: two from every shot of the approved plan of that date, plus the busiest of
      random frames outside those shots (any clip); writes frames.json and a JPG per frame.
  python -m vienna_daily.render.checkset labels --file DRAFT.json
      stores hand-made labels (blind: written from the raw frames before any detection is
      seen) as data/store/privacy_check/labels-NN.json, create-only and backed up with the
      store; the newest version is used.
  python -m vienna_daily.render.checkset measure [--every 1|2] (default: the config's)
      detects every frame again from the source (with its neighbours for --every 2), measures
      recall of faces and readable plates, writes result-every<N>.json and overview sheets
      (labels green / red, pixelated areas cyan, misses magenta, every label enlarged below).
      Exit 0 only when each recall reaches its check.min_recall_<kind>, on the plan frames AND
      on all frames (faces: the measured floor, plates: 95 %).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vienna_daily.contracts import ShotPlan
from vienna_daily.contracts.base import describe_errors
from vienna_daily.core import ConfigError, build_paths, load_config
from vienna_daily.ingest.index import fingerprint
from vienna_daily.render.detectors import Box, DetectorError, Detectors, versions
from vienna_daily.render.masks import (
    PLATE_LIKE,
    Rect,
    cover,
    hold,
    near_misses,
    near_target,
    output_areas,
)
from vienna_daily.render.privacy_settings import PrivacySettings, load_privacy_settings
from vienna_daily.render.windows import Window, WindowError, frame_windows, region
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.plan import PlanError, stored_plans, write_create_only
from vienna_daily.scenes.settings import ScenesConfigError, load_scenes_settings
from vienna_daily.scenes.sheet import grab_frame, write_png

FOLDER = "privacy_check"
OUTPUT_FRAME = 1001 / 30000  # one output frame at 29.97 fps
TILE = (960, 540)
ZOOM_HEIGHT = 72
PER_PAGE = 8
GREEN, RED, YELLOW, CYAN, MAGENTA = (
    (60, 200, 60),
    (40, 40, 230),
    (0, 200, 230),
    (230, 200, 0),
    (230, 0, 230),
)


class CheckSetError(Exception):
    """The check set is missing, incomplete or does not match its sources."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CheckFrame(_Strict):
    id: str = Field(pattern=r"^f[0-9]{3}$")
    clip: str
    size: int = Field(gt=0)
    fingerprint: str
    time: float = Field(ge=0)
    shot: str = ""  # the plan shot it was taken from ("" = an extra frame)


class Frames(_Strict):
    version: Literal[1] = 1
    frames: tuple[CheckFrame, ...]


class Label(_Strict):
    kind: Literal["face", "plate"]
    box: tuple[float, float, float, float]  # x, y, w, h in source pixels


class Labels(_Strict):
    """Every face and plate visible in each frame, readable or not (the size rule decides what
    counts). A frame with nothing to label has an empty list: every frame needs an entry."""

    version: Literal[1] = 1
    blind: bool  # written from the raw frames before any detection output was seen
    note: str = ""
    labels: dict[str, tuple[Label, ...]]


LABELS = "labels-*.json"


def labels_path(store: Path) -> Path | None:
    """The newest stored labels file (labels-01.json, labels-02.json, ...), or None."""
    found = sorted((store / FOLDER).glob(LABELS))
    return found[-1] if found else None


def store_labels(store: Path, frames: Frames, draft: Path) -> Path:
    """Check a draft against the frames and store it as the next version (create-only)."""
    labels = _read(draft, Labels, "labels draft")
    unknown = sorted(set(labels.labels) - {f.id for f in frames.frames})
    if unknown:
        raise CheckSetError(f"labels for frames that do not exist: {', '.join(unknown)}")
    newest = labels_path(store)
    number = int(newest.stem.split("-")[1]) + 1 if newest else 1
    path = store / FOLDER / f"labels-{number:02d}.json"
    write_create_only(path, labels.model_dump_json(indent=2))
    return path


@dataclass(frozen=True)
class Outcome:
    frame: str
    label: Label
    counted: bool  # big enough to be recognisable at output size
    share: float  # share of the label pixelated

    def hidden(self, min_cover: float) -> bool:
        return self.share >= min_cover


def judge(
    label: Label, windows: Sequence[Window], areas: Sequence[Rect], s: PrivacySettings
) -> tuple[bool, float]:
    """(counted, share hidden) of a label, in OUTPUT pixels: counted when the part of it inside
    some output window is identifiable there (need: face height, plate width, at that window's
    scale); the share is the least covered of those parts. Outside every window: never in a
    video, not counted."""
    need = s.need.face_min_px if label.kind == "face" else s.need.plate_min_px
    shares = []
    for window in windows:
        part = window.clip(label.box)
        if (
            part is not None
            and (part[3] if label.kind == "face" else part[2]) * window.scale >= need
        ):
            shares.append(cover(part, areas))
    return bool(shares), min(shares, default=0.0)


def recall(outcomes: Sequence[Outcome], kind: str, min_cover: float) -> tuple[int, int]:
    """(hidden, counted) labels of `kind`."""
    mine = [o for o in outcomes if o.counted and o.label.kind == kind]
    return sum(o.hidden(min_cover) for o in mine), len(mine)


def window_share(areas: Sequence[Rect], window: Window) -> float:
    """Share of the OUTPUT frame of `window` that is pixelated."""
    shifted = [(a - window.x, b - window.y, c - window.x, d - window.y) for a, b, c, d in areas]
    inside = [(max(0, a), max(0, b), min(window.w, c), min(window.h, d))
              for a, b, c, d in shifted]  # fmt: skip
    return pixelated_share([r for r in inside if r[2] > r[0] and r[3] > r[1]], (window.w, window.h))


def pixelated_share(areas: Sequence[Rect], size: tuple[int, int]) -> float:
    """Share of a frame (width, height = size) inside at least one pixelated area."""
    width, height = size
    mask = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in areas:
        mask[y0:y1, x0:x1] = True
    return float(mask.mean())


def false_areas(areas: Sequence[Rect], labels: Sequence[Label]) -> list[Rect]:
    """The pixelated areas that hold the centre of no labelled face or plate (of any size)."""
    centres = [(x + w / 2, y + h / 2) for x, y, w, h in (label.box for label in labels)]
    return [
        (a, b, c, d) for a, b, c, d in areas
        if not any(a <= x < c and b <= y < d for x, y in centres)
    ]  # fmt: skip


GATED = ("all", "plan")  # the recall gate must pass on every frame AND on the plan's own frames


def groups(frames: Frames, without: Sequence[str] = ()) -> dict[str, set[str]]:
    """Frame ids per report group: all, plan (frames of the plan's shots), extra (the rest) and,
    when `without` names frames, plan_without (the plan frames minus those; report only)."""
    every = {f.id for f in frames.frames}
    unknown = sorted(set(without) - every)
    if unknown:
        raise CheckSetError(f"--also-without names frames not in the check set: {unknown}")
    plan = {f.id for f in frames.frames if f.shot}
    found = {"all": every, "plan": plan, "extra": every - plan}
    if without:
        found["plan_without"] = plan - set(without)
    return found


def _read(path: Path, model: type[BaseModel], what: str) -> Any:
    if not path.is_file():
        raise CheckSetError(f"{what} {path} is missing")
    try:
        return model.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        detail = describe_errors(exc) if isinstance(exc, ValidationError) else str(exc)
        raise CheckSetError(f"{what} {path} cannot be read: {detail}") from exc


def load(folder: Path, store: Path) -> tuple[Frames, Labels]:
    frames = _read(folder / "frames.json", Frames, "check frames")
    path = labels_path(store)
    if path is None:
        raise CheckSetError(f"no labels in {store / FOLDER}: store them with 'labels' first")
    labels = _read(path, Labels, "labels")
    missing = [f.id for f in frames.frames if f.id not in labels.labels]
    if missing:
        raise CheckSetError(f"frames without labels: {', '.join(missing)} (label them first)")
    return frames, labels


def check_clip(frame: CheckFrame) -> Path:
    path = Path(frame.clip)
    if not path.is_file():
        raise CheckSetError(f"{frame.id}: {path} is missing (connect the drive)")
    if fingerprint(path, path.stat().st_size) != frame.fingerprint:
        raise CheckSetError(f"{frame.id}: {path} changed since the frame was picked")
    return path


def areas_at(
    detectors: Detectors, frame_at: Callable[[float], np.ndarray[Any, Any]], time: float,
    every: int, s: PrivacySettings, windows: Sequence[Window] | None = None,
    flags: list[Box] | None = None,
) -> list[Rect]:  # fmt: skip
    """The pixelated areas of the frame at `time` as the render makes them: with --every 2 the
    frame itself is not detected and gets its neighbours' areas (held one frame). With
    `windows`, only the region around them is detected and pixelated (nothing else reaches a
    video). `flags` receives the near misses
    the proof would flag on the detected frame(s) (masks.near_misses)."""
    image = frame_at(time)
    width, height = image.shape[1], image.shape[0]
    if windows is None:  # the whole frame at scale 1
        windows = [Window("16:9", 0, 0, width, height, 1.0)]
    box = region(windows)
    if box is None:
        return []
    x0, y0, x1, y1 = box

    def areas(frame: np.ndarray[Any, Any]) -> list[Rect]:
        found = [Box(b.kind, b.x + x0, b.y + y0, b.w, b.h, b.score)
                 for b in detectors.detect(frame[y0:y1, x0:x1])]  # fmt: skip
        result = output_areas(found, s, (width, height), windows)
        if flags is not None:
            flags.extend(near_misses(found, result, s, box, windows))
        return result

    if every == 1:
        return areas(image)
    near = [areas(frame_at(time + d * OUTPUT_FRAME)) for d in (-1, 1)]
    return hold([near[0], None, near[1]], s.blur.hold_frames)[1]  # >= 1 (settings check)


def _rect(area: tuple[float, float, float, float]) -> Rect:
    x, y, w, h = area
    return (math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h))


def check_plan(store: Path, frames: Frames) -> ShotPlan:
    """The newest APPROVED plan that holds the shots of the check frames."""
    wanted = [f for f in frames.frames if f.shot]
    for item in reversed(stored_plans(store / "shot_plans")):
        # superseded plans too (the labels may come from one); a replacement reuses shot ids
        # on the same clips, so each frame's time must also lie inside its shot
        spans = {(s.id, s.clip): (s.start, s.end) for s in item.plan.shots}
        if item.was_approved and all(
            (f.shot, f.clip) in spans
            and spans[(f.shot, f.clip)][0] <= f.time <= spans[(f.shot, f.clip)][1]
            for f in wanted
        ):
            return item.plan
    raise CheckSetError("no APPROVED shot plan holds the shots of the check frames")


@dataclass
class Measured:
    outcomes: list[Outcome]
    areas: dict[str, list[Rect]]
    windows: dict[str, list[Window]]
    seconds_per_frame: float
    flags: dict[str, list[Box]] = field(default_factory=dict)  # near misses per frame


def measure(
    frames: Frames, labels: Labels, detectors: Detectors, tools: Tools, every: int,
    s: PrivacySettings, plan: ShotPlan, max_up_9x16: float,
) -> Measured:  # fmt: skip
    done = Measured([], {}, {}, 0.0)
    spent = 0.0
    for frame in frames.frames:
        clip = check_clip(frame)
        windows = frame_windows(plan, frame.shot, frame.clip, max_up_9x16)

        def frame_at(t: float, c: Path = clip) -> np.ndarray[Any, Any]:
            return grab_frame(c, max(0.0, t), tools)

        start = time.perf_counter()
        flags: list[Box] = []
        found = areas_at(detectors, frame_at, frame.time, every, s, windows, flags)
        done.flags[frame.id] = flags
        spent += time.perf_counter() - start  # includes decoding the frame(s)
        done.areas[frame.id], done.windows[frame.id] = found, windows
        done.outcomes.extend(
            Outcome(frame.id, label, *judge(label, windows, found, s))
            for label in labels.labels[frame.id]
        )
    done.seconds_per_frame = spent / len(frames.frames) if frames.frames else 0.0
    return done


# ------------------------------------------------------------------------------- the sheet


def _zooms(
    image: np.ndarray[Any, Any], items: Sequence[tuple[Label, bool]]
) -> np.ndarray[Any, Any]:
    strip = np.zeros((ZOOM_HEIGHT + 8, TILE[0], 3), np.uint8)
    x = 4
    for label, ok in items:
        bx, by, bw, bh = label.box
        pad = max(bw, bh) * 0.3
        x0, y0 = max(0, int(bx - pad)), max(0, int(by - pad))
        x1, y1 = min(image.shape[1], int(bx + bw + pad)), min(image.shape[0], int(by + bh + pad))
        if x1 <= x0 or y1 <= y0:
            continue
        crop = image[y0:y1, x0:x1]
        w = max(1, round(crop.shape[1] * ZOOM_HEIGHT / crop.shape[0]))
        if x + w > TILE[0] - 4:
            break
        strip[4 : 4 + ZOOM_HEIGHT, x : x + w] = cv2.resize(crop, (w, ZOOM_HEIGHT))
        cv2.rectangle(strip, (x, 4), (x + w - 1, 3 + ZOOM_HEIGHT), GREEN if ok else MAGENTA, 2)
        x += w + 6
    return strip


def tile(
    frame: CheckFrame, image: np.ndarray[Any, Any], outcomes: Sequence[Outcome],
    areas: Sequence[Rect], s: PrivacySettings, windows: Sequence[Window] = (),
) -> np.ndarray[Any, Any]:  # fmt: skip
    scale = TILE[0] / image.shape[1]
    small = cv2.resize(image, TILE, interpolation=cv2.INTER_AREA)
    for w in windows:  # the output windows: white
        cv2.rectangle(small, (int(w.x * scale), int(w.y * scale)),
                      (int((w.x + w.w) * scale) - 1, int((w.y + w.h) * scale) - 1),
                      (255, 255, 255), 1)  # fmt: skip
    for x0, y0, x1, y1 in areas:
        cv2.rectangle(
            small, (int(x0 * scale), int(y0 * scale)), (int(x1 * scale), int(y1 * scale)), CYAN, 1
        )
    for o in outcomes:
        x, y, w, h = (v * scale for v in o.label.box)
        colour = (GREEN if o.label.kind == "face" else RED) if o.counted else YELLOW
        cv2.rectangle(small, (int(x), int(y)), (int(x + w) + 1, int(y + h) + 1), colour, 2)
        if o.counted and not o.hidden(s.check.min_cover):
            centre = (int(x + w / 2), int(y + h / 2))
            cv2.circle(small, centre, int(max(w, h)) + 12, MAGENTA, 3)
            cv2.putText(small, f"MISS {o.share:.0%}", (centre[0] + 14, centre[1] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, MAGENTA, 2, cv2.LINE_AA)  # fmt: skip
    text = f"{frame.id} {Path(frame.clip).stem} {frame.time:.2f}s {frame.shot or 'extra'}"
    cv2.rectangle(small, (0, 0), (TILE[0], 26), (0, 0, 0), -1)
    cv2.putText(
        small, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    zooms = _zooms(
        image, [(o.label, o.hidden(s.check.min_cover) or not o.counted) for o in outcomes]
    )
    return np.vstack([small, zooms])


def pages(tiles: Sequence[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]:
    out = []
    for i in range(0, len(tiles), PER_PAGE):
        chunk = list(tiles[i : i + PER_PAGE])
        while len(chunk) % 2:
            chunk.append(np.zeros_like(chunk[0]))
        out.append(np.vstack([np.hstack(chunk[j : j + 2]) for j in range(0, len(chunk), 2)]))
    return out


# ---------------------------------------------------------------------------------- picking


def pick_times(plan: ShotPlan) -> list[tuple[str, str, float]]:
    """(shot id, clip, time): two frames per shot, at a quarter and three quarters."""
    return [(shot.id, shot.clip, round(shot.start + (shot.end - shot.start) * q, 3))
            for shot in plan.shots for q in (0.25, 0.75)]  # fmt: skip


def in_shot(plan: ShotPlan, clip: str, time: float, margin: float = 2.0) -> bool:
    """True when `time` of `clip` is within `margin` s of a plan shot (already a check frame)."""
    return any(s.clip == clip and s.start - margin <= time <= s.end + margin for s in plan.shots)


def busiest(
    candidates: Sequence[tuple[str, float]], count: int, detectors: Detectors,
    frame_at: Callable[[str, float], np.ndarray[Any, Any]],
) -> list[tuple[str, float]]:  # fmt: skip
    """The `count` candidates with the most people and vehicles (the hard cases)."""

    def busy(item: tuple[str, float]) -> int:
        boxes: list[Box] = detectors.objects(frame_at(*item))
        return len(boxes)

    return sorted(candidates, key=busy, reverse=True)[:count]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vienna_daily.render.checkset")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pick", help="pick the check frames (labels.json is written by hand)")
    p.add_argument("--date", required=True, help="the approved plan's date")
    p.add_argument("--extra", type=int, default=22, help="busy frames from other clips")
    p.add_argument("--seed", type=int, default=7)
    lab = sub.add_parser("labels", help="store a hand-made labels draft (create-only)")
    lab.add_argument("--file", type=Path, required=True)
    m = sub.add_parser("measure", help="recall of faces and readable plates")
    m.add_argument("--every", type=int, choices=(1, 2), help="default: detection.every_nth_frame")
    m.add_argument("--also-without", default="", help="frame ids (f013,f014): also report the "
                   "plan recall without them (report only, not gated)")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        config = load_config()
        paths = build_paths(config, create=False)
        folder = paths.work_dir / FOLDER
        settings = load_privacy_settings()
        if args.command == "labels":
            frames = _read(folder / "frames.json", Frames, "check frames")
            print(f"STORED {store_labels(paths.store_dir, frames, args.file)}")
            return 0
        tools = Tools.find()
        detectors = Detectors(settings.detection)
        if args.command == "pick":
            return _pick(args, paths.store_dir, folder, detectors, tools)
        without = [f for f in args.also_without.split(",") if f]
        every = args.every or settings.detection.every_nth_frame
        return _measure(every, folder, paths.store_dir, settings, detectors, tools, without)
    except (
        ConfigError,
        CheckSetError,
        DetectorError,
        AnalysisError,
        PlanError,
        WindowError,
        ScenesConfigError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _pick(
    args: argparse.Namespace, store: Path, folder: Path, detectors: Detectors, tools: Tools
) -> int:
    if (folder / "frames.json").exists():
        raise CheckSetError(f"{folder / 'frames.json'} exists: the check set is picked once")
    approved = [p for p in stored_plans(store / "shot_plans")
                if p.plan.date == args.date and p.approved]  # fmt: skip
    if not approved:
        raise CheckSetError(f"no APPROVED shot plan for {args.date}")
    plan = approved[-1].plan
    # (path, seconds) of every clip the planner looked at (all of the footage folder)
    clips = [(c.path, c.info.duration) for c in plan.clips if c.info.duration > 3]
    rng = random.Random(args.seed)

    def frame_at(clip: str, t: float) -> np.ndarray[Any, Any]:
        return grab_frame(Path(clip), t, tools)

    if args.extra and not clips:
        raise CheckSetError(f"no clips in the plan of {args.date} for the extra frames")
    # clips may be drawn more than once (there are fewer clips than extra frames); a set so
    # the same moment is never picked twice
    draws = set()
    for _ in range(args.extra * 3):
        clip, seconds = rng.choice(clips)
        draws.add((clip, round(rng.uniform(1, seconds - 1), 1)))
    pool = sorted(d for d in draws if not in_shot(plan, *d))
    extra = busiest(pool, args.extra, detectors, frame_at)
    chosen = [*pick_times(plan), *(("", c, t) for c, t in extra)]
    frames = []
    for i, (shot, clip, t) in enumerate(chosen, 1):
        path = Path(clip)
        size = path.stat().st_size
        print_ = fingerprint(path, size)
        frames.append(
            CheckFrame(id=f"f{i:03d}", clip=clip, size=size, fingerprint=print_, time=t, shot=shot)
        )
        image = frame_at(clip, t)
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        image_path = folder / "frames" / f"f{i:03d}.jpg"
        try:
            written = cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        except cv2.error as exc:
            raise CheckSetError(f"cannot write check frame {image_path}: {exc}") from exc
        if not written:
            raise CheckSetError(f"cannot write check frame {image_path}")
    (folder / "frames.json").write_text(
        Frames(frames=tuple(frames)).model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"PICKED {len(frames)} frames in {folder} (label them blind, then store: 'labels')")
    return 0


def _measure(
    every: int,
    folder: Path,
    store: Path,
    s: PrivacySettings,
    detectors: Detectors,
    tools: Tools,
    without: Sequence[str] = (),
) -> int:
    frames, labels = load(folder, store)
    report_groups = groups(frames, without)
    plan = check_plan(store, frames)
    done = measure(frames, labels, detectors, tools, every, s, plan,
                   load_scenes_settings().crop.max_upscale_9x16)  # fmt: skip
    outcomes, areas = done.outcomes, done.areas
    tiles = []
    shares: dict[str, dict[str, float]] = {}  # frame -> profile -> share of the output
    false: dict[str, dict[str, float]] = {}  # the same, of false_areas
    for frame in frames.frames:
        image = cv2.imread(str(folder / "frames" / f"{frame.id}.jpg"))
        if image is None:
            raise CheckSetError(f"{frame.id}.jpg is missing in {folder / 'frames'}")
        windows = done.windows[frame.id]
        shares[frame.id] = {w.profile: window_share(areas[frame.id], w) for w in windows}
        wrong = false_areas(areas[frame.id], labels.labels[frame.id])
        false[frame.id] = {w.profile: window_share(wrong, w) for w in windows}
        mine = [o for o in outcomes if o.frame == frame.id]
        tiles.append(tile(frame, image, mine, areas[frame.id], s, windows))
    for i, page in enumerate(pages(tiles), 1):
        write_png(folder / f"overview-every{every}-{i:02d}.png", page)
    result: dict[str, Any] = {
        "every_nth_frame": every,
        "versions": versions(),
        "settings": s.model_dump(mode="json"),
        "frames": len(frames.frames),
        "labels": str(labels_path(store)),
        "labelled": "blind" if labels.blind else "NOT blind",
        "label_note": labels.note,
        "min_cover": s.check.min_cover,
        "need_output_px": s.need.model_dump(mode="json"),
        "plan": plan.date,
        "seconds_per_frame": done.seconds_per_frame,
    }
    print(f"detection: {done.seconds_per_frame:.2f} s per frame (with decoding)")
    ok = True
    for name, ids in report_groups.items():
        gated = name in GATED
        part: dict[str, Any] = {"frames": len(ids), "gated": gated, "pixelated": {}}
        for profile in ("16:9", "9:16"):
            cost = [shares[i][profile] for i in sorted(ids) if profile in shares[i]]
            wrong_cost = [false[i][profile] for i in sorted(ids) if profile in false[i]]
            part["pixelated"][profile] = {
                "frames": len(cost),
                "false_mean": sum(wrong_cost) / len(cost) if cost else math.nan,
                "mean": sum(cost) / len(cost) if cost else math.nan,
                "max": max(cost, default=math.nan),
            }
        if name == "plan_without":
            part["without"] = sorted(without)
        for kind in ("face", "plate"):
            mine = [o for o in outcomes if o.frame in ids]
            hidden, total = recall(mine, kind, s.check.min_cover)
            share = hidden / total if total else math.nan
            floor = s.check.min_recall_face if kind == "face" else s.check.min_recall_plate
            passed = total > 0 and share >= floor
            if gated:
                ok = ok and passed
            part[kind] = {"hidden": hidden, "counted": total, "recall": share, "passed": passed}
            verdict = ("PASS" if passed else "FAIL") if gated else "report only"
            shown = f"{share:.1%}" if total else "n/a"
            print(f"{name} {kind}: {hidden}/{total} hidden = {shown} ({verdict})")
        result[name] = part
        for profile, c in part["pixelated"].items():
            print(f"{name} pixelated {profile}: mean {c['mean']:.1%}, max {c['max']:.1%}, on no "
                  f"label {c['false_mean']:.1%} of the output ({c['frames']} frames)")  # fmt: skip
    result["misses"] = [
        {"frame": o.frame, "kind": o.label.kind, "box": o.label.box, "share": o.share,
         "flagged": any(
             (o.label.kind == "plate") == (b.kind in PLATE_LIKE) and
             cover(o.label.box, [_rect(near_target(b, s))]) >= 0.5
             for b in done.flags.get(o.frame, []))}
        for o in outcomes
        if o.counted and not o.hidden(s.check.min_cover)
    ]  # fmt: skip
    result["near_misses_flagged"] = {f: len(b) for f, b in done.flags.items() if b}
    (folder / f"result-every{every}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    for miss in result["misses"]:
        print(f"MISS {miss['frame']} {miss['kind']} {miss['box']} covered {miss['share']:.0%}, "
              f"flagged as a near miss: {'YES' if miss['flagged'] else 'no'}")  # fmt: skip
    print(
        f"near misses flagged: {sum(result['near_misses_flagged'].values())} on "
        f"{len(result['near_misses_flagged'])} of {len(frames.frames)} check frames"
    )
    print(f"{'PASS' if ok else 'FAIL'}: labelled {result['labelled']}, min_cover "
          f"{s.check.min_cover}; overview sheets in {folder}")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
