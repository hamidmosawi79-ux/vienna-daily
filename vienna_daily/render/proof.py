"""The lead's proof sheet of an approved shot plan (Stage 7b): the compensating control for the
known face limit (docs/MODELS.md). No render is accepted before the lead has looked at it.

  python -m vienna_daily.render.proof --plan shot-plan-<date>-NN.json [--shots s001,s004]

--shots proves only those shots, into <plan stem>-sample: to look at a changed rule. It never
counts as the plan's proof (the render reads <plan stem> only) and leaves that one as it is.

Every shot is detected as the render detects it (the source, every `every_nth_frame` output
frame, only inside the output windows). The sheet shows the windows, the pixelated areas
(one colour per kind: face, head, found plate, plate zone) and the flagged near misses; a
legend below every page says which colour is which (`LEGEND`):

- a summary page first: the flagged near misses per shot, most first;
- 3 sample frames per shot: its first, middle and last detected frame;
- one tile per FLAGGED NEAR MISS per shot, at the detected frame where it is largest: a face,
  person or plate large enough to be identifiable but at most `accept.flag_band` below the
  score it needs (render/masks.judge_boxes), and not covered. Never pixelated. Near boxes of
  one frame that lie mostly inside each other (`proof.group_overlap`: the detector's passes
  on tiles and scales are never merged) are ONE near miss, drawn with all its boxes. The same
  one in later frames (box overlap `proof.track_iou`, or its centre within `proof.track_reach`
  box widths; at most `proof.track_gap` detected frames later) is the same flag, not a new
  tile. A near miss is shown only when seen in at least `proof.min_seen` detected frames
  (most weak face flags last one frame: texture, not people). Grouping, tracking and that
  rule change only what the sheet shows: near boxes are never pixelated, so the masks are
  the same either way.

Each shot's tiles name the clip and time range for `scenes --reject-range CLIP START END`.
Written to <work_dir>/privacy_proof/<plan stem>/proof-NN.png (more digits past 99 sheets;
tile pages are spooled in .pages while detecting) and proof.json (nothing in git),
with the masks the render reuses (render/privacy_masks.py: masks/<shot id>.json), so the
render pixelates exactly what the sheet shows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vienna_daily.contracts import ShotPlan
from vienna_daily.contracts.scenes import Shot
from vienna_daily.core import ConfigError, build_paths, load_config
from vienna_daily.ingest.settings import load_ingest_settings
from vienna_daily.render.detectors import Box, DetectorError, Detectors, versions
from vienna_daily.render.inputs import RenderInputError, approved_plan, check_sources
from vienna_daily.render.masks import (
    AreaKind,
    Rect,
    found_small,
    near_misses,
    near_px,
    output_labelled_areas,
    refused,
)
from vienna_daily.render.privacy_masks import FOLDER as MASKS
from vienna_daily.render.privacy_masks import (
    PROOF_FOLDER,
    MaskError,
    ffmpeg_build,
    mask_key,
    proof_folder,
    shot_masks,
    write_all,
)
from vienna_daily.render.privacy_settings import PrivacySettings, load_privacy_settings
from vienna_daily.render.windows import Window, WindowError, region, shot_windows
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.sheet import write_png

FOLDER = PROOF_FOLDER
OUTPUT_FPS = 30000 / 1001  # 29.97 fps output
OUTPUT_RATE = "30000/1001"  # the same, exact, for ffmpeg
TILE = (640, 360)
COLUMNS, ROWS = 4, 3
TIMEOUT = 1800.0  # seconds for one shot (a hung ffmpeg is killed)
WHITE, MAGENTA = (255, 255, 255), (255, 0, 255)  # BGR
# what made each pixelated area: its colour and its name in the legend (lead 2026-12-18: one
# colour for every kind could not be read)
AREA_COLOURS: dict[AreaKind, tuple[tuple[int, int, int], str]] = {
    "face": ((0, 255, 0), "blurred face"),
    "head": ((0, 255, 255), "blurred head of a person"),
    "plate": ((255, 255, 0), "blurred plate (found)"),
    "plate_zone": ((0, 140, 255), "blurred plate zone (car, plate not found)"),
}
LEGEND = [
    *AREA_COLOURS.values(),
    (MAGENTA, "flagged: check it (thick)"),
    (WHITE, "edge of the video (16:9 / 9:16 crop)"),
]
LEGEND_H = 40  # px below every page

# (shot, output region x0 y0 x1 y1, every) -> (seconds from the shot start, region frame) of
# every `every`th frame of the output grid (OUTPUT_FPS): the proof and the render read the
# SAME frames, so the proof's masks fit the render's frames 0, every, 2 * every ...
Frames = Callable[
    [Shot, tuple[int, int, int, int], int], Iterator[tuple[float, np.ndarray[Any, Any]]]
]


# (seconds, frame, areas with what made them, people)
Kept = tuple[float, np.ndarray[Any, Any], list[tuple[AreaKind, Rect]], list[Box]]


class ProofError(Exception):
    """A shot's frames cannot be read."""


flagged = near_misses  # the proof's flag rule (render/masks.py)


def iou(a: Box, b: Box) -> float:
    w = min(a.x1, b.x1) - max(a.x, b.x)
    h = min(a.y1, b.y1) - max(a.y, b.y)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a.w * a.h + b.w * b.h - inter)


@dataclass(eq=False)  # compared by identity (the tile is an array)
class Track:
    """One flagged near miss in one shot: where it was last seen and its best tile."""

    last: Box
    seen: int  # detected frame index
    head_px: float  # largest size in the output so far (masks.near_px)
    at: float  # source seconds of that frame
    tile: np.ndarray[Any, Any] | None = None
    seen_at: list[float] = field(default_factory=list)  # source seconds of every sighting
    sure: bool = False  # FOUND at least once (masks.found_small), not only doubtful
    caption: str = ""  # the tile's caption, NUMBER where its number goes


WHAT = {"near_face": "NEAR FACE", "near_person": "NEAR PERSON",
        "near_plate": "NEAR PLATE"}  # fmt: skip


SIZE_RATIO = 2.0  # a distance match needs widths within this factor (same kind, like size)


def distance(a: Box, b: Box) -> float:
    """Centre distance in box widths (the NARROWER of the two: a wide box must not reach a
    stranger's small face far away): small boxes that jitter by a few pixels stay close,
    though their overlap falls below any IoU threshold."""
    dx = (a.x + a.w / 2) - (b.x + b.w / 2)
    dy = (a.y + a.h / 2) - (b.y + b.h / 2)
    return math.hypot(dx, dy) / max(min(a.w, b.w), 1e-9)


def alike(a: Box, b: Box) -> bool:
    """Same kind and a similar size: the only pairs a distance match may join."""
    small, large = sorted((a.w, b.w))
    return a.kind == b.kind and large <= SIZE_RATIO * max(small, 1e-9)


def same_class(a: Box, b: Box) -> bool:
    """Both plates, or both faces / people: a plate inside a larger box is its own flag."""
    return (a.kind == "near_plate") == (b.kind == "near_plate")


def follow(tracks: list[Track], people: Sequence[Box], index: int, s: PrivacySettings
           ) -> list[Track]:  # fmt: skip
    """The track of each flagged person of detected frame `index` (a new one when no recent
    track is close enough: overlap `track_iou`, or, for the same kind and a similar size,
    centres within `track_reach` widths of the narrower box). Pairs are matched best first:
    any overlap match before any distance match (a 0.31 IoU pair beats a centre-exact one),
    then by nearness; each track takes at most one person per frame."""
    pairs = sorted(
        ((-iou(p, t.last), distance(p, t.last), i, j) for i, p in enumerate(people)
         for j, t in enumerate(tracks)
         if index - t.seen <= s.proof.track_gap and same_class(p, t.last)),
    )  # fmt: skip
    chosen: dict[int, Track] = {}
    taken: set[int] = set()
    for negative_overlap, near, i, j in pairs:
        close = -negative_overlap >= s.proof.track_iou or (
            near <= s.proof.track_reach and alike(people[i], tracks[j].last)
        )
        if close and i not in chosen and j not in taken:
            chosen[i] = tracks[j]
            taken.add(j)
    result = []
    for i, p in enumerate(people):
        track = chosen.get(i)
        if track is None:
            track = Track(p, index, 0.0, 0.0)
            tracks.append(track)
        track.last, track.seen = p, index
        result.append(track)
    return result


def inside_share(a: Box, b: Box) -> float:
    """The share of the smaller of two boxes that lies inside the other (0..1)."""
    w = min(a.x1, b.x1) - max(a.x, b.x)
    h = min(a.y1, b.y1) - max(a.y, b.y)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(min(a.w * a.h, b.w * b.h), 1e-9)


def group(people: Sequence[Box], s: PrivacySettings) -> list[list[Box]]:
    """The near misses of one frame: a box that lies at least `proof.group_overlap` inside a
    group's FIRST (largest) box joins it (a face inside its person, the same face from two
    tile passes). Largest boxes first. Only the first box counts, so a queue of overlapping
    people never chains into one group (and one huge union box)."""
    groups: list[list[Box]] = []
    for b in sorted(people, key=lambda p: p.w * p.h, reverse=True):
        joins = (
            g
            for g in groups
            if same_class(b, g[0]) and inside_share(b, g[0]) >= s.proof.group_overlap
        )
        home = next(joins, None)
        if home is None:
            groups.append([b])
        else:
            home.append(b)
    return groups


def union(boxes: Sequence[Box], s: PrivacySettings, scale: float) -> Box:
    """One box around a group, with the kind and score of its most readable member (the
    largest)."""
    best = max(boxes, key=lambda b: near_px(b, s, scale))
    x0, y0 = min(b.x for b in boxes), min(b.y for b in boxes)
    x1, y1 = max(b.x1 for b in boxes), max(b.y1 for b in boxes)
    return Box(best.kind, x0, y0, x1 - x0, y1 - y0, best.score)


@dataclass
class ShotProof:
    shot: str
    clip: str
    start: float
    end: float
    detected: int = 0
    flagged_frames: list[float] = field(default_factory=list)  # source seconds
    people: list[Track] = field(default_factory=list)  # one per flagged person
    hidden: int = 0  # near misses seen in fewer than proof.min_seen detected frames
    hidden_found: list[float] = field(default_factory=list)  # ... of them the faces and heads
    # FOUND yet not fully covered: the source second where each is largest
    refused: int = 0  # boxes found and large enough, but refused (masks.refused): counted only
    seconds: float = 0.0  # the time its detection took
    boxes: list[list[Box]] = field(default_factory=list)  # per detected frame (the masks)
    areas: list[list[Rect]] = field(default_factory=list)
    tiles: list[np.ndarray[Any, Any]] = field(default_factory=list)


def _tile(
    image: np.ndarray[Any, Any], origin: tuple[int, int], windows: Sequence[Window],
    areas: Sequence[tuple[AreaKind, Rect]], people: Sequence[Box], text: str,
) -> np.ndarray[Any, Any]:  # fmt: skip
    """The output region, scaled to TILE (letterboxed), with the boxes drawn in the colours
    of `LEGEND`."""
    ox, oy = origin
    h, w = image.shape[:2]
    scale = min(TILE[0] / w, TILE[1] / h)
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)  # fmt: skip
    canvas = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small

    def rect(x0: float, y0: float, x1: float, y1: float, colour: tuple[int, int, int]) -> None:
        p0 = (int((x0 - ox) * scale), int((y0 - oy) * scale))
        p1 = (int((x1 - ox) * scale), int((y1 - oy) * scale))
        cv2.rectangle(canvas, p0, p1, colour, 1 if colour != MAGENTA else 2)

    for win in windows:
        rect(win.x, win.y, win.x + win.w - 1, win.y + win.h - 1, WHITE)
    for kind, (x0, y0, x1, y1) in areas:
        rect(x0, y0, x1, y1, AREA_COLOURS[kind][0])
    for p in people:
        rect(p.x, p.y, p.x1, p.y1, MAGENTA)
    caption(canvas, text)
    return canvas


def caption(canvas: np.ndarray[Any, Any], text: str) -> None:
    """(Re)write a tile's caption bar in place."""
    cv2.rectangle(canvas, (0, TILE[1] - 22), (TILE[0], TILE[1]), (0, 0, 0), -1)
    cv2.putText(canvas, text, (4, TILE[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
                cv2.LINE_AA)  # fmt: skip


NUMBER = "\x00"  # where a near miss's number goes once the shown ones are known


def prove_shot(
    shot: Shot, windows: Sequence[Window], frames: Frames, detectors: Detectors,
    s: PrivacySettings, size: tuple[int, int],
) -> ShotProof:  # fmt: skip
    """Detect one shot; keep tiles of its first, middle and last frame and one per flagged
    person (its frame with the largest head area)."""
    box = region(windows)
    proof = ShotProof(shot.id, shot.clip, shot.start, shot.end)
    if box is None:
        return proof
    x0, y0 = box[0], box[1]
    scale = max(w.scale for w in windows)
    every = s.detection.every_nth_frame
    first: Kept | None = None
    middle: Kept | None = None
    last: Kept | None = None
    tracks: list[Track] = []  # every near miss; proof.people keeps those seen often enough
    expected = math.ceil(round((shot.end - shot.start) * OUTPUT_FPS) / every)
    middle_index = expected // 2
    name = Path(shot.clip).name
    for t, image in frames(shot, box, every):
        found = [Box(b.kind, b.x + x0, b.y + y0, b.w, b.h, b.score)
                 for b in detectors.detect(image)]  # fmt: skip
        labelled = output_labelled_areas(found, s, size, windows)
        areas = [r for _, r in labelled]
        people = flagged(found, areas, s, box, windows)
        proof.boxes.append(found)
        proof.areas.append(areas)
        proof.detected += 1
        proof.refused += refused(found, areas, s, windows)
        at = shot.start + t
        sure = {(b.x, b.y, b.w, b.h) for b in found_small(found, s, windows)}
        groups = group(people, s)
        merged = [union(g, s, scale) for g in groups]
        for members, one, track in zip(
            groups, merged, follow(tracks, merged, proof.detected, s), strict=True
        ):
            track.seen_at.append(round(at, 3))
            track.sure = track.sure or any((b.x, b.y, b.w, b.h) in sure for b in members)
            face = max(near_px(b, s, scale) for b in members)  # not the union's size
            if face > track.head_px:  # this near miss's best frame so far: its tile
                size_of = {"near_plate": "plate", "near_person": "head"}.get(one.kind, "face")
                track.caption = (f"{shot.id} {name} {at:.2f}s {WHAT[one.kind]} {NUMBER} score "
                                 f"{one.score:.2f} {size_of} {face:.0f}px")  # fmt: skip
                track.head_px, track.at = face, at
                track.tile = _tile(image, (x0, y0), windows, labelled, members, track.caption)
        last = (at, image, labelled, people)  # only three frames are kept per shot
        first = first or last
        if proof.detected - 1 == middle_index:
            middle = last
    if first is None or last is None:
        raise ProofError(f"shot {shot.id}: no frame could be read from {shot.clip}")
    if proof.detected != expected:  # the render's masks need exactly these frames (privacy_masks)
        raise ProofError(f"shot {shot.id}: {proof.detected} frames were read from {shot.clip}, "
                         f"the shot needs {expected}")  # fmt: skip
    reject = f"reject: {shot.id} {name} {shot.start:.0f} {shot.end:.0f}"
    for label, pick in (("start", first), ("middle", middle or last), ("end", last)):
        at, image, kept, people = pick
        text = f"{reject}  {label} {at:.2f}s"
        proof.tiles.append(_tile(image, (x0, y0), windows, kept, people, text))
    # only near misses seen in enough detected frames are shown (one-frame flags are texture);
    # the others are counted, never dropped silently (summary page, proof.json)
    proof.people = [t for t in tracks if len(t.seen_at) >= s.proof.min_seen]
    proof.hidden = len(tracks) - len(proof.people)
    proof.hidden_found = [round(t.at, 3) for t in tracks
                          if t.sure and len(t.seen_at) < s.proof.min_seen]  # fmt: skip
    proof.flagged_frames = sorted({at for t in proof.people for at in t.seen_at})
    for n, track in enumerate(proof.people, 1):  # numbered as shown: 1, 2, 3 ...
        if track.tile is not None:
            caption(track.tile, track.caption.replace(NUMBER, str(n)))
            proof.tiles.append(track.tile)
    return proof


def stream(tools: Tools) -> Frames:
    """Frames of a shot's output region from its SOURCE: every `every`th frame of the output
    grid (the fps filter first, then the pick: the same frames for every `every`), streamed."""

    def frames(
        shot: Shot, box: tuple[int, int, int, int], every: int
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        size = w * h * 3
        pick = rf",select=not(mod(n\,{every}))" if every > 1 else ""
        with tempfile.TemporaryFile() as errors:
            process = tools.popen(
                [tools.ffmpeg, "-v", "error", "-nostdin", "-ss", f"{shot.start:.3f}",
                 "-t", f"{shot.end - shot.start:.3f}", "-i", shot.clip, "-map", "0:v:0", "-an",
                 "-vf", f"fps={OUTPUT_RATE}{pick},format=bgr24,crop={w}:{h}:{x0}:{y0}",
                 "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                stdout=subprocess.PIPE, stderr=errors,
            )  # fmt: skip
            timed_out = threading.Event()

            def stop() -> None:  # a hung ffmpeg is stopped after TIMEOUT
                timed_out.set()
                process.kill()

            timer = threading.Timer(TIMEOUT, stop)
            timer.daemon = True
            timer.start()
            try:
                i = 0
                while len(data := process.stdout.read(size)) == size:
                    yield i * every / OUTPUT_FPS, np.frombuffer(data, np.uint8).reshape(h, w, 3)
                    i += 1
                code = process.wait()
                if code != 0 or timed_out.is_set():
                    errors.seek(0)
                    tail = errors.read()[-300:].decode("utf-8", "replace").strip()
                    raise ProofError(
                        f"shot {shot.id}: ffmpeg stopped (exit {code}) after {i} frames of "
                        f"{shot.clip}: {tail or 'killed after the timeout'}"
                    )
            finally:
                timer.cancel()
                if process.poll() is None:  # stopped early: by an error or the consumer
                    process.kill()
                    process.wait()

    return frames


SPOOL = ".pages"  # tile pages written while detecting, numbered after the summary at the end


class PageSpool:
    """Tile pages written to disk as soon as COLUMNS x ROWS tiles are ready, so memory holds
    at most one shot's tiles and one page, never the whole proof (a 30-shot plan with
    thousands of near misses ran out of memory building every page at once)."""

    def __init__(self, folder: Path) -> None:
        if folder.exists():
            shutil.rmtree(folder)  # pages of an earlier run that stopped: rebuildable work data
        folder.mkdir(parents=True)
        self.folder = folder
        self.files: list[Path] = []
        self._tiles: list[np.ndarray[Any, Any]] = []

    def add(self, tiles: Sequence[np.ndarray[Any, Any]]) -> None:
        for tile in tiles:
            self._tiles.append(tile)
            if len(self._tiles) == COLUMNS * ROWS:
                self._write()

    def close(self) -> list[Path]:
        """Write the last, partly filled page; the page files in order."""
        if self._tiles:
            self._write()
        return self.files

    def _write(self) -> None:
        (page,) = pages(self._tiles)
        path = self.folder / f"page-{len(self.files) + 1:05d}.png"
        write_png(path, page)
        self.files.append(path)
        self._tiles = []


SAVED = ".shots"  # finished shots of a run that is not complete yet, one file per shot


def _code_sha256() -> str:
    digest = hashlib.sha256()
    for name in ("proof.py", "detectors.py", "masks.py", "windows.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


# The code that shapes a shot's proof, hashed once at import: the code that RUNS, also when a
# file changes on the disk during a long run.
CODE_SHA256 = _code_sha256()


def saved_key(key: dict[str, Any], s: PrivacySettings, shot: Shot) -> str:
    """Everything a finished shot depends on: the mask key (plan file, models, mask settings,
    frame grid, ffmpeg), all privacy settings (the proof's own too), the shot and the code."""
    parts = {"mask_key": key, "settings": s.model_dump(mode="json"),
             "shot": shot.model_dump(mode="json"), "code": CODE_SHA256}  # fmt: skip
    return json.dumps(parts, sort_keys=True)


def save_shot(path: Path, key: str, p: ShotProof) -> None:
    """Keep a finished shot, so a run that stops (a crash, a power cut) goes on after it. The
    file is complete and on the disk before it gets its name."""
    data = {
        "key": key, "detected": p.detected, "flagged_frames": p.flagged_frames,
        "hidden": p.hidden, "hidden_found": p.hidden_found, "refused": p.refused,
        "seconds": p.seconds, "areas": p.areas, "tiles": len(p.tiles),
        "boxes": [[_box_row(b) for b in frame] for frame in p.boxes],
        "people": [{"last": _box_row(t.last), "seen": t.seen, "head_px": t.head_px, "at": t.at,
                    "seen_at": t.seen_at, "caption": t.caption} for t in p.people],
    }  # fmt: skip
    tiles: dict[str, Any] = {
        f"tile{i}": tile for i, tile in enumerate(p.tiles)
    }  # one by one: no second copy
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, data=np.array(json.dumps(data)), **tiles)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def load_shot(path: Path, key: str, shot: Shot) -> ShotProof | None:
    """The finished shot of an earlier run; None (detect it again) when there is none, it is
    damaged, or anything it depends on changed."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            data = json.loads(str(saved["data"]))
            if data["key"] != key:
                return None
            return ShotProof(
                shot.id, shot.clip, shot.start, shot.end,
                detected=data["detected"], flagged_frames=data["flagged_frames"],
                people=[Track(Box(*t["last"]), t["seen"], t["head_px"], t["at"],
                              seen_at=t["seen_at"], caption=t["caption"])
                        for t in data["people"]],
                hidden=data["hidden"], hidden_found=data["hidden_found"],
                refused=data["refused"],
                seconds=data["seconds"],
                boxes=[[Box(*b) for b in frame] for frame in data["boxes"]],
                areas=[[(a[0], a[1], a[2], a[3]) for a in frame] for frame in data["areas"]],
                tiles=[saved[f"tile{i}"] for i in range(data["tiles"])],
            )  # fmt: skip
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile, zlib.error):
        return None


def _box_row(b: Box) -> tuple[str, float, float, float, float, float]:
    return (b.kind, b.x, b.y, b.w, b.h, b.score)


def legend(width: int) -> np.ndarray[Any, Any]:
    """The strip below every page: each colour of the sheet and what it means."""
    strip = np.zeros((LEGEND_H, width, 3), np.uint8)
    x = 12
    for colour, text in LEGEND:
        cv2.rectangle(strip, (x, 12), (x + 26, 28), colour, 2 if colour == MAGENTA else 1)
        cv2.putText(strip, text, (x + 34, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                    cv2.LINE_AA)  # fmt: skip
        x += 34 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 28
    return strip


def pages(tiles: Sequence[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]:
    out = []
    per = COLUMNS * ROWS
    for i in range(0, len(tiles), per):
        chunk = list(tiles[i : i + per])
        chunk += [np.zeros_like(chunk[0])] * (per - len(chunk))
        grid = np.vstack([np.hstack(chunk[r * COLUMNS : (r + 1) * COLUMNS]) for r in range(ROWS)])
        out.append(np.vstack([grid, legend(grid.shape[1])]))
    return out


def summary_lines(shots: Sequence[ShotProof]) -> list[str]:
    """The summary page's text: flagged near misses per shot, most first, then the totals."""
    ranked = sorted((p for p in shots if p.people), key=lambda p: (-len(p.people), p.shot))
    lines = [f"{p.shot}  {Path(p.clip).name}  {p.start:.0f}-{p.end:.0f}s  "
             f"{len(p.people)} near miss(es), {len(p.flagged_frames)} frames"
             for p in ranked]  # fmt: skip
    clear = len(shots) - len(ranked)
    lines.append(f"{clear} of {len(shots)} shots: no near miss")
    lines.append(f"{sum(p.hidden for p in shots)} short near miss(es) NOT shown "
                 "(seen in < proof.min_seen frames; per shot in proof.json)")  # fmt: skip
    lines.append(f"{sum(len(p.hidden_found) for p in shots)} of these are faces or heads FOUND but "
                 "not fully covered (times in proof.json)")  # fmt: skip
    lines.append("Near miss: a face, person or plate large enough to be identifiable, found just")
    lines.append("below the score it needs, or a smaller face or head that was found but is not")
    lines.append("fully covered: check it.")
    lines.append(f"NOT flagged: {sum(p.refused for p in shots)} boxes over all frames, found and "
                 "large enough but refused")  # fmt: skip
    lines.append("(score, shape, or a plate on no vehicle; per shot in proof.json), what is")
    lines.append("smaller, and what was not found at all. Where a head is, is estimated from the")
    lines.append("person: one that sticks out of its blur is not flagged. Look at the frames too.")
    return lines


def summary_pages(shots: Sequence[ShotProof], title: str = "PROOF") -> list[np.ndarray[Any, Any]]:
    """The first page(s): `summary_lines` in two columns."""
    width, height = COLUMNS * TILE[0], ROWS * TILE[1]
    line, top = 30, 70
    per_column = (height - top) // line
    ranked = [p for p in shots if p.people]
    lines = summary_lines(shots)
    out = []
    for start in range(0, len(lines), 2 * per_column):
        page = np.zeros((height, width, 3), np.uint8)
        heading = (
            f"{title} SUMMARY: {sum(len(p.people) for p in shots)} flagged near misses in "
            f"{len(ranked)} shots"
        )
        cv2.putText(page, heading, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2,
                    cv2.LINE_AA)  # fmt: skip
        for i, text in enumerate(lines[start : start + 2 * per_column]):
            x = 20 + (i // per_column) * (width // 2)
            y = top + (i % per_column) * line + 20
            cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1,
                        cv2.LINE_AA)  # fmt: skip
        out.append(np.vstack([page, legend(width)]))
    return out


def prove(
    plan: ShotPlan, key: dict[str, Any], frames: Frames, detectors: Detectors,
    s: PrivacySettings, folder: Path, title: str = "PROOF",
) -> dict[str, Any]:  # fmt: skip
    """Detect every shot, write the sheets, the masks and proof.json; returns the summary.
    Each finished shot is kept in SAVED until all of that is written: a run that stopped is
    started again with the same command and detects only the shots that are missing."""
    sizes = {c.path: (c.upright_width, c.upright_height) for c in plan.clips}
    shots: list[ShotProof] = []
    spool = PageSpool(folder / SPOOL)
    try:
        for shot in plan.shots:
            saved, shot_key = folder / SAVED / f"{shot.id}.npz", saved_key(key, s, shot)
            earlier = load_shot(saved, shot_key, shot)
            if earlier is None:
                started = time.perf_counter()
                done = prove_shot(shot, shot_windows(plan, shot.id), frames, detectors, s,
                                  sizes[shot.clip])  # fmt: skip
                done.seconds = time.perf_counter() - started
                save_shot(saved, shot_key, done)
            else:
                done = earlier
            spool.add(done.tiles)  # on disk now: drop the shot's images from memory
            done.tiles = []
            for track in done.people:
                track.tile = None
            shots.append(done)
            print(f"{shot.id}: {done.detected} frames, {len(done.people)} near misses "
                  f"({len(done.flagged_frames)} frames), {done.hidden} short ones not shown"
                  f"{'' if earlier is None else ' (kept from the stopped run)'}",
                  flush=True)  # fmt: skip
        tile_pages = spool.close()
    except BaseException:  # Ctrl+C too: a stopped run's pages never sit beside the old sheets
        shutil.rmtree(spool.folder, ignore_errors=True)
        raise
    seconds = sum(p.seconds for p in shots)
    # The old run goes in this order: its masks (and write_all's leftovers) and proof.json
    # first, then its sheets. A stop in between leaves no masks: the render refuses, never
    # uses masks beside sheets that do not show them (e.g. a sheet locked by a viewer).
    for name in (MASKS, f"{MASKS}-new", f"{MASKS}-old"):
        if (folder / name).exists():
            shutil.rmtree(folder / name)
    (folder / "proof.json").unlink(missing_ok=True)
    for old in folder.glob("proof-*.png"):
        old.unlink()  # a re-run replaces the sheets (rebuildable work data)
    first_pages = summary_pages(shots, title)
    count = len(first_pages) + len(tile_pages)
    width = max(2, len(str(count)))  # 850 sheets: proof-001 ... proof-850, in order by name
    for i, page in enumerate(first_pages, 1):
        write_png(folder / f"proof-{i:0{width}d}.png", page)
    for i, path in enumerate(tile_pages, len(first_pages) + 1):
        path.replace(folder / f"proof-{i:0{width}d}.png")
    shutil.rmtree(folder / SPOOL)
    detected = sum(p.detected for p in shots)
    summary: dict[str, Any] = {
        "plan": plan.date,
        "versions": versions(),
        "settings": s.model_dump(mode="json"),
        "every_nth_frame": s.detection.every_nth_frame,
        "mask_key": key,
        "frames_detected": detected,
        "seconds_per_frame": seconds / detected if detected else 0.0,
        "sheets": count,
        "near_misses": sum(len(p.people) for p in shots),
        "flagged_frames": sum(len(p.flagged_frames) for p in shots),
        "near_misses_not_shown": sum(p.hidden for p in shots),  # seen < proof.min_seen frames
        "shots": [{"shot": p.shot, "clip": p.clip, "start": p.start, "end": p.end,
                   "detected": p.detected, "flagged_frames": p.flagged_frames,
                   "near_misses_not_shown": p.hidden, "found_not_shown": p.hidden_found,
                   "refused_boxes": p.refused,
                   "near_misses": [{"at": round(k.at, 3), "face_px": round(k.head_px, 1),
                                    "kind": k.last.kind, "last_score": round(k.last.score, 3)}
                                      for k in p.people]} for p in shots],
    }  # fmt: skip
    (folder / "proof.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_all(folder / MASKS, (shot_masks(key, shot, p.boxes, p.areas)
                               for shot, p in zip(plan.shots, shots, strict=True)))  # fmt: skip
    shutil.rmtree(folder / SAVED, ignore_errors=True)  # complete: nothing to go on with
    return summary  # masks last: they exist only beside the sheets that show them


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vienna_daily.render.proof")
    parser.add_argument("--plan", required=True, help="an APPROVED shot plan file name")
    parser.add_argument("--shots", help="only these shot ids (s001,s004), into a "
                        "separate sample folder the render never uses")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        paths = build_paths(load_config(), create=False)
        item = approved_plan(paths.store_dir / "shot_plans", args.plan)
        check_sources(item.plan, Path(load_ingest_settings().source))
        settings = load_privacy_settings()
        folder = proof_folder(paths.work_dir, item.path)
        plan, only = item.plan, {i for i in (args.shots or "").split(",") if i}
        if args.shots is not None and not only:
            raise ProofError("--shots names no shot")
        if only:
            unknown = sorted(only - {shot.id for shot in plan.shots})
            if unknown:
                raise ProofError(f"--shots: not in the plan: {', '.join(unknown)}")
            plan = plan.model_copy(update={"shots": tuple(x for x in plan.shots if x.id in only)})
            folder = folder.with_name(folder.name + "-sample")
        tools = Tools.find()
        key = mask_key(item.sha256, settings, ffmpeg_build(tools))
        summary = prove(plan, key, stream(tools), Detectors(settings.detection), settings,
                        folder, "SAMPLE (not the proof)" if only else "PROOF")  # fmt: skip
    except (ConfigError, RenderInputError, DetectorError, AnalysisError, WindowError,
            ProofError, MaskError, OSError) as exc:  # fmt: skip
        print(f"error: {exc}", file=sys.stderr)
        return 1
    note = "a SAMPLE, not the proof" if only else "review them before any render is accepted"
    print(f"PROOF: {summary['frames_detected']} frames, {summary['near_misses']} flagged near "
          f"misses ({summary['flagged_frames']} frames), "
          f"{summary['seconds_per_frame']:.2f} s per frame; {summary['sheets']} sheets in "
          f"{folder} - {note}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
