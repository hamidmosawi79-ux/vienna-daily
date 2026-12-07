"""The lead's proof sheet of an approved shot plan (Stage 7b): the compensating control for the
known face limit (docs/MODELS.md). No render is accepted before the lead has looked at it.

  python -m vienna_daily.render.proof --plan shot-plan-<date>-NN.json

Every shot is detected as the render detects it (the source, every `every_nth_frame` output
frame, only inside the output windows). The sheet shows, with the windows (white), the
pixelated areas (cyan) and the flagged people (magenta):

- 3 frames per shot: its first, middle and last detected frame;
- EVERY detected frame where a person was found whose head area is not pixelated (the person
  is at least `proof.min_person_px` tall in the output, and less than `proof.min_head_cover`
  of the head area is covered): a face there may be visible.

Each shot's tiles name the clip and time range for `scenes --reject-range CLIP START END`.
Written to <work_dir>/privacy_proof/<plan stem>/proof-NN.png and proof.json (nothing in git).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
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
from vienna_daily.render.masks import Rect, cover, output_areas
from vienna_daily.render.privacy_settings import PrivacySettings, load_privacy_settings
from vienna_daily.render.windows import Window, WindowError, region, shot_windows
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.sheet import write_png

FOLDER = "privacy_proof"
OUTPUT_FPS = 30000 / 1001  # 29.97 fps output
TILE = (640, 360)
COLUMNS, ROWS = 4, 3
TIMEOUT = 1800.0  # seconds for one shot (a hung ffmpeg is killed)
WHITE, CYAN, MAGENTA = (255, 255, 255), (255, 255, 0), (255, 0, 255)

# (shot, output region x0 y0 x1 y1, fps) -> (seconds from the shot start, region frame) ...
Frames = Callable[
    [Shot, tuple[int, int, int, int], float], Iterator[tuple[float, np.ndarray[Any, Any]]]
]


Kept = tuple[float, np.ndarray[Any, Any], list[Rect], list[Box]]  # (seconds, frame, areas, people)


class ProofError(Exception):
    """A shot's frames cannot be read."""


def flagged(
    boxes: Sequence[Box], areas: Sequence[Rect], s: PrivacySettings, scale: float
) -> list[Box]:
    """People tall enough in the output whose head area is not (enough) pixelated."""
    found = []
    for b in boxes:
        if b.kind != "person" or b.h * scale < s.proof.min_person_px:
            continue
        head = (b.x, b.y, b.w, b.h * s.fallback.head_share)
        if cover(head, areas) < s.proof.min_head_cover:
            found.append(b)
    return found


@dataclass
class ShotProof:
    shot: str
    clip: str
    start: float
    end: float
    detected: int = 0
    flagged_frames: list[float] = field(default_factory=list)  # source seconds
    tiles: list[np.ndarray[Any, Any]] = field(default_factory=list)


def _tile(
    image: np.ndarray[Any, Any], origin: tuple[int, int], windows: Sequence[Window],
    areas: Sequence[Rect], people: Sequence[Box], text: str,
) -> np.ndarray[Any, Any]:  # fmt: skip
    """The output region, scaled to TILE (letterboxed), with the boxes drawn."""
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
    for x0, y0, x1, y1 in areas:
        rect(x0, y0, x1, y1, CYAN)
    for p in people:
        rect(p.x, p.y, p.x1, p.y1, MAGENTA)
    cv2.rectangle(canvas, (0, TILE[1] - 22), (TILE[0], TILE[1]), (0, 0, 0), -1)
    cv2.putText(canvas, text, (4, TILE[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
                cv2.LINE_AA)  # fmt: skip
    return canvas


def prove_shot(
    shot: Shot, windows: Sequence[Window], frames: Frames, detectors: Detectors,
    s: PrivacySettings, size: tuple[int, int],
) -> ShotProof:  # fmt: skip
    """Detect one shot; keep tiles of its first, middle and last frame and of every frame with
    a flagged person."""
    box = region(windows)
    proof = ShotProof(shot.id, shot.clip, shot.start, shot.end)
    if box is None:
        return proof
    x0, y0 = box[0], box[1]
    scale = max(w.scale for w in windows)
    fps = OUTPUT_FPS / s.detection.every_nth_frame
    first: Kept | None = None
    middle: Kept | None = None
    last: Kept | None = None
    expected = int((shot.end - shot.start) * fps)
    middle_index = expected // 2
    name = Path(shot.clip).name
    for t, image in frames(shot, box, fps):
        found = [Box(b.kind, b.x + x0, b.y + y0, b.w, b.h, b.score)
                 for b in detectors.detect(image)]  # fmt: skip
        areas = output_areas(found, s, size, windows)
        people = flagged(found, areas, s, scale)
        proof.detected += 1
        at = shot.start + t
        if people:
            proof.flagged_frames.append(round(at, 3))
            text = f"{shot.id} {name} {at:.2f}s PERSON x{len(people)}"
            proof.tiles.append(_tile(image, (x0, y0), windows, areas, people, text))
        last = (at, image, areas, people)  # only three frames are kept per shot
        first = first or last
        if proof.detected - 1 == middle_index:
            middle = last
    if first is None or last is None:
        raise ProofError(f"shot {shot.id}: no frame could be read from {shot.clip}")
    if proof.detected < 0.9 * expected - 1:  # a shot only partly read is no proof
        raise ProofError(f"shot {shot.id}: only {proof.detected} of about {expected} "
                         f"frames were read from {shot.clip}")  # fmt: skip
    reject = f"reject: {shot.id} {name} {shot.start:.0f} {shot.end:.0f}"
    for i, (label, pick) in enumerate((("start", first), ("middle", middle or last),
                                       ("end", last))):  # fmt: skip
        at, image, areas, people = pick
        text = f"{reject}  {label} {at:.2f}s"
        proof.tiles.insert(i, _tile(image, (x0, y0), windows, areas, people, text))
    return proof


def stream(tools: Tools) -> Frames:
    """Frames of a shot's output region from its SOURCE, `fps` per second, streamed."""

    def frames(
        shot: Shot, box: tuple[int, int, int, int], fps: float
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        size = w * h * 3
        with tempfile.TemporaryFile() as errors:
            process = tools.popen(
                [tools.ffmpeg, "-v", "error", "-nostdin", "-ss", f"{shot.start:.3f}",
                 "-t", f"{shot.end - shot.start:.3f}", "-i", shot.clip, "-map", "0:v:0", "-an",
                 "-vf", f"fps={fps},format=bgr24,crop={w}:{h}:{x0}:{y0}",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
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
                    yield i / fps, np.frombuffer(data, np.uint8).reshape(h, w, 3)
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


def pages(tiles: Sequence[np.ndarray[Any, Any]]) -> list[np.ndarray[Any, Any]]:
    out = []
    per = COLUMNS * ROWS
    for i in range(0, len(tiles), per):
        chunk = list(tiles[i : i + per])
        chunk += [np.zeros_like(chunk[0])] * (per - len(chunk))
        out.append(np.vstack([np.hstack(chunk[r * COLUMNS : (r + 1) * COLUMNS])
                              for r in range(ROWS)]))  # fmt: skip
    return out


def prove(
    plan: ShotPlan, frames: Frames, detectors: Detectors, s: PrivacySettings, folder: Path
) -> dict[str, Any]:
    """Detect every shot, write the sheets and proof.json; returns the summary."""
    sizes = {c.path: (c.upright_width, c.upright_height) for c in plan.clips}
    shots: list[ShotProof] = []
    started = time.perf_counter()
    for shot in plan.shots:
        shots.append(prove_shot(shot, shot_windows(plan, shot.id), frames, detectors, s,
                                sizes[shot.clip]))  # fmt: skip
        print(f"{shot.id}: {shots[-1].detected} frames, {len(shots[-1].flagged_frames)} flagged")
    seconds = time.perf_counter() - started
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("proof-*.png"):
        old.unlink()  # a re-run replaces the sheets (rebuildable work data)
    sheets = pages([t for p in shots for t in p.tiles])
    for i, page in enumerate(sheets, 1):
        write_png(folder / f"proof-{i:02d}.png", page)
    detected = sum(p.detected for p in shots)
    summary: dict[str, Any] = {
        "plan": plan.date,
        "versions": versions(),
        "settings": s.model_dump(mode="json"),
        "every_nth_frame": s.detection.every_nth_frame,
        "frames_detected": detected,
        "seconds_per_frame": seconds / detected if detected else 0.0,
        "sheets": len(sheets),
        "shots": [{"shot": p.shot, "clip": p.clip, "start": p.start, "end": p.end,
                   "detected": p.detected, "flagged_frames": p.flagged_frames} for p in shots],
    }  # fmt: skip
    (folder / "proof.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vienna_daily.render.proof")
    parser.add_argument("--plan", required=True, help="an APPROVED shot plan file name")
    args = parser.parse_args(argv)
    try:
        paths = build_paths(load_config(), create=False)
        item = approved_plan(paths.store_dir / "shot_plans", args.plan)
        check_sources(item.plan, Path(load_ingest_settings().source))
        settings = load_privacy_settings()
        folder = paths.work_dir / FOLDER / item.path.stem
        summary = prove(item.plan, stream(Tools.find()), Detectors(settings.detection),
                        settings, folder)  # fmt: skip
    except (ConfigError, RenderInputError, DetectorError, AnalysisError, WindowError,
            ProofError, OSError) as exc:  # fmt: skip
        print(f"error: {exc}", file=sys.stderr)
        return 1
    flagged_total = sum(len(s["flagged_frames"]) for s in summary["shots"])
    print(f"PROOF: {summary['frames_detected']} frames, {flagged_total} flagged, "
          f"{summary['seconds_per_frame']:.2f} s per frame; {summary['sheets']} sheets in "
          f"{folder} - review them before any render is accepted")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
