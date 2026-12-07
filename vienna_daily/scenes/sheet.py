"""Stage 6e: the contact sheet of a shot plan (PNG) and the crop-offset report.

One tile per shot, in the order of the long profile: the shot's middle frame (from the
proxy, upright), with
- the usable area: outside it darkened, its border in yellow;
- the 16:9 window in green and the 9:16 window in cyan (thin when the vertical profile does
  not use the shot); a white tick marks the centre of the usable area;
- a label: id, clip, in/out, score; each window's offset from the centre; the 9:16 upscale
  factor when above 1.0 (orange); a close-up face (red); the profiles; the clip's notes
  (e.g. "no usable-area rule").
The header holds the date, the profile lengths, the warnings and the offset report.

Offsets: (window centre - usable-area centre) / usable width; + is right. A window within
CENTRED of the centre counts as centred.

The sheet is rebuildable output (<output_dir>/shot_plans/), never in data/store.
"""

from __future__ import annotations

import os
import secrets
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from vienna_daily.contracts.scenes import CropWindow, PlanClip, Shot, ShotPlan
from vienna_daily.scenes.analysis import AnalysisError, Tools

TILE_W = 480
IMAGE_H = 270  # 16:9 at TILE_W; other shapes are fitted inside
LINE_H = 18
LABEL_LINES = 5
NOTE_LINES = 2  # the clip's notes, wrapped; longer notes end in '...'
COLUMNS = 4
CENTRED = 0.02
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, YELLOW, GREEN, CYAN = (255, 255, 255), (0, 220, 255), (0, 200, 0), (255, 200, 0)
ORANGE, RED, GREY = (0, 140, 255), (0, 0, 255), (160, 160, 160)

FrameAt = Callable[[str, float], np.ndarray]  # clip path, seconds -> upright BGR proxy frame


def offset(window: CropWindow, clip: PlanClip) -> float:
    ux, _, uw, _ = clip.usable_area.box(clip.upright_width, clip.upright_height)
    return round((window.x + window.width / 2 - (ux + uw / 2)) / uw, 4)


def _windows(plan: ShotPlan) -> dict[str, list[tuple[str, float]]]:
    """The offsets of the windows the profiles use: 16:9 for the horizontal profile's shots,
    9:16 for the vertical profile's shots."""
    clips = {c.path: c for c in plan.clips}
    by_id = {s.id: s for s in plan.shots}
    found: dict[str, list[tuple[str, float]]] = {"16:9": [], "9:16": []}
    for pick in plan.profiles.values():
        name = "9:16" if pick.vertical else "16:9"
        for sid in pick.shots:
            shot = by_id[sid]
            window = shot.crop_9x16 if pick.vertical else shot.crop_16x9
            if window is not None:
                found[name].append((sid, offset(window, clips[shot.clip])))
    return found


def offset_report(plan: ShotPlan) -> list[str]:
    """Per orientation: how many windows are centred, how many shifted, and how far."""
    lines = []
    for name, values in _windows(plan).items():
        if not values:
            continue
        sizes = [abs(v) for _, v in values]
        left = sum(v <= -CENTRED for _, v in values)
        right = sum(v >= CENTRED for _, v in values)
        centred = len(values) - left - right
        bands = [
            sum(CENTRED <= s < 0.10 for s in sizes),
            sum(0.10 <= s < 0.25 for s in sizes),
            sum(s >= 0.25 for s in sizes),
        ]
        sid, far = max(values, key=lambda item: (abs(item[1]), item[0]))
        side = "right" if far > 0 else "left"
        largest = f"largest {abs(far):.0%} {side} ({sid})" if abs(far) >= CENTRED else "none"
        lines.append(
            f"{name} windows: {len(values)}; centred {centred}, shifted {left + right} "
            f"(left {left}, right {right}); 2-10%: {bands[0]}, 10-25%: {bands[1]}, "
            f">25%: {bands[2]}; {largest}"
        )
    return lines


def grab_frame(proxy: Path, seconds: float, tools: Tools) -> np.ndarray:
    """One upright BGR frame of the proxy at `seconds`."""
    try:
        result = tools.run(
            [tools.ffmpeg, "-v", "error", "-nostdin", "-ss", f"{seconds:.3f}", "-i", str(proxy),
         "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
            capture_output=True, check=False, timeout=120,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        raise AnalysisError(f"no frame at {seconds:.1f} s in {proxy}: timed out") from None
    image = None
    if result.returncode == 0 and result.stdout:
        image = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise AnalysisError(f"no frame at {seconds:.1f} s in {proxy}")
    return image


def _rect(image: np.ndarray, box: tuple[int, int, int, int], scale: float, dx: int,
          colour: tuple[int, int, int], thickness: int) -> None:  # fmt: skip
    x, y, w, h = box
    top_left = (dx + round(x * scale), round(y * scale))
    bottom_right = (dx + round((x + w) * scale) - 1, round((y + h) * scale) - 1)
    cv2.rectangle(image, top_left, bottom_right, colour, thickness)


def wrap(text: str, width: int, lines: int = NOTE_LINES) -> list[str]:
    """`text` in at most `lines` lines no wider than `width` pixels (word wrap); what does
    not fit ends the last line with '...'."""

    def fits(line: str) -> bool:
        return cv2.getTextSize(line, FONT, 0.42, 1)[0][0] <= width

    out: list[str] = []
    cut = False
    for word in text.split():
        if out and fits(f"{out[-1]} {word}"):
            out[-1] = f"{out[-1]} {word}"
        elif len(out) < lines:
            out.append(word)
        else:
            cut = True
            break
    if out and (cut or not fits(out[-1])):
        while out[-1] and not fits(out[-1] + "..."):
            out[-1] = out[-1][:-1]
        out[-1] += "..."
    return out


def _text(image: np.ndarray, row: int, parts: Sequence[tuple[str, tuple[int, int, int]]]) -> None:
    x = 6
    for text, colour in parts:
        cv2.putText(image, text, (x, row), FONT, 0.42, colour, 1, cv2.LINE_AA)
        x += cv2.getTextSize(text, FONT, 0.42, 1)[0][0] + 10


def tile(shot: Shot, clip: PlanClip, frame: np.ndarray, profiles: Sequence[str],
         vertical: bool) -> np.ndarray:  # fmt: skip
    """One shot's tile (see the module docstring)."""
    canvas = np.zeros((IMAGE_H + LABEL_LINES * LINE_H + 6, TILE_W, 3), np.uint8)
    width, height = clip.upright_width, clip.upright_height
    scale = min(TILE_W / width, IMAGE_H / height)
    shown_w, shown_h = round(width * scale), round(height * scale)
    dx = (TILE_W - shown_w) // 2
    picture = cv2.resize(frame, (shown_w, shown_h), interpolation=cv2.INTER_AREA)
    box = clip.usable_area.box(width, height)
    ux, uy, uw, uh = (round(v * scale) for v in box)
    outside = np.ones(picture.shape[:2], bool)
    outside[uy : uy + uh, ux : ux + uw] = False
    picture[outside] = (picture[outside] * 0.4).astype(np.uint8)
    canvas[:shown_h, dx : dx + shown_w] = picture
    _rect(canvas, box, scale, dx, YELLOW, 1)
    centre = dx + ux + uw // 2
    cv2.line(canvas, (centre, uy), (centre, uy + 8), WHITE, 1)
    _rect(canvas, (shot.crop_16x9.x, shot.crop_16x9.y, shot.crop_16x9.width,
                   shot.crop_16x9.height), scale, dx, GREEN, 2)  # fmt: skip
    tall = shot.crop_9x16
    if tall is not None:
        _rect(canvas, (tall.x, tall.y, tall.width, tall.height), scale, dx, CYAN,
              2 if vertical else 1)  # fmt: skip

    row = IMAGE_H + LINE_H
    name = Path(clip.path).name
    timing = f"{shot.start:.1f}-{shot.end:.1f} s  score {shot.scores.total:.2f}"
    _text(canvas, row, [(f"{shot.id}  {name}", WHITE), (timing, GREY)])
    wide_off = f"16:9 {offset(shot.crop_16x9, clip):+.0%}"
    tall_off = "9:16 none" if tall is None else f"9:16 {offset(tall, clip):+.0%}"
    _text(canvas, row + LINE_H, [(wide_off, GREEN), (tall_off, CYAN)])
    flags: list[tuple[str, tuple[int, int, int]]] = []
    if tall is not None and tall.upscale > 1.0:
        flags.append((f"9:16 UPSCALE {tall.upscale:.2f}x", ORANGE))
    if shot.face_closeup:
        flags.append((f"FACE close-up (-{shot.scores.face_penalty:.2f})", RED))
    if clip.time_of_day is not None:
        flags.append((clip.time_of_day.upper(), WHITE))
    flags.append(("+".join(profiles), GREY))
    _text(canvas, row + 2 * LINE_H, flags)
    for n, line in enumerate(wrap("; ".join(clip.notes), TILE_W - 12)):
        _text(canvas, row + (3 + n) * LINE_H, [(line, YELLOW)])
    return canvas


def contact_sheet(plan: ShotPlan, frame_at: FrameAt) -> np.ndarray:
    """The whole sheet (see the module docstring)."""
    clips = {c.path: c for c in plan.clips}
    wide = next((p for p in plan.profiles.values() if not p.vertical), None)
    if wide is None or not wide.shots:
        raise AnalysisError(f"the plan of {plan.date} has no horizontal shots to show")
    order = wide.shots
    vertical = {sid for p in plan.profiles.values() if p.vertical for sid in p.shots}
    by_id = {s.id: s for s in plan.shots}
    tiles = []
    for sid in order:
        shot = by_id[sid]
        frame = frame_at(shot.clip, (shot.start + shot.end) / 2)
        tiles.append(tile(shot, clips[shot.clip], frame, shot.profiles, sid in vertical))

    header_lines = [f"Shot plan {plan.date}  ({len(plan.shots)} shots, code {plan.code})"]
    header_lines += [f"{name}: {len(p.shots)} shots, {p.seconds:.0f} s"
                     for name, p in plan.profiles.items()]  # fmt: skip
    header_lines += offset_report(plan)
    header_lines += [f"{Path(c.path).name}: {note}" for c in plan.clips for note in c.notes
                     if note.startswith("lead rejected")]  # fmt: skip
    header_lines += [f"WARNING: {w}" for w in plan.warnings]
    header_lines.append("yellow: usable area   green: 16:9   cyan: 9:16 (thick: used)")
    tile_h, gap = tiles[0].shape[0], 8
    rows = -(-len(tiles) // COLUMNS)
    width = COLUMNS * TILE_W + (COLUMNS + 1) * gap
    header_h = (len(header_lines) + 1) * 22
    sheet = np.full((header_h + rows * (tile_h + gap) + gap, width, 3), 32, np.uint8)
    for n, line in enumerate(header_lines):
        colour = ORANGE if line.startswith("WARNING") else WHITE
        cv2.putText(sheet, line, (gap, 26 + n * 22), FONT, 0.55, colour, 1, cv2.LINE_AA)
    for n, image in enumerate(tiles):
        top = header_h + (n // COLUMNS) * (tile_h + gap)
        left = gap + (n % COLUMNS) * (TILE_W + gap)
        sheet[top : top + tile_h, left : left + TILE_W] = image
    return sheet


def write_png(path: Path, image: np.ndarray) -> None:
    """Write the PNG atomically (a temp file, then replace: the sheet is rebuildable)."""
    try:
        ok, data = cv2.imencode(".png", image)
    except cv2.error:
        ok = False
    if not ok:
        raise AnalysisError(f"cannot encode {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        temp.write_bytes(data.tobytes())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def proxy_frames(proxies: dict[str, Path], tools: Tools) -> FrameAt:
    """frame_at for the real proxies (clip path -> proxy file)."""

    def frame_at(clip: str, seconds: float) -> np.ndarray:
        return grab_frame(proxies[clip], seconds, tools)

    return frame_at
