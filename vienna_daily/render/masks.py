"""From detections to the areas that are pixelated (Stage 7b), and the pixelation itself.

Per frame: every face and every plate found; the head area of every person tall enough for a
face to be nearly recognisable (`fallback.margin` of the readable size; a face seen from
the side or behind is not found by YuNet); the head area of every other person found whose
head area is less than `fallback.head_min_cover` covered by the areas above (the head
fallback, like the plate zone for vehicles: a missed face inside a found person); and the
plate zone of every vehicle whose plate could be readable, unless a plate was found inside that
zone (LPD-YuNet misses many Austrian plates, so the vehicle is the fallback). Every area grows
by a margin and is held for a few frames before and after (movement between detections).

The pixelation is irreversible: each area becomes at most `blocks_across` blocks across its
short side, every block one flat average colour.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_settings import PrivacySettings
from vienna_daily.render.windows import Window, region

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels, x1/y1 exclusive


def _grow(
    x: float, y: float, w: float, h: float, s: PrivacySettings, size: tuple[int, int]
) -> Rect | None:
    pad_x = max(s.blur.min_pad_px, s.blur.dilate * w)
    pad_y = max(s.blur.min_pad_px, s.blur.dilate * h)
    width, height = size
    x0, y0 = max(0, math.floor(x - pad_x)), max(0, math.floor(y - pad_y))
    x1, y1 = min(width, math.ceil(x + w + pad_x)), min(height, math.ceil(y + h + pad_y))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def plate_zone(vehicle: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """(x, y, w, h) of the part of a vehicle box that may hold its plate."""
    zx0, zy0, zx1, zy1 = s.fallback.plate_zone
    return (
        vehicle.x + zx0 * vehicle.w,
        vehicle.y + zy0 * vehicle.h,
        (zx1 - zx0) * vehicle.w,
        (zy1 - zy0) * vehicle.h,
    )


def _replaces_zone(plate: Box, vehicle: Box, zone: tuple[float, float, float, float],
                   s: PrivacySettings) -> bool:  # fmt: skip
    """A found plate switches off its vehicle's zone only when it is sure (confidence) and its
    pixelated area would cover a plate of the size expected on that vehicle: a misplaced or
    too small low-confidence box must not leave the real plate half visible."""
    if not _inside(plate, zone) or plate.score < s.fallback.plate_keep_confidence:
        return False
    expected = vehicle.h * s.fallback.vehicle_plate_ratio
    grown_w = plate.w + 2 * max(s.blur.min_pad_px, s.blur.dilate * plate.w)
    grown_h = plate.h + 2 * max(s.blur.min_pad_px, s.blur.dilate * plate.h)
    return grown_h >= expected and grown_w >= expected * s.fallback.plate_aspect


def _inside(box: Box, area: tuple[float, float, float, float]) -> bool:
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    x, y, w, h = area
    return x <= cx <= x + w and y <= cy <= y + h


def head_area(person: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """(x, y, w, h) of the estimated head region of a person box: its top `head_share`."""
    return (person.x, person.y, person.w, person.h * s.fallback.head_share)


def frame_areas(
    boxes: Sequence[Box], s: PrivacySettings, size: tuple[int, int], scale: float = 1.0
) -> list[Rect]:
    """The areas to pixelate in one frame (width, height = size), grown by the margin. `scale`
    is the largest output scale of the frame (output px per source px, render/windows.py):
    the readable sizes in `need` are output pixels."""
    plates = [b for b in boxes if b.kind == "plate"]
    f, need = s.fallback, s.need
    raw: list[tuple[float, float, float, float]] = []
    others: list[Box] = []  # people below the size trigger: the head fallback checks them
    for b in boxes:
        if b.kind in ("face", "plate"):
            raw.append((b.x, b.y, b.w, b.h))
        elif b.kind == "person":
            if b.h * f.person_face_ratio * scale >= f.margin * need.min_face_px:
                raw.append(head_area(b, s))
            else:
                others.append(b)
        elif (
            b.kind == "vehicle"
            and b.h * f.vehicle_plate_ratio * scale >= f.margin * need.min_plate_height_px
        ):
            zone = plate_zone(b, s)
            if not any(_replaces_zone(p, b, zone, s) for p in plates):
                raw.append(zone)
    areas = [r for r in (_grow(*a, s, size) for a in raw) if r is not None]
    heads = [head_area(b, s) for b in others]  # judged against the areas above only
    missed = [h for h in heads if cover(h, areas) < f.head_min_cover]
    return areas + [r for r in (_grow(*h, s, size) for h in missed) if r is not None]


def near_target(b: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """What must be covered for a near miss: a near face itself, a near person's head area."""
    return (b.x, b.y, b.w, b.h) if b.kind == "near_face" else head_area(b, s)


def near_face_px(b: Box, s: PrivacySettings, scale: float) -> float:
    """The face width a near miss could show in the output (a person: estimated)."""
    return b.w * scale if b.kind == "near_face" else b.h * s.fallback.person_face_ratio * scale


def near_misses(
    boxes: Sequence[Box], areas: Sequence[Rect], s: PrivacySettings, scale: float,
    box: tuple[int, int, int, int],
) -> list[Box]:  # fmt: skip
    """The near misses (faces and people found just below their threshold, never pixelated)
    whose face could be readable (`fallback.margin` x `need.min_face_px` output px, like the
    fallbacks) and whose face or head area inside the output region `box` is less than
    `proof.min_head_cover` pixelated: the proof flags them for the lead."""
    found = []
    for b in boxes:
        if b.kind not in ("near_face", "near_person"):
            continue
        if near_face_px(b, s, scale) < s.fallback.margin * s.need.min_face_px:
            continue
        x, y, w, h = near_target(b, s)
        x0, y0, x1, y1 = max(x, box[0]), max(y, box[1]), min(x + w, box[2]), min(y + h, box[3])
        if (
            x1 > x0
            and y1 > y0
            and cover((x0, y0, x1 - x0, y1 - y0), areas) < (s.proof.min_head_cover)
        ):
            found.append(b)
    return found


def output_areas(
    boxes: Sequence[Box], s: PrivacySettings, size: tuple[int, int], windows: Sequence[Window]
) -> list[Rect]:
    """The areas to pixelate, only inside the region of the output windows (nothing else
    reaches a video), with the fallbacks at the windows' largest output scale."""
    box = region(windows)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    scale = max(w.scale for w in windows)
    inside = [(max(a, x0), max(b, y0), min(c, x1), min(d, y1))
              for a, b, c, d in frame_areas(boxes, s, size, scale)]  # fmt: skip
    return [r for r in inside if r[2] > r[0] and r[3] > r[1]]


def hold(per_frame: Sequence[Sequence[Rect] | None], frames: int) -> list[list[Rect]]:
    """Each frame gets the areas of every detected frame within `frames` of it. A frame that
    was not detected (None) only receives; it must have a detected neighbour in reach."""
    result: list[list[Rect]] = []
    for i in range(len(per_frame)):
        lo, hi = max(0, i - frames), min(len(per_frame), i + frames + 1)
        window = [per_frame[j] for j in range(lo, hi)]
        if all(w is None for w in window):
            raise ValueError(f"frame {i} has no detected frame within {frames} frames")
        result.append([r for w in window if w is not None for r in w])
    return result


def pixelate(frame: np.ndarray[Any, Any], areas: Sequence[Rect], s: PrivacySettings) -> None:
    """Pixelate every area of `frame` in place."""
    for x0, y0, x1, y1 in areas:
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            continue
        block = max(s.blur.min_block_px, math.ceil(min(w, h) / s.blur.blocks_across))
        cols, rows = max(1, math.ceil(w / block)), max(1, math.ceil(h / block))
        small = cv2.resize(frame[y0:y1, x0:x1], (cols, rows), interpolation=cv2.INTER_AREA)
        frame[y0:y1, x0:x1] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def cover(target: tuple[float, float, float, float], areas: Sequence[Rect]) -> float:
    """The share of `target` (x, y, w, h) inside the union of `areas` (0..1)."""
    x, y, w, h = target
    x0, y0 = math.floor(x), math.floor(y)
    x1, y1 = max(x0 + 1, math.ceil(x + w)), max(y0 + 1, math.ceil(y + h))
    hit = np.zeros((y1 - y0, x1 - x0), bool)
    for ax0, ay0, ax1, ay1 in areas:
        cx0, cy0 = max(ax0, x0) - x0, max(ay0, y0) - y0
        cx1, cy1 = min(ax1, x1) - x0, min(ay1, y1) - y0
        if cx1 > cx0 and cy1 > cy0:
            hit[cy0:cy1, cx0:cx1] = True
    return float(hit.mean())
