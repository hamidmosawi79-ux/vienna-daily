"""From detections to the areas that are pixelated (Stage 7b), and the pixelation itself.

Per frame: every face and every plate found; the head area of every person tall enough for a
face to be nearly recognisable (`fallback.margin` of the readable size; a face seen from
the side or behind is not found by YuNet); the head area of every other person found whose
head area is less than `fallback.head_min_cover` covered by the areas above (the head
fallback, like the plate zone for vehicles: a missed face inside a found person); and the
plate zone of every vehicle whose plate could be readable, unless a plate was found inside that
zone (LPD-YuNet misses many Austrian plates, so the vehicle is the fallback). Weak boxes of an
impossible size (`plausible`: a huge weak "face", a "plate" on no vehicle or half as tall as its
vehicle) are walls and streets and are left alone. Every area grows by a margin (the plate
zone only slightly) and is held for a few frames before and after (movement between detections).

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
    x: float, y: float, w: float, h: float, pad: tuple[float, float], size: tuple[int, int]
) -> Rect | None:
    """The box grown on every side by `pad`: (share of its size, at least this many px)."""
    pad_x, pad_y = max(pad[1], pad[0] * w), max(pad[1], pad[0] * h)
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
    grown_w = plate.w + 2 * max(s.blur.plate_min_pad_px, s.blur.plate_dilate * plate.w)
    grown_h = plate.h + 2 * max(s.blur.plate_min_pad_px, s.blur.plate_dilate * plate.h)
    return grown_h >= expected and grown_w >= expected * s.fallback.plate_aspect


def _inside(box: Box, area: tuple[float, float, float, float]) -> bool:
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    x, y, w, h = area
    return x <= cx <= x + w and y <= cy <= y + h


def head_area(person: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """(x, y, w, h) of the estimated head region of a person box: its top `head_share`."""
    return (person.x, person.y, person.w, person.h * s.fallback.head_share)


def _least_scale(b: Box, windows: Sequence[Window], default: float) -> float:
    """The smallest output scale among the windows `b` reaches: a box is "too large" only when
    it is in every video that shows it (the largest scale would refuse real faces)."""
    return min((w.scale for w in windows if w.clip((b.x, b.y, b.w, b.h))), default=default)


def _around(b: Box, share: float) -> tuple[float, float, float, float]:
    """`b` grown by `share` of its size on every side."""
    return (b.x - share * b.w, b.y - share * b.h, (1 + 2 * share) * b.w, (1 + 2 * share) * b.h)


def plausible_face(face: Box, people: Sequence[Box], s: PrivacySettings, scale: float) -> bool:
    """A face that is large in the output must also be sure, or lie on a person found: on the
    upper half, or anywhere when it is a large part of the person box (a close-up cut at the
    neck). The other weak large ones are walls."""
    p = s.plausible
    return (
        face.w * scale <= p.face_big_px
        or face.score >= p.face_big_confidence
        or any(
            _inside(face, (b.x, b.y, b.w, b.h if face.h >= p.close_up_share * b.h else b.h / 2))
            for b in people
        )
    )


def plausible_plate(plate: Box, vehicles: Sequence[Box], s: PrivacySettings) -> bool:
    """A sure plate always counts (its vehicle may have been missed or half found). A weaker one
    must lie on a vehicle, or just beside its box as far as the detector looks, and be small
    against it."""
    p = s.plausible
    heights = [v.h for v in vehicles if _inside(plate, _around(v, p.vehicle_margin))]
    return plate.score >= s.fallback.plate_keep_confidence or (
        plate.h <= p.plate_max_share * max(heights, default=0.0)
    )


def sort_out(
    boxes: Sequence[Box], s: PrivacySettings, scale: float, windows: Sequence[Window] = ()
) -> list[Box]:
    """The boxes with every face and plate of an impossible size turned into a `refused_face` /
    `refused_plate`: not pixelated, but the proof flags it (near_misses)."""
    people = [b for b in boxes if b.kind == "person"]
    vehicles = [b for b in boxes if b.kind == "vehicle"]
    result = []
    for b in boxes:
        if b.kind == "face" and not plausible_face(b, people, s, _least_scale(b, windows, scale)):
            b = Box("refused_face", b.x, b.y, b.w, b.h, b.score)
        elif b.kind == "plate" and not plausible_plate(b, vehicles, s):
            b = Box("refused_plate", b.x, b.y, b.w, b.h, b.score)
        result.append(b)
    return result


def frame_areas(
    boxes: Sequence[Box], s: PrivacySettings, size: tuple[int, int], scale: float = 1.0,
    windows: Sequence[Window] = (),
) -> list[Rect]:  # fmt: skip
    """The areas to pixelate in one frame (width, height = size), grown by the margin. `scale`
    is the largest output scale of the frame (output px per source px, render/windows.py):
    the readable sizes in `need` are output pixels."""
    boxes = sort_out(boxes, s, scale, windows)
    plates = [b for b in boxes if b.kind == "plate"]
    f, need = s.fallback, s.need
    head_pad = (s.blur.dilate, s.blur.min_pad_px)
    plate_pad = (s.blur.plate_dilate, s.blur.plate_min_pad_px)
    grown = [_grow(p.x, p.y, p.w, p.h, plate_pad, size) for p in plates]
    others: list[Box] = []  # people below the size trigger: the head fallback checks them
    for b in boxes:
        if b.kind == "face":
            grown.append(_grow(b.x, b.y, b.w, b.h, head_pad, size))
        elif b.kind == "person":
            if b.h * f.person_face_ratio * scale >= f.margin * need.min_face_px:
                grown.append(_grow(*head_area(b, s), head_pad, size))
            else:
                others.append(b)
        elif (
            b.kind == "vehicle"
            and b.h * f.vehicle_plate_ratio * scale >= f.margin * need.min_plate_height_px
        ):
            zone = plate_zone(b, s)
            if not any(_replaces_zone(p, b, zone, s) for p in plates):
                grown.append(_grow(*zone, (s.blur.zone_dilate, 0.0), size))
    areas = [r for r in grown if r is not None]
    heads = [head_area(b, s) for b in others]  # judged against the areas above only
    missed = [h for h in heads if cover(h, areas) < f.head_min_cover]
    return areas + [r for r in (_grow(*h, head_pad, size) for h in missed) if r is not None]


def near_target(b: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """What must be covered for a near miss: a near person's head area, else the box itself."""
    return head_area(b, s) if b.kind == "near_person" else (b.x, b.y, b.w, b.h)


def near_face_px(b: Box, s: PrivacySettings, scale: float) -> float:
    """The face width a near miss could show in the output (a person: estimated; a refused
    plate: its height)."""
    if b.kind == "near_person":
        return b.h * s.fallback.person_face_ratio * scale
    return (b.h if b.kind == "refused_plate" else b.w) * scale


def near_misses(
    boxes: Sequence[Box], areas: Sequence[Rect], s: PrivacySettings, scale: float,
    box: tuple[int, int, int, int], windows: Sequence[Window] = (),
) -> list[Box]:  # fmt: skip
    """What the proof flags for the lead, never pixelated itself: near misses (faces and people
    found just below their threshold) and the faces and plates refused for their size
    (`sort_out`), when readable (`fallback.margin` x the size in `need`, output px, like the
    fallbacks) and, inside the output region `box`, covered less than `proof.min_head_cover`
    (near misses) or `check.min_cover` (refused: these were found, so half hidden is not
    enough)."""
    found = []
    for b in sort_out(boxes, s, scale, windows):
        refused = b.kind in ("refused_face", "refused_plate")
        if not refused and b.kind not in ("near_face", "near_person"):
            continue
        need = s.need.min_plate_height_px if b.kind == "refused_plate" else s.need.min_face_px
        if near_face_px(b, s, scale) < s.fallback.margin * need:
            continue
        x, y, w, h = near_target(b, s)
        x0, y0, x1, y1 = max(x, box[0]), max(y, box[1]), min(x + w, box[2]), min(y + h, box[3])
        enough = s.check.min_cover if refused else s.proof.min_head_cover
        if x1 > x0 and y1 > y0 and cover((x0, y0, x1 - x0, y1 - y0), areas) < enough:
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
              for a, b, c, d in frame_areas(boxes, s, size, scale, windows)]  # fmt: skip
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
