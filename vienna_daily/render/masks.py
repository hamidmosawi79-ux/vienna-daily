"""From detections to the areas that are pixelated (Stage 7b), and the pixelation itself.

Only what is identifiable at OUTPUT size is pixelated (lead 2026-12-15, `judge_boxes`):

- a face at least `need.face_min_px` tall, found on a person, or sure enough to count alone
  (YuNet sees "faces" in windows and walls);
- the head area (`head_area`) of every sure person at least `need.person_min_px` tall, or whose
  head area is at least `need.face_min_px` tall (only the upper body in view): a face seen from
  the side or behind is not found by YuNet;
- a plate at least `need.plate_min_px` wide, of a plate's shape, that lies on a vehicle (signs
  and the sky are not);
- the plate zone of every vehicle at least `need.vehicle_min_px` wide, unless a sure plate was
  found inside it that no other vehicle holds (LPD-YuNet misses many Austrian plates), or
  unless the vehicle is at least `fallback.vehicle_trust_px` wide and no plate at all was found
  on it (lead 2026-12-18: a close car with no plate in view, mostly seen from the side; the
  proof flags each one, `open_zones`).

Everything else is left alone. Candidates of a sufficient size that fall just short of their
score (`accept.flag_band`) are flagged on the proof (`near_misses`), never pixelated. So is every
face or head found that is smaller but at least `proof.flag_min_px`, unless fully covered. Every
area grows by a small margin and is held for a few frames before and after (movement between
detections).

The pixelation is irreversible: each area becomes at most `blocks_across` blocks across its
short side, every block one flat average colour.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from vienna_daily.render.detectors import Box, Kind
from vienna_daily.render.privacy_settings import PrivacySettings
from vienna_daily.render.windows import Window, region

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels, x1/y1 exclusive
PLATE_LIKE = ("near_plate", "near_vehicle")  # flags about plates: judged by width, own tracks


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
    """(x, y, w, h) of the estimated head region of a person box: its top `head_share`, or
    more on a box too wide for a standing person (a bust, cut by the frame): there the head's
    height follows the width."""
    f = s.fallback
    height = max(person.h * f.head_share, min(person.h, f.bust_head * person.w))
    return (person.x, person.y, person.w, height)


def output_scale(b: Box, windows: Sequence[Window]) -> float:
    """Output px per source px where `b` is shown largest; 0 outside every window (it reaches
    no video), 1 without windows (the whole frame)."""
    if not windows:
        return 1.0
    return max((w.scale for w in windows if w.clip((b.x, b.y, b.w, b.h))), default=0.0)


def _share_inside(b: Box, other: Box) -> float:
    """The share of `b` that lies inside `other` (0..1)."""
    w, h = min(b.x1, other.x1) - max(b.x, other.x), min(b.y1, other.y1) - max(b.y, other.y)
    return w * h / (b.w * b.h) if w > 0 and h > 0 else 0.0


def on_person(face: Box, people: Sequence[Box], s: PrivacySettings) -> bool:
    """The face's centre lies on the upper half of a person found, or anywhere on one when the
    face is a large part of the box (a close-up, cut at the neck)."""
    return any(
        _inside(face, (p.x, p.y, p.w, p.h if face.h >= s.accept.close_up_share * p.h else p.h / 2))
        for p in people
    )


def on_vehicle(plate: Box, vehicles: Sequence[Box], s: PrivacySettings) -> bool:
    """The plate has a plate's shape and lies on a vehicle found, small against it."""
    a = s.accept
    return a.plate_min_aspect <= plate.w / max(plate.h, 1e-9) <= a.plate_max_aspect and any(
        _share_inside(plate, v) >= a.plate_inside and plate.h <= a.plate_max_share * v.h
        for v in vehicles
    )


def large_person(b: Box, s: PrivacySettings, scale: float) -> bool:
    """Identifiable in the output: by its height, or by the size of its head area."""
    by_height = b.h * scale >= s.need.person_min_px
    return by_height or head_area(b, s)[3] * scale >= s.need.face_min_px


def judge_boxes(boxes: Sequence[Box], s: PrivacySettings, windows: Sequence[Window]) -> list[Box]:
    """What counts of one frame's detections: "face", "person", "plate" and "vehicle" are
    identifiable at output size and shape the pixelated areas; "near_face", "near_person" and
    "near_plate" are large enough but less than `accept.flag_band` short of their score (the
    proof flags them). The rest is dropped: too small in the output, too weak, or in no place
    for its kind (a plate on no vehicle)."""
    need, a = s.need, s.accept
    vehicles = [b for b in boxes if b.kind == "vehicle"]
    people = [b for b in boxes if b.kind == "person" and b.score >= a.person]
    result = []
    for b in boxes:
        scale = output_scale(b, windows)
        if b.kind == "vehicle":
            if b.w * scale >= need.vehicle_min_px:
                result.append(b)
            continue
        kind: Kind
        near: Kind
        if b.kind in ("face", "near_face"):
            kind, near, large = "face", "near_face", b.h * scale >= need.face_min_px
            enough = a.face_on_person if on_person(b, people, s) else a.face_alone
        elif b.kind in ("person", "near_person"):
            kind, near, large = "person", "near_person", large_person(b, s, scale)
            enough = a.person
        else:
            kind, near = "plate", "near_plate"
            large = b.w * scale >= need.plate_min_px and on_vehicle(b, vehicles, s)
            enough = a.plate
        if large and b.score >= enough - a.flag_band:
            kept = kind if b.score >= enough else near
            result.append(Box(kept, b.x, b.y, b.w, b.h, b.score))
    return result


def frame_areas(
    boxes: Sequence[Box], s: PrivacySettings, size: tuple[int, int],
    windows: Sequence[Window] = (),
) -> list[Rect]:  # fmt: skip
    """The areas to pixelate in one frame (width, height = size), grown by the margin. The
    minimum sizes in `need` are output pixels of `windows` (none: the frame at scale 1)."""
    counted = judge_boxes(boxes, s, windows)
    plates = [b for b in counted if b.kind == "plate"]
    vehicles = [b for b in boxes if b.kind == "vehicle"]
    head_pad = (s.blur.dilate, s.blur.min_pad_px)
    plate_pad = (s.blur.plate_dilate, s.blur.plate_min_pad_px)
    grown = [_grow(p.x, p.y, p.w, p.h, plate_pad, size) for p in plates]
    for b in counted:
        if b.kind == "face":
            grown.append(_grow(b.x, b.y, b.w, b.h, head_pad, size))
        elif b.kind == "person":
            grown.append(_grow(*head_area(b, s), (s.blur.head_dilate, s.blur.min_pad_px), size))
        elif b.kind == "vehicle":
            zone = plate_zone(b, s)
            own = _own_plates(b, plates, vehicles, s)
            if not any(_replaces_zone(p, b, zone, s) for p in own) and not no_plate_in_view(
                b, boxes, s, windows
            ):
                grown.append(_grow(*zone, (0.0, 0.0), size))
    return [r for r in grown if r is not None]


def no_plate_in_view(
    vehicle: Box, boxes: Sequence[Box], s: PrivacySettings, windows: Sequence[Window] = ()
) -> bool:
    """A vehicle at least `fallback.vehicle_trust_px` wide in the output on which the plate
    finder found nothing, at any score it reports: at that size a plate in view is about 120 px
    wide and found, so its zone is not pixelated (plan -03: half of all zone area was such
    cars, mostly seen from the side). Every one is flagged on the proof (`open_zones`)."""
    if vehicle.w * output_scale(vehicle, windows) < s.fallback.vehicle_trust_px:
        return False
    body = (vehicle.x, vehicle.y, vehicle.w, vehicle.h)
    return not any(b.kind in ("plate", "near_plate") and _inside(b, body) for b in boxes)


def open_zones(
    boxes: Sequence[Box], s: PrivacySettings, windows: Sequence[Window] = ()
) -> list[Box]:
    """The plate zones left open by `no_plate_in_view`, as "near_vehicle" boxes (the zone) for
    the proof: the lead checks that no plate is readable there."""
    return [
        Box("near_vehicle", *plate_zone(v, s), v.score)
        for v in judge_boxes(boxes, s, windows)
        if v.kind == "vehicle" and no_plate_in_view(v, boxes, s, windows)
    ]


def _same_box(a: Box, b: Box, least: float) -> bool:
    """Two boxes of one object (from two detector passes): intersection over union."""
    inter = _share_inside(a, b) * a.w * a.h
    return inter >= least * (a.w * a.h + b.w * b.h - inter)


def _own_plates(vehicle: Box, plates: Sequence[Box], vehicles: Sequence[Box],
                s: PrivacySettings) -> list[Box]:  # fmt: skip
    """The plates that can only be this vehicle's: no clearly different vehicle holds them too
    (cars that overlap: the plate of one must not switch off the plate zone of the other)."""
    others = [v for v in vehicles if not _same_box(vehicle, v, s.fallback.same_vehicle_iou)]
    inside = s.accept.plate_inside
    return [p for p in plates if not any(_share_inside(p, v) >= inside for v in others)]


def refused(
    boxes: Sequence[Box], areas: Sequence[Rect], s: PrivacySettings, windows: Sequence[Window] = ()
) -> int:
    """How many boxes the detector found (above its own threshold), large enough in the output,
    were refused by `accept` and are not covered: counted on the proof, neither pixelated nor
    flagged (mostly texture and signs, but a real face or plate can be among them)."""
    kept = {(b.x, b.y, b.w, b.h, b.score) for b in judge_boxes(boxes, s, windows)}
    count = 0
    for b in boxes:
        scale = output_scale(b, windows)
        large = (
            (b.kind == "face" and b.h * scale >= s.need.face_min_px)
            or (b.kind == "person" and large_person(b, s, scale))
            or (b.kind == "plate" and b.w * scale >= s.need.plate_min_px)
        )
        if large and (b.x, b.y, b.w, b.h, b.score) not in kept:
            target = head_area(b, s) if b.kind == "person" else (b.x, b.y, b.w, b.h)
            enough = s.check.min_cover if b.kind == "plate" else s.proof.min_head_cover
            count += cover(target, areas) < enough
    return count


def near_target(b: Box, s: PrivacySettings) -> tuple[float, float, float, float]:
    """What must be covered for a near miss: a near person's head area, else the box itself."""
    return head_area(b, s) if b.kind == "near_person" else (b.x, b.y, b.w, b.h)


def near_px(b: Box, s: PrivacySettings, scale: float) -> float:
    """The size a near miss is judged by, in output px: a face's or head's height, a plate's or
    an open plate zone's width."""
    return (b.w if b.kind in PLATE_LIKE else near_target(b, s)[3]) * scale


def found_small(
    boxes: Sequence[Box], s: PrivacySettings, windows: Sequence[Window] = ()
) -> list[Box]:
    """Every face and person found with the score it needs whose face or head is at least
    `proof.flag_min_px` tall in the output, whatever `need` says, as near misses: the labelled
    faces f025 and f042 were found, then dropped as too small, and nobody was told."""
    people = [b for b in boxes if b.kind == "person" and b.score >= s.accept.person]
    result = []
    for b in boxes:
        kind: Kind
        if b.kind == "face":
            kind = "near_face"
            enough = s.accept.face_on_person if on_person(b, people, s) else s.accept.face_alone
        elif b.kind == "person":
            kind, enough = "near_person", s.accept.person
        else:
            continue
        near = Box(kind, b.x, b.y, b.w, b.h, b.score)
        if (
            b.score >= enough
            and near_target(near, s)[3] * output_scale(b, windows) >= s.proof.flag_min_px
        ):
            result.append(near)
    return result


def near_misses(
    boxes: Sequence[Box], areas: Sequence[Rect], s: PrivacySettings,
    box: tuple[int, int, int, int], windows: Sequence[Window] = (),
) -> list[Box]:  # fmt: skip
    """What the proof flags for the lead, never pixelated itself, inside the output region `box`:
    - the near misses of `judge_boxes` covered less than `proof.min_head_cover` (faces, heads:
      doubtful ones) or `check.min_cover` (plates: half a plate is still readable);
    - every face or head of `found_small` covered less than `check.min_cover` (a sure find must
      be fully covered);
    - every plate zone of `open_zones` covered less than `check.min_cover`."""
    doubtful = [b for b in judge_boxes(boxes, s, windows) if b.kind.startswith("near_")]
    sure = [*found_small(boxes, s, windows), *open_zones(boxes, s, windows)]
    found = []
    for i, b in enumerate([*doubtful, *sure]):
        x, y, w, h = near_target(b, s)
        x0, y0, x1, y1 = max(x, box[0]), max(y, box[1]), min(x + w, box[2]), min(y + h, box[3])
        full = i >= len(doubtful) or b.kind == "near_plate"
        enough = s.check.min_cover if full else s.proof.min_head_cover
        if x1 > x0 and y1 > y0 and cover((x0, y0, x1 - x0, y1 - y0), areas) < enough:
            found.append(b)
    return found


def output_areas(
    boxes: Sequence[Box], s: PrivacySettings, size: tuple[int, int], windows: Sequence[Window]
) -> list[Rect]:
    """The areas to pixelate, only inside the region of the output windows (nothing else
    reaches a video)."""
    box = region(windows)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    inside = [(max(a, x0), max(b, y0), min(c, x1), min(d, y1))
              for a, b, c, d in frame_areas(boxes, s, size, windows)]  # fmt: skip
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
