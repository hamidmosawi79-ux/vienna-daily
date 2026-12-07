"""Stage 6c: the face penalty and the 16:9 / 9:16 crop windows of a candidate shot.

Crop windows are in UPRIGHT source pixels at full resolution (render reads the sources and
turns them upright itself) and always lie inside the clip's usable area (e.g. above the
dashboard). One window per shot and profile, fixed for the whole shot (no pan in v1).

- 16:9: the largest 16:9 window inside the usable area. It NEVER upscales: a source whose
  usable area is shorter than the output (e.g. 1080 rows for 1080p output) cannot be framed
  for 16:9 below that, and the candidate is excluded.
- 9:16: the full usable height, 9/16 as wide. It may upscale up to `crop.max_upscale_9x16`
  (1.26 by default, the lead's decision); above that the shot is 16:9 only (1080p sources).
  Every window over 1.0x keeps its factor (`upscale`) so the plan and the contact sheet flag
  it.
- Horizontal placement (both): a centre prior. On driving footage the most motion and edges
  are at the sides (roadside objects rushing past, blurred) while the subject is near the
  centre (the road ahead, facades, the view). So a position scores its share of the edges,
  minus `crop.fast_motion_penalty` x its share of fast motion (blur counts against it), minus
  `crop.center_bias` x its distance from the centre: the window leaves the centre only when
  one side clearly holds more detail. Ties: nearest the centre. Vertically the window is
  centred in the usable area.

Faces (YuNet, on the usable area of each sample): the largest face's share of the usable area
decides. Up to `faces.closeup_area`: no penalty. From `faces.exclude_area` on: the shot is
excluded (privacy). In between, the penalty rises linearly from 0 to 1 and the shot is marked
`face_closeup`.

People (YOLOX-s, Stage 7b's compensating control: the face blur cannot reach 95 % recall,
docs/MODELS.md): a person close to the camera has a large face the blur might miss. The
tallest person's height in the OUTPUT (the larger of the 16:9 and 9:16 scale) decides. Up to
`people.close_px`: no penalty. From `people.exclude_px` on: excluded. In between, the penalty
rises linearly from 0 to 1 (weighted by `scoring.person_penalty`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from vienna_daily.contracts.clip import MediaInfo
from vienna_daily.contracts.scenes import CropWindow, UsableArea
from vienna_daily.scenes.analysis import Candidate
from vienna_daily.scenes.settings import Crop, Faces, People

PLACES = 201  # window positions tried across the free width
EXCLUDED_FACE = "close-up face"
EXCLUDED_16X9 = "usable area too small for 16:9 without upscaling"
EXCLUDED_PERSON = "person close to the camera"


@dataclass(frozen=True)
class Framing:
    crop_16x9: CropWindow | None  # None only when the shot is excluded
    crop_9x16: CropWindow | None  # None: 16:9 only (it would need more than the max upscale)
    face_penalty: float
    face_closeup: bool
    excluded: str  # "" or why the shot cannot be used
    person_penalty: float = 0.0
    person_px: float = 0.0  # the tallest person's height in the output (the larger scale)


def upright_size(info: MediaInfo) -> tuple[int, int]:
    if info.rotation % 180 == 90:
        return info.height, info.width
    return info.width, info.height


def face_penalty(share: float, faces: Faces) -> tuple[float, bool, bool]:
    """(penalty 0..1, close-up?, excluded?) for the largest face's share of the usable area."""
    if share >= faces.exclude_area:
        return 1.0, True, True
    if share <= faces.closeup_area:
        return 0.0, False, False
    penalty = (share - faces.closeup_area) / (faces.exclude_area - faces.closeup_area)
    return round(penalty, 4), True, False


def person_penalty(px: float, people: People) -> tuple[float, bool]:
    """(penalty 0..1, excluded?) for the tallest person's height in the output (px)."""
    if px >= people.exclude_px:
        return 1.0, True
    if px <= people.close_px:
        return 0.0, False
    return round((px - people.close_px) / (people.exclude_px - people.close_px), 4), False


def place(edges: Sequence[float], fast: Sequence[float], width: float, crop: Crop) -> float:
    """Start (0..1 - width) of the window of `width` (a share of the usable width) with the
    best score: its share of the edges - crop.fast_motion_penalty x the fast motion it holds
    - crop.center_bias x its centre's distance from the frame centre. Edges and fast motion
    are both integrated over the window (shares of the whole width), so they weigh the same
    for a wide and a narrow window. Ties: nearest the centre. No edge profile: centred."""
    free = 1.0 - width
    if free <= 0:
        return 0.0
    if not edges or sum(edges) <= 0:
        return free / 2

    def integral(values: Sequence[float]) -> Callable[[float], float]:
        bins = np.asarray(values, dtype=np.float64)
        grid = np.linspace(0.0, 1.0, len(bins) + 1)
        total = np.concatenate([[0.0], np.cumsum(bins)])
        return lambda at: float(np.interp(at, grid, total))

    held = integral(edges)
    moving = integral([v / len(fast) for v in fast]) if fast else (lambda at: 0.0)

    def score(start: float) -> float:
        detail = held(start + width) - held(start)
        blur = moving(start + width) - moving(start)  # same units as `detail`
        off = abs(start + width / 2 - 0.5)
        return detail - crop.fast_motion_penalty * blur - crop.center_bias * off

    starts = np.linspace(0.0, free, PLACES)
    best = max(starts, key=lambda s: (round(score(s), 9), -abs(s - free / 2)))
    return float(best)


def _even(value: float) -> int:
    return int(value) // 2 * 2


def _even_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """The usable box shrunk to even edges (yuv420 crops need even offsets and sizes)."""
    x, y, w, h = box
    x0, y0 = x + x % 2, y + y % 2
    return x0, y0, _even(x + w - x0), _even(y + h - y0)


def _window(
    usable: tuple[int, int, int, int],
    aspect: float,
    output_height: int,
    start: float,
    max_upscale: float,
) -> CropWindow | None:
    """The largest `aspect` (w/h) window inside the usable box, at `start` across it; None
    when it would need more than `max_upscale` (checked before the window is built)."""
    ux, uy, uw, uh = _even_box(usable)
    height = uh
    width = _even(round(height * aspect))
    if width > uw:  # the usable area is narrower than the aspect: use its full width
        width = uw
        height = _even(round(width / aspect))
    if height <= 0 or output_height / height > max_upscale + 1e-9:
        return None
    x = ux + _even(round(start * uw))
    x = max(ux, min(x, ux + uw - width))  # all even: x stays even
    y = uy + _even((uh - height) / 2)
    return CropWindow(
        x=x, y=y, width=width, height=height, upscale=round(output_height / height, 4)
    )


def frame(
    candidate: Candidate,
    info: MediaInfo,
    usable: UsableArea,
    faces: Faces,
    crop: Crop,
    out_16x9: tuple[int, int] = (1920, 1080),
    out_9x16: tuple[int, int] = (1080, 1920),
    people: People | None = None,
) -> Framing:
    """The candidate's crop windows and face penalty (see the module docstring)."""
    penalty, closeup, face_excluded = face_penalty(candidate.face_share, faces)
    width, height = upright_size(info)
    box = usable.box(width, height)
    _, _, uw, uh = box

    wide_aspect = out_16x9[0] / out_16x9[1]
    wide_width = min(uw, uh * wide_aspect)
    wide = _window(
        box,
        wide_aspect,
        out_16x9[1],
        place(candidate.edges, candidate.fast, wide_width / uw, crop),
        1.0,
    )
    if wide is None:  # 16:9 never upscales
        return Framing(None, None, penalty, closeup, EXCLUDED_16X9)

    tall_aspect = out_9x16[0] / out_9x16[1]
    tall_width = min(uw, uh * tall_aspect)
    tall = _window(
        box,
        tall_aspect,
        out_9x16[1],
        place(candidate.edges, candidate.fast, tall_width / uw, crop),
        crop.max_upscale_9x16,
    )
    if face_excluded:
        return Framing(wide, tall, penalty, closeup, EXCLUDED_FACE)
    if people is None:
        return Framing(wide, tall, penalty, closeup, "")
    # the person's share of the usable height, in output pixels at each window's scale
    scales = [out_16x9[1] / wide.height] + ([] if tall is None else [out_9x16[1] / tall.height])
    px = round(candidate.person_share * uh * max(scales), 1)
    extra, person_excluded = person_penalty(px, people)
    reason = EXCLUDED_PERSON if person_excluded else ""
    return Framing(wide, tall, penalty, closeup, reason, extra, px)
