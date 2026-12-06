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
- Horizontal placement (both): where the candidate's edges and motion are (its mean energy
  profile across the usable width): the window holding the most energy; ties go to the one
  nearest the centre. Vertically the window is centred in the usable area.

Faces (YuNet, on the usable area of each sample): the largest face's share of the usable area
decides. Up to `faces.closeup_area`: no penalty. From `faces.exclude_area` on: the shot is
excluded (privacy). In between, the penalty rises linearly from 0 to 1 and the shot is marked
`face_closeup`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vienna_daily.contracts.clip import MediaInfo
from vienna_daily.contracts.scenes import CropWindow, UsableArea
from vienna_daily.scenes.analysis import Candidate
from vienna_daily.scenes.settings import Faces

PLACES = 201  # window positions tried across the free width
EXCLUDED_FACE = "close-up face"
EXCLUDED_16X9 = "usable area too small for 16:9 without upscaling"


@dataclass(frozen=True)
class Framing:
    crop_16x9: CropWindow | None  # None only when the shot is excluded
    crop_9x16: CropWindow | None  # None: 16:9 only (it would need more than the max upscale)
    face_penalty: float
    face_closeup: bool
    excluded: str  # "" or why the shot cannot be used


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


def place(energy: Sequence[float], width: float) -> float:
    """Start (0..1 - width) of the window of `width` (a share of the usable width) that holds
    the most energy; ties: nearest the centre. No profile: centred."""
    free = 1.0 - width
    if free <= 0:
        return 0.0
    if not energy or sum(energy) <= 0:
        return free / 2
    bins = np.asarray(energy, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, len(bins) + 1)
    cumulative = np.concatenate([[0.0], np.cumsum(bins)])

    def held(start: float) -> float:
        return float(
            np.interp(start + width, edges, cumulative) - np.interp(start, edges, cumulative)
        )

    starts = np.linspace(0.0, free, PLACES)
    best = max(starts, key=lambda s: (round(held(s), 9), -abs(s - free / 2)))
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
    max_upscale_9x16: float,
    out_16x9: tuple[int, int] = (1920, 1080),
    out_9x16: tuple[int, int] = (1080, 1920),
) -> Framing:
    """The candidate's crop windows and face penalty (see the module docstring)."""
    penalty, closeup, face_excluded = face_penalty(candidate.face_share, faces)
    width, height = upright_size(info)
    box = usable.box(width, height)
    _, _, uw, uh = box

    wide_aspect = out_16x9[0] / out_16x9[1]
    wide_width = min(uw, uh * wide_aspect)
    wide = _window(box, wide_aspect, out_16x9[1], place(candidate.energy, wide_width / uw), 1.0)
    if wide is None:  # 16:9 never upscales
        return Framing(None, None, penalty, closeup, EXCLUDED_16X9)

    tall_aspect = out_9x16[0] / out_9x16[1]
    tall_width = min(uw, uh * tall_aspect)
    tall = _window(
        box, tall_aspect, out_9x16[1], place(candidate.energy, tall_width / uw), max_upscale_9x16
    )
    return Framing(wide, tall, penalty, closeup, EXCLUDED_FACE if face_excluded else "")
