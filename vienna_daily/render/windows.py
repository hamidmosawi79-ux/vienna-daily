"""The output windows of a frame (Stage 7b): where a source frame reaches a video, and at what
scale. Privacy is judged in OUTPUT pixels ("readable at output size"):

- a plan frame uses its shot's crop windows: the 16:9 window when a horizontal profile uses
  the shot, the 9:16 window when a vertical profile does (vertical shots only);
- an extra frame (no shot) uses the centred windows the planner would make for its clip: the
  largest window of the output's aspect inside the usable area, centred, and only when its
  upscale is allowed (16:9 never upscales; 9:16 up to scenes.yaml crop.max_upscale_9x16), as
  vienna_daily/scenes/framing.py does with its centre placement.

Scale = output height / window height. A box outside every window never reaches a video.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vienna_daily.contracts import ShotPlan
from vienna_daily.contracts.scenes import CropWindow, PlanClip

Profile = Literal["16:9", "9:16"]
Area = tuple[float, float, float, float]  # x, y, w, h in source pixels


class WindowError(Exception):
    """A frame's shot or clip is not in the plan, or the plan lacks a profile size."""


@dataclass(frozen=True)
class Window:
    profile: Profile
    x: int
    y: int
    w: int
    h: int
    scale: float  # output pixels per source pixel

    def clip(self, box: Area) -> Area | None:
        """The part of `box` inside this window (None: nothing)."""
        x, y, w, h = box
        x0, y0 = max(x, self.x), max(y, self.y)
        x1, y1 = min(x + w, self.x + self.w), min(y + h, self.y + self.h)
        return (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


def output_sizes(plan: ShotPlan) -> dict[Profile, tuple[int, int]]:
    """(width, height) of the horizontal and the vertical output: the largest of each, so
    readable sizes are never underestimated (a plan has one size per orientation)."""
    sizes: dict[Profile, tuple[int, int]] = {}
    for pick in plan.profiles.values():
        key: Profile = "9:16" if pick.vertical else "16:9"
        if key not in sizes or pick.height > sizes[key][1]:
            sizes[key] = (pick.width, pick.height)
    return sizes


def _window(profile: Profile, crop: CropWindow, out_height: int) -> Window:
    return Window(profile, crop.x, crop.y, crop.width, crop.height, out_height / crop.height)


def shot_windows(plan: ShotPlan, shot_id: str) -> list[Window]:
    shot = next((s for s in plan.shots if s.id == shot_id), None)
    if shot is None:
        raise WindowError(f"shot {shot_id} is not in the plan of {plan.date}")
    sizes = output_sizes(plan)
    uses = {"9:16" if plan.profiles[name].vertical else "16:9" for name in shot.profiles}
    found = []
    if "16:9" in uses:
        found.append(_window("16:9", shot.crop_16x9, sizes["16:9"][1]))
    if "9:16" in uses and shot.crop_9x16 is not None:
        found.append(_window("9:16", shot.crop_9x16, sizes["9:16"][1]))
    return found


def _even(value: float) -> int:
    return int(value) // 2 * 2


def centred(
    usable: tuple[int, int, int, int], profile: Profile, out: tuple[int, int], max_up: float
) -> Window | None:
    """The largest centred window of the output's aspect inside `usable` (x, y, w, h); None
    when it would upscale more than `max_up`."""
    ux, uy, uw, uh = usable
    aspect = out[0] / out[1]
    height = _even(uh)
    width = _even(round(height * aspect))
    if width > uw:
        width = _even(uw)
        height = _even(round(width / aspect))
    if height <= 0 or out[1] / height > max_up + 1e-9:
        return None
    return Window(
        profile, ux + _even((uw - width) / 2), uy + _even((uh - height) / 2), width, height,
        out[1] / height,
    )  # fmt: skip


def clip_windows(plan: ShotPlan, clip: PlanClip, max_up_9x16: float) -> list[Window]:
    usable = clip.usable_area.box(clip.upright_width, clip.upright_height)
    found = []
    for profile, out in output_sizes(plan).items():
        window = centred(usable, profile, out, 1.0 if profile == "16:9" else max_up_9x16)
        if window is not None:
            found.append(window)
    return found


def frame_windows(plan: ShotPlan, shot: str, clip: str, max_up_9x16: float) -> list[Window]:
    """The windows of a check frame: its shot's, or (no shot) its clip's centred ones."""
    if shot:
        return shot_windows(plan, shot)
    planned = next((c for c in plan.clips if c.path == clip), None)
    if planned is None:
        raise WindowError(f"{clip} is not a clip of the plan of {plan.date}")
    return clip_windows(plan, planned, max_up_9x16)


def region(windows: Sequence[Window]) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) around every window: the only part of the frame that is detected and
    pixelated (None: no window, the frame reaches no video)."""
    if not windows:
        return None
    return (
        min(w.x for w in windows),
        min(w.y for w in windows),
        max(w.x + w.w for w in windows),
        max(w.y + w.h for w in windows),
    )
