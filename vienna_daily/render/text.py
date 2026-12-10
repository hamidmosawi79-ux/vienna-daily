"""Stage 7d: the Daily Fact text on the output frames.

The overlay (vienna_daily/overlay) is laid out for the brand canvas; an output profile is
another frame size with its own safe zone (config/render.yaml), so `for_profile` gives the
brand the profile's size and safe zone, and the overlay is drawn once per profile at that size:
no text pixel can leave the profile's safe zone.

`layer` keeps the non-transparent box of that image, so a frame is blended only inside it;
`window` is the profile's `text:` (TextTiming): the whole video, or the first
`head_seconds` and the last `tail_seconds` of it, counted in output frames.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from vienna_daily.contracts.render import RenderProfile
from vienna_daily.overlay.brand import Brand, SafeZone
from vienna_daily.overlay.render import OverlaySpec, render_overlay

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (x1/y1 exclusive)


class TextError(Exception):
    """The text cannot be put on the frames (the message says why)."""


@dataclass(frozen=True)
class TextLayer:
    """The fact text of one profile: its RGBA pixels and the frames it shows on."""

    profile: str
    image: np.ndarray[Any, Any]  # (height, width, 4) uint8, the profile's frame size
    box: Box  # the non-transparent part of `image`
    first: int  # the first output frame it shows on
    last: int  # one past the last

    def shows(self, index: int) -> bool:
        """Whether `index`, counted over the whole video, carries the text."""
        return self.first <= index < self.last

    def paint(self, frame: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """A copy of `frame` (BGR) with the text blended on it; `frame` is not changed."""
        x0, y0, x1, y1 = self.box
        layer = self.image[y0:y1, x0:x1].astype(np.float32)
        alpha = layer[:, :, 3:4] / 255.0
        above = frame[y0:y1, x0:x1].astype(np.float32)
        out = frame.copy()
        out[y0:y1, x0:x1] = (above * (1.0 - alpha) + layer[:, :, :3] * alpha).astype(np.uint8)
        return out


def for_profile(brand: Brand, profile: RenderProfile) -> Brand:
    """`brand` laid out for `profile`: its frame size and its own safe zone."""
    zone = profile.safe_zone
    return dataclasses.replace(
        brand,
        canvas_width=profile.width,
        canvas_height=profile.height,
        safe_zone=SafeZone(top=zone.top, bottom=zone.bottom, left=zone.left, right=zone.right),
    )


def window(profile: RenderProfile, total: int) -> tuple[int, int]:
    """The output frames the text shows on, of `total`: all of them, or the first
    `head_seconds` and the last `tail_seconds` (TextTiming)."""
    timing = profile.text
    if timing.whole:
        return 0, total
    rate = float(profile.frame_rate)
    first = round((timing.head_seconds or 0.0) * rate)
    last = total - round((timing.tail_seconds or 0.0) * rate)
    return min(first, total), max(min(first, total), last)


def box_of(image: np.ndarray[Any, Any]) -> Box | None:
    """The non-transparent part of an RGBA image (None: every pixel is transparent)."""
    columns = np.flatnonzero(image[:, :, 3].any(axis=0))
    rows = np.flatnonzero(image[:, :, 3].any(axis=1))
    if columns.size == 0 or rows.size == 0:
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def layer(
    spec: OverlaySpec, brand: Brand, profile: RenderProfile, seconds: float
) -> TextLayer:
    """The fact's text at `profile`'s size, shown as its `text:` says over `seconds`."""
    image = np.array(render_overlay(spec, for_profile(brand, profile)))
    height, width = image.shape[:2]
    if (width, height) != (profile.width, profile.height):
        raise TextError(
            f"the text layer of {profile.name} is {width}x{height}, not its {profile.width}x"
            f"{profile.height}"
        )
    box = box_of(image)
    if box is None:
        raise TextError(f"the text layer of {profile.name} is empty")
    first, last = window(profile, round(seconds * float(profile.frame_rate)))
    return TextLayer(profile.name, image, box, first, last)
