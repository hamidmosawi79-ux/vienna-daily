"""render.text (Stage 7d): the Daily Fact text on the output frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_scenes_plan import PROFILES

from vienna_daily.overlay import OverlayError, OverlaySpec, load_brand
from vienna_daily.overlay.preview import load_samples
from vienna_daily.render.text import TextError, box_of, for_profile, layer, window

WIDE = PROFILES["long_16x9"]
TALL = PROFILES["vertical_9x16"]
BRAND = load_brand()
SPEC = load_samples(Path(__file__).parent / "overlay_samples.yaml")["short"]


def test_a_profile_gets_its_own_size_and_safe_zone() -> None:
    laid_out = for_profile(BRAND, WIDE)
    zone = WIDE.safe_zone
    assert (laid_out.canvas_width, laid_out.canvas_height) == (WIDE.width, WIDE.height)
    assert laid_out.safe_rect == (
        zone.left,
        zone.top,
        WIDE.width - zone.right,
        WIDE.height - zone.bottom,
    )
    assert laid_out.layout == BRAND.layout and laid_out.colors == BRAND.colors


def test_the_text_window_of_a_profile() -> None:
    total = 5400
    timing = WIDE.text
    rate = float(WIDE.frame_rate)
    assert window(WIDE, total) == (
        round((timing.head_seconds or 0.0) * rate),
        total - round((timing.tail_seconds or 0.0) * rate),
    )
    whole = WIDE.model_copy(
        update={"text": timing.model_copy(update={"head_seconds": None, "tail_seconds": None})}
    )
    assert window(whole, total) == (0, total)  # the whole video
    never = WIDE.model_copy(
        update={"text": timing.model_copy(update={"head_seconds": 0.0, "tail_seconds": 0.0})}
    )
    assert window(never, total) == (0, 0)  # shown on no frame


def test_the_layer_has_the_profile_size_and_its_window() -> None:
    shown = layer(SPEC, BRAND, WIDE, 180.0)
    assert shown.profile == WIDE.name
    assert shown.image.shape == (WIDE.height, WIDE.width, 4)
    assert shown.image.dtype == np.uint8
    assert not shown.shows(shown.first - 1) and shown.shows(shown.first)
    assert not shown.shows(shown.last) and shown.shows(shown.last - 1)


def test_no_text_pixel_leaves_the_safe_zone() -> None:
    for profile in (WIDE, TALL):
        shown = layer(SPEC, BRAND, profile, 60.0)
        zone, image = profile.safe_zone, shown.image
        assert not image[:, : zone.left].any(), profile.name
        assert not image[:, profile.width - zone.right :].any(), profile.name
        assert not image[: zone.top].any(), profile.name
        assert not image[profile.height - zone.bottom :].any(), profile.name


def test_the_text_is_blended_inside_its_box_only() -> None:
    shown = layer(SPEC, BRAND, WIDE, 180.0)
    frame = np.zeros((WIDE.height, WIDE.width, 3), np.uint8)
    painted = shown.paint(frame)
    assert not frame.any()  # the frame itself is not changed
    x0, y0, x1, y1 = shown.box
    assert painted[y0:y1, x0:x1].any()  # its box is drawn
    assert not painted[:y0].any() and not painted[y1:].any()
    assert not painted[:, :x0].any() and not painted[:, x1:].any()
    white = np.full((WIDE.height, WIDE.width, 3), 255, np.uint8)
    assert (shown.paint(white)[y0:y1, x0:x1] != 255).any()  # visible on white too


def test_an_empty_layer_has_no_box() -> None:
    assert box_of(np.zeros((10, 10, 4), np.uint8)) is None
    marked = np.zeros((4, 5, 4), np.uint8)
    marked[1:3, 2:4, 3] = 255
    assert box_of(marked) == (2, 1, 4, 3)


def test_text_that_cannot_fit_is_refused() -> None:
    long = OverlaySpec(english="A" * 2000, persian="ب" * 2000)
    with pytest.raises(OverlayError, match="does not fit"):
        layer(long, BRAND, WIDE, 180.0)


def test_a_layer_of_another_size_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "vienna_daily.render.text.render_overlay",
        lambda spec, brand: Image.new("RGBA", (11, 7), (0, 0, 0, 255)),
    )
    with pytest.raises(TextError, match="not its"):
        layer(SPEC, BRAND, WIDE, 60.0)
    monkeypatch.setattr(
        "vienna_daily.render.text.render_overlay",
        lambda spec, brand: Image.new("RGBA", (WIDE.width, WIDE.height), (0, 0, 0, 0)),
    )
    with pytest.raises(TextError, match="is empty"):
        layer(SPEC, BRAND, WIDE, 60.0)
