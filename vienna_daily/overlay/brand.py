"""Load and validate config/brand.yaml into a typed, read-only Brand object."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade

DEFAULT_BRAND = PROJECT_ROOT / "config" / "brand.yaml"

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
Rect = tuple[int, int, int, int]  # left, top, right, bottom (right/bottom exclusive)

_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
PERSIAN_SCALE_RANGE = (0.8, 1.5)


class BrandError(Exception):
    """Raised when brand.yaml is missing, malformed or invalid."""


@dataclass(frozen=True)
class SafeZone:
    top: int
    bottom: int
    left: int
    right: int


@dataclass(frozen=True)
class BrandColors:
    gold: RGB
    white: RGB
    handle: RGB
    source: RGB
    text_box: RGBA


@dataclass(frozen=True)
class FontSizing:
    start: int
    step: int
    minimum: int  # applies to the shared (English) size
    persian_scale: float  # Persian size = round(shared size x this)

    def persian_size(self, size: int) -> int:
        return round(size * self.persian_scale)

    def sizes(self) -> list[int]:
        """Font sizes to try, largest first, ending exactly at the minimum."""
        return list(range(self.start, self.minimum - 1, -self.step))


@dataclass(frozen=True)
class Layout:
    title_size: int
    source_size: int
    handle_size: int
    line_spacing: float
    box_padding: int
    box_radius: int
    block_gap: int


@dataclass(frozen=True)
class Captions:
    """The two-line style of the videos (overlay/captions.py)."""

    wide_size: int  # English font size on a landscape canvas
    tall_size: int  # ... and on a portrait canvas
    english: RGB
    persian: RGB
    box_alpha: int
    footer_size: int
    footer_gap: int
    footer_outline: int


@dataclass(frozen=True)
class Brand:
    canvas_width: int
    canvas_height: int
    safe_zone: SafeZone
    handle: str
    tagline_fa: str
    font_latin: Path
    font_persian: Path
    colors: BrandColors
    body_font_size: FontSizing
    layout: Layout
    captions: Captions

    @property
    def safe_rect(self) -> Rect:
        """The safe zone as (left, top, right, bottom) in canvas pixels."""
        zone = self.safe_zone
        return (
            zone.left,
            zone.top,
            self.canvas_width - zone.right,
            self.canvas_height - zone.bottom,
        )


def _get(node: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in node or node[key] is None:
        raise BrandError(f"Missing required brand setting '{where}{key}'")
    return node[key]


BRAND_KEYS: Mapping[str, tuple[str, ...]] = {
    "": (
        "canvas",
        "safe_zone",
        "handle",
        "tagline_fa",
        "fonts",
        "colors",
        "body_font_size",
        "layout",
        "captions",
    ),
    "canvas.": ("width", "height"),
    "safe_zone.": ("top", "bottom", "left", "right"),
    "fonts.": ("latin", "persian"),
    "colors.": ("gold", "white", "handle", "source", "text_box"),
    "colors.text_box.": ("color", "alpha"),
    "body_font_size.": ("start", "step", "minimum", "persian_scale"),
    "layout.": (
        "title_size",
        "source_size",
        "handle_size",
        "line_spacing",
        "box_padding",
        "box_radius",
        "block_gap",
    ),
    "captions.": (
        "wide_size",
        "tall_size",
        "english",
        "persian",
        "box_alpha",
        "footer_size",
        "footer_gap",
        "footer_outline",
    ),
}


def _section(node: Mapping[str, Any], key: str, where: str = "") -> Mapping[str, Any]:
    value = _get(node, key, where)
    if not isinstance(value, Mapping):
        raise BrandError(f"Brand setting '{where}{key}' must be a mapping")
    check_keys(value, BRAND_KEYS[f"{where}{key}."], f"{where}{key}.", BrandError, "brand")
    return value


def _int(node: Mapping[str, Any], key: str, where: str, minimum: int) -> int:
    value = _get(node, key, where)
    # bool is a subclass of int; reject it explicitly so `true` is never read as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise BrandError(f"Brand setting '{where}{key}' must be an integer, got {value!r}")
    if value < minimum:
        raise BrandError(f"Brand setting '{where}{key}' must be >= {minimum}, got {value}")
    return value


def _positive_float(node: Mapping[str, Any], key: str, where: str) -> float:
    value = _get(node, key, where)
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise BrandError(f"Brand setting '{where}{key}' must be a positive number, got {value!r}")
    return float(value)


def _text(node: Mapping[str, Any], key: str, where: str = "") -> str:
    value = _get(node, key, where)
    if not isinstance(value, str) or not value.strip():
        raise BrandError(f"Brand setting '{where}{key}' must be a non-empty string")
    return value


def _color(node: Mapping[str, Any], key: str, where: str) -> RGB:
    value = _get(node, key, where)
    if not isinstance(value, str) or not _HEX_COLOR.match(value):
        raise BrandError(f"Brand setting '{where}{key}' must be a hex colour like #RRGGBB")
    return (int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16))


def _font(node: Mapping[str, Any], key: str, project_root: Path) -> Path:
    value = Path(_text(node, key, "fonts."))
    path = value if value.is_absolute() else project_root / value
    if not path.is_file():
        raise BrandError(f"Font file for 'fonts.{key}' not found: {path}")
    return path


def _parse(data: Mapping[str, Any], project_root: Path) -> Brand:
    data = upgrade("brand", data, BrandError)
    check_keys(data, BRAND_KEYS[""], "", BrandError, "brand")
    canvas = _section(data, "canvas")
    width = _int(canvas, "width", "canvas.", 1)
    height = _int(canvas, "height", "canvas.", 1)

    zone_node = _section(data, "safe_zone")
    zone = SafeZone(
        top=_int(zone_node, "top", "safe_zone.", 0),
        bottom=_int(zone_node, "bottom", "safe_zone.", 0),
        left=_int(zone_node, "left", "safe_zone.", 0),
        right=_int(zone_node, "right", "safe_zone.", 0),
    )
    if zone.left + zone.right >= width or zone.top + zone.bottom >= height:
        raise BrandError("Brand 'safe_zone' leaves no room inside the canvas")

    fonts = _section(data, "fonts")
    color_node = _section(data, "colors")
    box_node = _section(color_node, "text_box", "colors.")
    colors = BrandColors(
        gold=_color(color_node, "gold", "colors."),
        white=_color(color_node, "white", "colors."),
        handle=_color(color_node, "handle", "colors."),
        source=_color(color_node, "source", "colors."),
        text_box=(
            *_color(box_node, "color", "colors.text_box."),
            _int(box_node, "alpha", "colors.text_box.", 0),
        ),
    )
    if colors.text_box[3] > 255:
        raise BrandError("Brand setting 'colors.text_box.alpha' must be between 0 and 255")

    size_node = _section(data, "body_font_size")
    sizing = FontSizing(
        start=_int(size_node, "start", "body_font_size.", 1),
        step=_int(size_node, "step", "body_font_size.", 1),
        minimum=_int(size_node, "minimum", "body_font_size.", 1),
        persian_scale=_positive_float(size_node, "persian_scale", "body_font_size."),
    )
    low, high = PERSIAN_SCALE_RANGE
    if not low <= sizing.persian_scale <= high:
        raise BrandError(
            f"Brand setting 'body_font_size.persian_scale' must be between {low} and {high}, "
            f"got {sizing.persian_scale}"
        )
    if sizing.minimum > sizing.start or (sizing.start - sizing.minimum) % sizing.step:
        raise BrandError(
            "Brand 'body_font_size' must satisfy minimum <= start and reach minimum "
            "exactly in whole steps"
        )

    layout_node = _section(data, "layout")
    layout = Layout(
        title_size=_int(layout_node, "title_size", "layout.", 1),
        source_size=_int(layout_node, "source_size", "layout.", 1),
        handle_size=_int(layout_node, "handle_size", "layout.", 1),
        line_spacing=_positive_float(layout_node, "line_spacing", "layout."),
        box_padding=_int(layout_node, "box_padding", "layout.", 0),
        box_radius=_int(layout_node, "box_radius", "layout.", 0),
        block_gap=_int(layout_node, "block_gap", "layout.", 0),
    )

    node = _section(data, "captions")
    captions = Captions(
        wide_size=_int(node, "wide_size", "captions.", 1),
        tall_size=_int(node, "tall_size", "captions.", 1),
        english=_color(node, "english", "captions."),
        persian=_color(node, "persian", "captions."),
        box_alpha=_int(node, "box_alpha", "captions.", 0),
        footer_size=_int(node, "footer_size", "captions.", 1),
        footer_gap=_int(node, "footer_gap", "captions.", 0),
        footer_outline=_int(node, "footer_outline", "captions.", 0),
    )
    if captions.box_alpha > 255:
        raise BrandError("Brand setting 'captions.box_alpha' must be between 0 and 255")

    return Brand(
        canvas_width=width,
        canvas_height=height,
        safe_zone=zone,
        handle=_text(data, "handle"),
        tagline_fa=_text(data, "tagline_fa"),
        font_latin=_font(fonts, "latin", project_root),
        font_persian=_font(fonts, "persian", project_root),
        colors=colors,
        body_font_size=sizing,
        layout=layout,
        captions=captions,
    )


def load_brand(brand_path: Path | str | None = None, project_root: Path | None = None) -> Brand:
    """Read and validate brand.yaml. Relative font paths resolve against the project root."""
    brand_path = Path(brand_path) if brand_path else DEFAULT_BRAND
    project_root = project_root if project_root is not None else PROJECT_ROOT
    return _parse(read_yaml(brand_path, "Brand", BrandError), project_root)
