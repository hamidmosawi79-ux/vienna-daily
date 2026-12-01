"""Render the bilingual text layer: a transparent canvas-sized RGBA image.

Layout (all sizes from brand.yaml, all inside the safe zone):
  title (optional)   - top of the safe zone, gold
  English block      - centred in the free middle area, white
  Persian block      - directly below English, white, SAME font size (equal weight)
  source (optional)  - above the handle
  handle (always)    - bottom of the safe zone
Each element sits in its own rounded semi-transparent box; text is clipped to its box, so no
text pixel can leave the safe zone. Output is deterministic: same input -> identical PNG bytes.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from vienna_daily.overlay.brand import RGB, Brand, Layout
from vienna_daily.overlay.text import LineTooWideError, shape_persian_line, wrap_words


class OverlayError(Exception):
    """Raised when an overlay spec is invalid."""


class TextTooLongError(OverlayError):
    """Raised when the text cannot fit the safe zone, even at the minimum font size."""


@dataclass(frozen=True)
class OverlaySpec:
    english: str
    persian: str
    title: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class _Block:
    lines: tuple[str, ...]  # strings exactly as drawn (Persian already shaped, visual order)
    font: ImageFont.FreeTypeFont
    color: RGB
    line_height: int
    baseline: int  # distance from a line's top to its baseline
    text_width: int  # widest line in px


@lru_cache(maxsize=64)
def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    # BASIC layout: shaping/bidi are done by us (text.py). Pillow's optional raqm engine would
    # reorder the already-visual Persian string a second time and is not available everywhere.
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)


def _make_block(
    lines: list[str], font: ImageFont.FreeTypeFont, color: RGB, layout: Layout
) -> _Block:
    ascent, descent = font.getmetrics()
    line_height = max(ascent + descent, round(font.size * layout.line_spacing))
    return _Block(
        lines=tuple(lines),
        font=font,
        color=color,
        line_height=line_height,
        baseline=(line_height - ascent - descent) // 2 + ascent,
        text_width=max(math.ceil(font.getlength(line)) for line in lines),
    )


def _box_height(block: _Block, layout: Layout) -> int:
    return len(block.lines) * block.line_height + 2 * layout.box_padding


def _single_line(text: str, path: Path, size: int, color: RGB, brand: Brand, what: str) -> _Block:
    layout = brand.layout
    block = _make_block([text], _load_font(path, size), color, layout)
    left, _, right, _ = brand.safe_rect
    if block.text_width + 2 * layout.box_padding > right - left:
        raise TextTooLongError(
            f"The {what} {text!r} is wider than the safe zone at its fixed size {size}px"
        )
    return block


def _body_blocks(spec: OverlaySpec, brand: Brand, size: int, max_width: int) -> list[_Block]:
    """English + Persian blocks at one shared font size. Raises LineTooWideError."""
    english_font = _load_font(brand.font_latin, size)
    persian_font = _load_font(brand.font_persian, size)
    english_lines = wrap_words(spec.english, max_width, english_font.getlength)
    persian_logical = wrap_words(
        spec.persian, max_width, lambda line: persian_font.getlength(shape_persian_line(line))
    )
    persian_lines = [shape_persian_line(line) for line in persian_logical]
    return [
        _make_block(english_lines, english_font, brand.colors.white, brand.layout),
        _make_block(persian_lines, persian_font, brand.colors.white, brand.layout),
    ]


def _validate(spec: OverlaySpec) -> None:
    if not spec.english.strip():
        raise OverlayError("Overlay 'english' text must not be empty")
    if not spec.persian.strip():
        raise OverlayError("Overlay 'persian' text must not be empty")
    for name, value in (("title", spec.title), ("source", spec.source)):
        if value is not None and not value.strip():
            raise OverlayError(f"Overlay '{name}' must be None or non-empty text")


def _draw_box(canvas: Image.Image, block: _Block, x: int, y: int, width: int, brand: Brand) -> int:
    """Draw one box with its centred lines at (x, y). Returns the box height."""
    layout = brand.layout
    height = _box_height(block, layout)

    box = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(box).rounded_rectangle(
        (0, 0, width - 1, height - 1), radius=layout.box_radius, fill=brand.colors.text_box
    )
    canvas.alpha_composite(box, dest=(x, y))

    # Text is drawn as a coverage mask clipped to the box, then composited in its colour.
    # (Drawing straight onto transparent pixels would darken the anti-aliased edges.)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for index, line in enumerate(block.lines):
        baseline_y = layout.box_padding + index * block.line_height + block.baseline
        draw.text((width / 2, baseline_y), line, fill=255, font=block.font, anchor="ms")
    text = Image.new("RGBA", (width, height), (*block.color, 255))
    text.putalpha(mask)
    canvas.alpha_composite(text, dest=(x, y))
    return height


def _box_width(block: _Block, layout: Layout) -> int:
    return block.text_width + 2 * layout.box_padding


def render_overlay(spec: OverlaySpec, brand: Brand) -> Image.Image:
    """Render the text layer for `spec`. Raises TextTooLongError if it cannot fit."""
    _validate(spec)
    layout = brand.layout
    left, top, right, bottom = brand.safe_rect
    safe_width = right - left
    max_text_width = safe_width - 2 * layout.box_padding

    title = (
        _single_line(
            spec.title, brand.font_latin, layout.title_size, brand.colors.gold, brand, "title"
        )
        if spec.title
        else None
    )
    footer = [
        _single_line(
            spec.source, brand.font_latin, layout.source_size, brand.colors.source, brand, "source"
        )
        if spec.source
        else None,
        _single_line(
            brand.handle,
            brand.font_latin,
            layout.handle_size,
            brand.colors.handle,
            brand,
            "handle",
        ),
    ]
    footer_blocks = [block for block in footer if block is not None]

    middle_top = top + (_box_height(title, layout) + layout.block_gap if title else 0)
    footer_height = sum(_box_height(b, layout) + layout.block_gap for b in footer_blocks)
    middle_bottom = bottom - footer_height  # leaves one block_gap above the first footer box

    body: list[_Block] | None = None
    for size in brand.body_font_size.sizes():
        try:
            candidate = _body_blocks(spec, brand, size, max_text_width)
        except LineTooWideError:
            continue
        needed = sum(_box_height(b, layout) for b in candidate) + layout.block_gap
        if needed <= middle_bottom - middle_top:
            body = candidate
            break
    if body is None:
        raise TextTooLongError(
            "Overlay text does not fit the safe zone even at the minimum font size "
            f"{brand.body_font_size.minimum}px (english: {len(spec.english)} chars, "
            f"persian: {len(spec.persian)} chars). Shorten the text."
        )

    canvas = Image.new("RGBA", (brand.canvas_width, brand.canvas_height), (0, 0, 0, 0))
    centre_x = left + safe_width // 2

    def place(block: _Block, y: int, width: int | None = None) -> int:
        box_width = width if width is not None else _box_width(block, layout)
        return _draw_box(canvas, block, centre_x - box_width // 2, y, box_width, brand)

    if title:
        place(title, top)

    # Equal weight: English and Persian boxes share one width.
    body_width = max(_box_width(b, layout) for b in body)
    body_height = sum(_box_height(b, layout) for b in body) + layout.block_gap
    y = middle_top + (middle_bottom - middle_top - body_height) // 2
    for block in body:
        y += place(block, y, body_width) + layout.block_gap

    y = bottom - sum(_box_height(b, layout) for b in footer_blocks)
    y -= layout.block_gap * (len(footer_blocks) - 1)
    for block in footer_blocks:
        y += place(block, y) + layout.block_gap

    return canvas


def to_png_bytes(image: Image.Image) -> bytes:
    """Encode with fixed settings and no metadata, so equal images give equal bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def save_png(image: Image.Image, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_png_bytes(image))
    return path
