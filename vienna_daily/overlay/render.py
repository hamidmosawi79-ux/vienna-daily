"""Render the bilingual text layer: a transparent canvas-sized RGBA image.

Layout (all sizes from brand.yaml, all inside the safe zone):
  title (optional)   - top of the safe zone, gold
  English block      - centred in the free middle area, white
  Persian block      - directly below English, white; one shared size shrinks both blocks,
                       Persian drawn at round(shared size x persian_scale) (equal visual weight)
  source (optional)  - above the handle
  handle (always)    - bottom of the safe zone, gold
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
from vienna_daily.overlay.text import (
    LineTooWideError,
    shape_persian_line,
    to_persian_digits,
    wrap_words,
)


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
    logical: tuple[str, ...]  # wrapped lines in reading (logical) order
    lines: tuple[str, ...]  # strings exactly as drawn (Persian shaped, visual order)
    font: ImageFont.FreeTypeFont
    color: RGB
    line_height: int
    baseline: int  # distance from a line's top to its baseline
    text_width: int  # widest line in px


@dataclass(frozen=True)
class _Plan:
    title: _Block | None
    english: _Block
    persian: _Block
    footer: tuple[_Block, ...]  # source (optional), then handle
    middle_top: int
    middle_bottom: int


@lru_cache(maxsize=64)
def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    # BASIC layout: shaping/bidi are done by us (text.py). Pillow's optional raqm engine would
    # reorder the already-visual Persian string a second time and is not available everywhere.
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)


def _make_block(
    logical: list[str],
    lines: list[str],
    font: ImageFont.FreeTypeFont,
    color: RGB,
    layout: Layout,
) -> _Block:
    ascent, descent = font.getmetrics()
    line_height = max(ascent + descent, round(font.size * layout.line_spacing))
    return _Block(
        logical=tuple(logical),
        lines=tuple(lines),
        font=font,
        color=color,
        line_height=line_height,
        baseline=(line_height - ascent - descent) // 2 + ascent,
        text_width=max(math.ceil(font.getlength(line)) for line in lines),
    )


def _box_height(block: _Block, layout: Layout) -> int:
    return len(block.lines) * block.line_height + 2 * layout.box_padding


def _box_width(block: _Block, layout: Layout) -> int:
    return block.text_width + 2 * layout.box_padding


def _single_line(text: str, path: Path, size: int, color: RGB, brand: Brand, what: str) -> _Block:
    layout = brand.layout
    block = _make_block([text], [text], load_font(path, size), color, layout)
    left, _, right, _ = brand.safe_rect
    if _box_width(block, layout) > right - left:
        raise TextTooLongError(
            f"The {what} {text!r} is wider than the safe zone at its fixed size {size}px"
        )
    return block


def _body_blocks(
    english: str, persian: str, brand: Brand, size: int, max_width: int, balanced: bool
) -> tuple[_Block, _Block]:
    """English + Persian blocks for one shared size. Raises LineTooWideError.

    `persian` must already use Persian digits. It is wrapped in logical order, measuring each
    candidate line in its shaped form; only then is every line shaped on its own.
    """
    english_font = load_font(brand.font_latin, size)
    persian_font = load_font(brand.font_persian, brand.body_font_size.persian_size(size))
    english_lines = wrap_words(english, max_width, english_font.getlength, balanced)
    persian_logical = wrap_words(
        persian,
        max_width,
        lambda line: persian_font.getlength(shape_persian_line(line)),
        balanced,
    )
    white = brand.colors.white
    return (
        _make_block(english_lines, english_lines, english_font, white, brand.layout),
        _make_block(
            persian_logical,
            [shape_persian_line(line) for line in persian_logical],
            persian_font,
            white,
            brand.layout,
        ),
    )


def validate_spec(spec: OverlaySpec) -> None:
    if not spec.english.strip():
        raise OverlayError("Overlay 'english' text must not be empty")
    if not spec.persian.strip():
        raise OverlayError("Overlay 'persian' text must not be empty")
    for name, value in (("title", spec.title), ("source", spec.source)):
        if value is not None and not value.strip():
            raise OverlayError(f"Overlay '{name}' must be None or non-empty text")


def _plan(spec: OverlaySpec, brand: Brand) -> _Plan:
    """Choose the body font size and every line. Raises TextTooLongError if nothing fits."""
    validate_spec(spec)
    layout = brand.layout
    colors = brand.colors
    left, top, right, bottom = brand.safe_rect
    max_text_width = right - left - 2 * layout.box_padding
    persian = to_persian_digits(spec.persian)

    title = None
    if spec.title:
        title = _single_line(
            spec.title, brand.font_latin, layout.title_size, colors.gold, brand, "title"
        )
    footer: list[_Block] = []
    if spec.source:
        footer.append(
            _single_line(
                spec.source, brand.font_latin, layout.source_size, colors.source, brand, "source"
            )
        )
    footer.append(
        _single_line(
            brand.handle, brand.font_latin, layout.handle_size, colors.handle, brand, "handle"
        )
    )

    middle_top = top + (_box_height(title, layout) + layout.block_gap if title else 0)
    # Leaves one block_gap between the body and the first footer box.
    middle_bottom = bottom - sum(_box_height(b, layout) + layout.block_gap for b in footer)

    for size in brand.body_font_size.sizes():
        try:
            # Greedy wrapping gives the fewest lines, so it decides whether this size fits.
            greedy = _body_blocks(spec.english, persian, brand, size, max_text_width, False)
        except LineTooWideError:
            continue
        needed = sum(_box_height(b, layout) for b in greedy) + layout.block_gap
        if needed <= middle_bottom - middle_top:
            # Balanced breaks keep each block's line count, so the height still fits.
            english, persian_block = _body_blocks(
                spec.english, persian, brand, size, max_text_width, True
            )
            return _Plan(title, english, persian_block, tuple(footer), middle_top, middle_bottom)
    raise TextTooLongError(
        "Overlay text does not fit the safe zone even at the minimum font size "
        f"{brand.body_font_size.minimum}px (english: {len(spec.english)} chars, "
        f"persian: {len(spec.persian)} chars). Shorten the text."
    )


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


def render_overlay(spec: OverlaySpec, brand: Brand) -> Image.Image:
    """Render the text layer for `spec`. Raises TextTooLongError if it cannot fit."""
    plan = _plan(spec, brand)
    layout = brand.layout
    left, top, right, bottom = brand.safe_rect
    canvas = Image.new("RGBA", (brand.canvas_width, brand.canvas_height), (0, 0, 0, 0))
    centre_x = left + (right - left) // 2

    def place(block: _Block, y: int, width: int | None = None) -> int:
        box_width = width if width is not None else _box_width(block, layout)
        return _draw_box(canvas, block, centre_x - box_width // 2, y, box_width, brand)

    if plan.title:
        place(plan.title, top)

    # Equal weight: English and Persian boxes share one width.
    body = (plan.english, plan.persian)
    body_width = max(_box_width(b, layout) for b in body)
    body_height = sum(_box_height(b, layout) for b in body) + layout.block_gap
    y = plan.middle_top + (plan.middle_bottom - plan.middle_top - body_height) // 2
    for block in body:
        y += place(block, y, body_width) + layout.block_gap

    y = bottom - sum(_box_height(b, layout) for b in plan.footer)
    y -= layout.block_gap * (len(plan.footer) - 1)
    for block in plan.footer:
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
