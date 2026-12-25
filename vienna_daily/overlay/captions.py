"""Two-line captions: the bilingual fact in short parts, one after the other (like subtitles).

Every part is one box with one English line and, below it, one Persian line (each in its own
colour, `captions` in brand.yaml). The box has the same size and place in every part of a video.
The source and the handle stay on one small line under it. Nothing of the fact is left out: the
parts of a language joined with spaces are its text (Persian with Persian digits).

Both languages get the same number of parts: the fewest that fit the width, or one more when
that avoids a break inside a phrase ("without any / pumps"). Persian lines are cut in logical
order and shaped one by one (overlay/text.py). A title is not drawn in this style.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from vienna_daily.overlay.brand import RGB, Brand
from vienna_daily.overlay.render import OverlaySpec, TextTooLongError, load_font, validate_spec
from vienna_daily.overlay.text import shape_persian_line, to_persian_digits

Measure = Callable[[str], float]

# A line should not end with one of these: the next word belongs to it.
_OPEN_ENGLISH = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "by",
        "for",
        "with",
        "without",
        "any",
        "no",
        "and",
        "or",
        "but",
        "from",
        "in",
        "on",
        "at",
        "about",
        "per",
        "its",
        "their",
        "this",
        "that",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "than",
        "as",
        "into",
        "around",
        "over",
        "under",
        "between",
        "million",
        "billion",
        "thousand",
    ]
)
_OPEN_PERSIAN = frozenset(
    [
        "از",
        "به",
        "در",
        "با",
        "بدون",
        "هیچ",
        "و",
        "یا",
        "که",
        "تا",
        "برای",
        "حدود",
        "هر",
        "این",
        "آن",
        "یک",
        "بر",
        "بین",
        "میان",
        "میلیون",
        "میلیارد",
        "هزار",
    ]
)
_EZAFE = ("های", "ی")  # "چشمه‌های / آلپ": the ending ties the word to the next one
_PAUSE = tuple(",;:.!?،؛؟")
_WEAK_COST = 1.0  # a break after an open word
_PAUSE_GAIN = 0.3  # a break at punctuation


@dataclass(frozen=True)
class CaptionPart:
    english: str
    persian: str  # logical order, Persian digits


def _is_open(word: str) -> bool:
    if word.endswith(_PAUSE):
        return False
    bare = word.strip("\"'()«»").lower()
    return (
        bare in _OPEN_ENGLISH
        or bare in _OPEN_PERSIAN
        or bare.endswith(_EZAFE)
        or bare[-1:].isdigit()  # a number stays with what it counts
    )


def split_line(
    text: str, count: int, max_width: float, measure: Measure
) -> tuple[float, list[str]] | None:
    """`text` as exactly `count` lines of at most `max_width`: even widths, breaks at pauses and
    not inside phrases. Returns (cost, lines), or None if that is impossible."""
    words = text.split()
    ideal = measure(" ".join(words)) / count
    # best[end] = (cost, lines) of words[:end] in the number of lines handled so far
    best: dict[int, tuple[float, list[str]]] = {0: (0.0, [])}
    for number in range(1, count + 1):
        current: dict[int, tuple[float, list[str]]] = {}
        for start, (cost, lines) in best.items():
            for end in range(start + 1, len(words) + 1):
                line = " ".join(words[start:end])
                width = measure(line)
                if width > max_width:
                    break
                if (number == count) != (end == len(words)):
                    continue
                total = cost + ((width - ideal) / max_width) ** 2
                if end < len(words):
                    if _is_open(words[end - 1]):
                        total += _WEAK_COST
                    elif words[end - 1].endswith(_PAUSE):
                        total -= _PAUSE_GAIN
                if end not in current or total < current[end][0]:
                    current[end] = (total, [*lines, line])
        best = current
    return best.get(len(words))


def _fonts(brand: Brand, size: int) -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    return (
        load_font(brand.font_latin, size),
        load_font(brand.font_persian, brand.body_font_size.persian_size(size)),
    )


def _size(brand: Brand) -> int:
    wide = brand.canvas_width > brand.canvas_height
    return brand.captions.wide_size if wide else brand.captions.tall_size


def _persian_measure(font: ImageFont.FreeTypeFont) -> Measure:
    return lambda line: font.getlength(shape_persian_line(line))


def caption_parts(spec: OverlaySpec, brand: Brand) -> list[CaptionPart]:
    """The fact cut into parts for this brand's canvas. Raises TextTooLongError if a single
    word is wider than a line."""
    validate_spec(spec)
    english_font, persian_font = _fonts(brand, _size(brand))
    left, _, right, _ = brand.safe_rect
    width = right - left - 2 * brand.layout.box_padding
    persian = to_persian_digits(spec.persian)
    found: list[tuple[float, list[CaptionPart]]] = []
    longest = min(len(spec.english.split()), len(persian.split()))
    for count in range(1, longest + 1):
        english_lines = split_line(spec.english, count, width, english_font.getlength)
        persian_lines = split_line(persian, count, width, _persian_measure(persian_font))
        if english_lines and persian_lines:
            pairs = zip(english_lines[1], persian_lines[1], strict=True)
            parts = [CaptionPart(e, p) for e, p in pairs]
            found.append((english_lines[0] + persian_lines[0], parts))
        if found and (len(found) == 2 or count == longest or not (english_lines and persian_lines)):
            break
    if not found:
        raise TextTooLongError(
            f"The text cannot be cut into two-line captions {width}px wide at size {_size(brand)}px"
        )
    # one more part only when it saves at least one break inside a phrase
    if len(found) == 2 and found[1][0] <= found[0][0] - _WEAK_COST / 2:
        return found[1][1]
    return found[0][1]


def _draw_line(
    canvas: Image.Image,
    line: str,
    font: ImageFont.FreeTypeFont,
    color: RGB,
    centre: tuple[float, float],
    outline: int = 0,
) -> None:
    """One centred line, middle of its font box at `centre`; `outline` px of black around it."""
    ascent, descent = font.getmetrics()
    baseline = centre[1] + (ascent - descent) / 2
    layers: list[tuple[RGB, int]] = [((0, 0, 0), outline)] if outline else []
    for fill, stroke in [*layers, (color, 0)]:
        mask = Image.new("L", canvas.size, 0)
        ImageDraw.Draw(mask).text(
            (centre[0], baseline), line, fill=255, font=font, anchor="ms", stroke_width=stroke
        )
        layer = Image.new("RGBA", canvas.size, (*fill, 255))
        layer.putalpha(mask)
        canvas.alpha_composite(layer)


def render_captions(spec: OverlaySpec, brand: Brand) -> list[Image.Image]:
    """One transparent canvas-sized RGBA image per part, in order."""
    parts = caption_parts(spec, brand)
    captions, layout, colors = brand.captions, brand.layout, brand.colors
    size = _size(brand)
    english_font, persian_font = _fonts(brand, size)
    footer_font = load_font(brand.font_latin, captions.footer_size)
    footer = f"{brand.handle}  |  {spec.source}" if spec.source else brand.handle

    left, _, right, bottom = brand.safe_rect
    outline = captions.footer_outline
    footer_width = math.ceil(footer_font.getlength(footer)) + 2 * outline
    if footer_width > right - left:
        raise TextTooLongError(f"The line {footer!r} is wider than the safe zone")
    footer_height = sum(footer_font.getmetrics()) + 2 * outline

    persian_width = _persian_measure(persian_font)
    text_width = max(
        max(english_font.getlength(p.english), persian_width(p.persian)) for p in parts
    )
    line_height = max(
        round(size * layout.line_spacing),
        sum(english_font.getmetrics()),
        sum(persian_font.getmetrics()),
    )
    box_width = math.ceil(text_width) + 2 * layout.box_padding
    box_height = 2 * line_height + 2 * layout.box_padding
    x = left + (right - left - box_width) // 2
    y = bottom - footer_height - captions.footer_gap - box_height
    if y < brand.safe_rect[1]:
        raise TextTooLongError("The two-line captions are taller than the safe zone")

    centre = x + box_width / 2
    images = []
    for part in parts:
        canvas = Image.new("RGBA", (brand.canvas_width, brand.canvas_height), (0, 0, 0, 0))
        ImageDraw.Draw(canvas).rounded_rectangle(
            (x, y, x + box_width - 1, y + box_height - 1),
            radius=layout.box_radius,
            fill=(*colors.text_box[:3], captions.box_alpha),
        )
        first = y + layout.box_padding + line_height / 2
        _draw_line(canvas, part.english, english_font, captions.english, (centre, first))
        shaped = shape_persian_line(part.persian)
        _draw_line(canvas, shaped, persian_font, captions.persian, (centre, first + line_height))
        footer_y = bottom - footer_height / 2
        _draw_line(canvas, footer, footer_font, colors.source, (centre, footer_y), outline)
        images.append(canvas)
    return images
