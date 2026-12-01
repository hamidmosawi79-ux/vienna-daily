"""Line wrapping and Persian shaping.

Persian order rule: wrap in LOGICAL order first, then reshape + bidi EACH LINE on its own.
Running bidi over a whole paragraph and wrapping afterwards would put the lines in the wrong
order and break mixed Latin/digit runs, so this module never does that.
"""

from __future__ import annotations

from collections.abc import Callable

import arabic_reshaper
from bidi import get_display

ZWNJ = "\u200c"  # zero-width non-joiner; not whitespace, so it always stays inside a word

Measure = Callable[[str], float]


class LineTooWideError(Exception):
    """A single word is wider than the available line width."""


def shape_persian_line(line: str) -> str:
    """Turn one logical-order Persian line into the visual string the renderer draws.

    Letters become joined presentation forms (reshape), then the line is reordered for display
    with a right-to-left base direction, so Latin words and numbers keep their reading order.
    """
    reshaped = str(arabic_reshaper.reshape(line))
    return str(get_display(reshaped, base_dir="R"))


def wrap_words(text: str, max_width: float, measure: Measure) -> list[str]:
    """Greedy word wrap in logical order. Explicit newlines start new lines.

    `measure` returns the drawn width of a logical line (for Persian it measures the shaped line).
    Raises LineTooWideError if a single word does not fit `max_width`.
    """
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current: list[str] = []
        for word in paragraph.split():
            if measure(word) > max_width:
                raise LineTooWideError(word)
            candidate = " ".join([*current, word])
            if current and measure(candidate) > max_width:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
    return lines
