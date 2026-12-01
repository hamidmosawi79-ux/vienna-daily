"""Line wrapping, Persian digits and Persian shaping.

Persian order rule: wrap in LOGICAL order first, then reshape + bidi EACH LINE on its own.
Running bidi over a whole paragraph and wrapping afterwards would put the lines in the wrong
order and break mixed Latin/digit runs, so this module never does that.
"""

from __future__ import annotations

from collections.abc import Callable

import arabic_reshaper
from bidi import get_display

# Zero-width non-joiner. Not whitespace, so it always stays inside a word.
ZWNJ = chr(0x200C)

# ASCII digits 0-9 and Arabic-Indic digits (U+0660-0669) -> Persian digits (U+06F0-06F9).
# Written as code points: the glyphs look like Latin letters/punctuation in source code.
_PERSIAN_ZERO = 0x06F0
_TO_PERSIAN_DIGITS = {ord("0") + i: _PERSIAN_ZERO + i for i in range(10)} | {
    0x0660 + i: _PERSIAN_ZERO + i for i in range(10)
}

Measure = Callable[[str], float]
_Segment = tuple[int, int]  # words[start:end] on one line


class LineTooWideError(Exception):
    """A single word is wider than the available line width."""


def to_persian_digits(text: str) -> str:
    """Convert ASCII and Arabic-Indic digits to Persian digits. Everything else is unchanged
    (Latin letters, the Arabic decimal separator U+066B, punctuation)."""
    return text.translate(_TO_PERSIAN_DIGITS)


def shape_persian_line(line: str) -> str:
    """Turn one logical-order Persian line into the visual string the renderer draws.

    Letters become joined presentation forms (reshape), then the line is reordered for display
    with a right-to-left base direction, so Latin words and numbers keep their reading order.
    """
    reshaped = str(arabic_reshaper.reshape(line))
    return str(get_display(reshaped, base_dir="R"))


def _greedy(words: list[str], max_width: float, measure: Measure) -> list[_Segment]:
    segments: list[_Segment] = []
    start = 0
    for index, word in enumerate(words):
        if measure(word) > max_width:
            raise LineTooWideError(word)
        if index > start and measure(" ".join(words[start : index + 1])) > max_width:
            segments.append((start, index))
            start = index
    if words:
        segments.append((start, len(words)))
    return segments


def _segment_widths(words: list[str], max_width: float, measure: Measure) -> dict[_Segment, float]:
    """Width of every run of words that fits on one line. Extending a run only makes it
    wider, so the inner loop stops at the first run that no longer fits. Every line the greedy
    wrap produces is therefore in this table."""
    widths: dict[_Segment, float] = {}
    for start in range(len(words)):
        for end in range(start + 1, len(words) + 1):
            width = measure(" ".join(words[start:end]))
            if width > max_width:
                break
            widths[start, end] = width
    return widths


def _best_partition(
    word_count: int, line_count: int, widths: dict[_Segment, float], allow_orphan: bool
) -> list[_Segment] | None:
    """Exactly `line_count` lines with the smallest (longest - shortest) width.

    For each candidate lower bound L (a real line width), a DP finds the partition whose lines
    are all >= L and whose longest line is as short as possible. The best partition overall is
    found under one of these bounds (L = its own shortest line), so trying them all is exact.
    """
    best: tuple[float, list[_Segment]] | None = None
    for lower in sorted(set(widths.values())):
        # reach[k][end] = (longest line so far, start of the k-th line) for words[:end] in k lines
        reach: list[dict[int, tuple[float, int]]] = [{0: (0.0, 0)}]
        for line in range(1, line_count + 1):
            last = line == line_count
            current: dict[int, tuple[float, int]] = {}
            for (start, end), width in widths.items():
                if width < lower or start not in reach[line - 1]:
                    continue
                if last and (end != word_count or (not allow_orphan and end - start < 2)):
                    continue
                longest = max(reach[line - 1][start][0], width)
                if end not in current or longest < current[end][0]:
                    current[end] = (longest, start)
            reach.append(current)
        if word_count not in reach[line_count]:
            continue
        segments: list[_Segment] = []
        end = word_count
        for line in range(line_count, 0, -1):
            start = reach[line][end][1]
            segments.append((start, end))
            end = start
        segments.reverse()
        line_widths = [widths[segment] for segment in segments]
        spread = max(line_widths) - min(line_widths)
        if best is None or spread < best[0]:
            best = (spread, segments)
    return best[1] if best else None


def _balance(
    words: list[str], greedy: list[_Segment], widths: dict[_Segment, float]
) -> list[_Segment]:
    count = len(greedy)
    return (
        _best_partition(len(words), count, widths, allow_orphan=False)
        or _best_partition(len(words), count, widths, allow_orphan=True)
        or greedy  # unreachable: the greedy lines are always a valid partition
    )


def wrap_words(text: str, max_width: float, measure: Measure, balanced: bool = False) -> list[str]:
    """Word wrap in logical order. Explicit newlines start new paragraphs.

    Greedy wrapping gives the fewest lines. With `balanced=True`, a paragraph that needs two or
    more lines keeps that line count but its breaks are chosen to minimise the gap between the
    longest and shortest line, never leaving one word alone on the last line if avoidable.
    `measure` returns the drawn width of a logical line (for Persian it measures the shaped
    line). Raises LineTooWideError if a single word does not fit `max_width`.
    """
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        segments = _greedy(words, max_width, measure)
        if balanced and len(segments) >= 2:
            segments = _balance(words, segments, _segment_widths(words, max_width, measure))
        lines.extend(" ".join(words[start:end]) for start, end in segments)
    return lines
