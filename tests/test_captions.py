"""The two-line captions (overlay/captions.py)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PIL import Image

from vienna_daily.overlay import captions
from vienna_daily.overlay.brand import Brand, SafeZone, load_brand
from vienna_daily.overlay.captions import caption_parts, render_captions, split_line
from vienna_daily.overlay.render import OverlayError, OverlaySpec, TextTooLongError

FACT = OverlaySpec(
    english="Vienna's tap water reaches the city from alpine springs without any pumps, and "
    "power plants along the way generate about 65 million kilowatt-hours of electricity a year.",
    persian="آب لوله‌کشی وین بدون هیچ پمپی از چشمه‌های آلپ به شهر می‌رسد و نیروگاه‌های مسیر آن "
    "سالانه حدود 65 میلیون کیلووات‌ساعت برق تولید می‌کنند.",
    source="Source: wien.gv.at",
)
SHORT = OverlaySpec(english="Trams run daily.", persian="ترامواها هر روز کار می‌کنند.")


def canvas(width: int, height: int, zone: tuple[int, int, int, int]) -> Brand:
    return replace(
        load_brand(), canvas_width=width, canvas_height=height, safe_zone=SafeZone(*zone)
    )


WIDE = canvas(1920, 1080, (54, 54, 96, 96))
TALL = canvas(1080, 1920, (250, 480, 90, 160))
BRANDS = pytest.mark.parametrize("brand", [WIDE, TALL], ids=["wide", "tall"])


@BRANDS
def test_no_word_of_the_fact_is_lost(brand: Brand) -> None:
    parts = caption_parts(FACT, brand)
    assert " ".join(p.english for p in parts) == FACT.english
    assert " ".join(p.persian for p in parts) == FACT.persian.replace("65", "۶۵")


@BRANDS
def test_parts_do_not_break_inside_an_english_phrase(brand: Brand) -> None:
    parts = caption_parts(FACT, brand)
    assert 2 <= len(parts) <= 7
    assert not [p.english for p in parts[:-1] if captions._is_open(p.english.split()[-1])]


def test_a_short_text_is_one_part() -> None:
    assert len(caption_parts(SHORT, TALL)) == 1


def test_split_line_prefers_pauses_and_keeps_numbers_with_their_unit() -> None:
    found = split_line("one two, three four", 2, 100, len)
    assert found is not None
    assert found[1] == ["one two,", "three four"]
    found = split_line("they make 65 cakes daily", 2, 100, len)
    assert found is not None
    assert not found[1][0].endswith("65")
    assert split_line("too few", 3, 100, len) is None
    assert split_line("unbreakable", 1, 5, len) is None


@BRANDS
def test_the_box_stays_in_place_and_inside_the_safe_zone(brand: Brand) -> None:
    images = render_captions(FACT, brand)
    boxes = {image.getchannel("A").getbbox() for image in images}
    assert len(boxes) == 1
    box = boxes.pop()
    assert box is not None
    left, top, right, bottom = brand.safe_rect
    assert left <= box[0]
    assert top <= box[1]
    assert box[2] <= right
    assert box[3] <= bottom


def rows(image: Image.Image, color: tuple[int, int, int]) -> list[int]:
    data = image.convert("RGBA")
    solid = Image.new("RGBA", data.size, (*color, 255))
    pixels, wanted = data.load(), solid.getpixel((0, 0))
    assert pixels is not None
    return [y for y in range(data.height) if any(pixels[x, y] == wanted for x in range(data.width))]


def test_english_is_white_above_gold_persian() -> None:
    image = render_captions(SHORT, TALL)[0]
    white = rows(image, load_brand().captions.english)
    gold = rows(image, load_brand().captions.persian)
    assert white
    assert gold
    assert max(white) < min(gold)


def test_what_cannot_be_drawn_is_refused() -> None:
    with pytest.raises(OverlayError, match="must not be empty"):
        render_captions(OverlaySpec(english=" ", persian="آب"), TALL)
    with pytest.raises(TextTooLongError, match="cannot be cut"):
        render_captions(OverlaySpec(english="W" * 60, persian="آب"), TALL)
    with pytest.raises(TextTooLongError, match="wider than the safe zone"):
        render_captions(replace(SHORT, source="Source: " + "w" * 90), TALL)
    with pytest.raises(TextTooLongError, match="taller than the safe zone"):
        render_captions(SHORT, canvas(1080, 700, (250, 300, 90, 160)))
