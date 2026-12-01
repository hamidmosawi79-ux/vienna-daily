"""Tests for vienna_daily.overlay: brand.yaml, Persian shaping, wrapping and rendering.

Golden images live in tests/golden/. After an intended visual change, regenerate them with
    $env:VIENNA_UPDATE_GOLDEN = "1"; .venv\\Scripts\\python.exe -m pytest tests/test_overlay.py
then look at every changed PNG before committing.
"""

from __future__ import annotations

import os
import unicodedata
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.overlay import (
    Brand,
    BrandError,
    OverlayError,
    OverlaySpec,
    TextTooLongError,
    load_brand,
    render_overlay,
    save_png,
    shape_persian_line,
    to_png_bytes,
    wrap_words,
)
from vienna_daily.overlay.brand import DEFAULT_BRAND
from vienna_daily.overlay.text import ZWNJ, LineTooWideError

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE_GOLDEN = os.environ.get("VIENNA_UPDATE_GOLDEN") == "1"

TAGLINE = "اتریش از نگاه ما"

SAMPLES_FILE = Path(__file__).parent / "overlay_samples.yaml"


def _load_samples() -> dict[str, OverlaySpec]:
    data = yaml.safe_load(SAMPLES_FILE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return {name: OverlaySpec(**fields) for name, fields in data.items()}


SAMPLES = _load_samples()
LONG_EN = SAMPLES["long"].english
LONG_FA = SAMPLES["long"].persian
TOO_LONG = OverlaySpec(english=" ".join([LONG_EN] * 6), persian=" ".join([LONG_FA] * 6))


@pytest.fixture(scope="module")
def brand() -> Brand:
    return load_brand()


@pytest.fixture(scope="module")
def rendered(brand: Brand) -> dict[str, Image.Image]:
    return {name: render_overlay(spec, brand) for name, spec in SAMPLES.items()}


# ---------------------------------------------------------------- brand.yaml validation


def _brand_data() -> dict[str, Any]:
    data = yaml.safe_load(DEFAULT_BRAND.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _write_brand(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "brand.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_default_brand_is_valid(brand: Brand) -> None:
    assert (brand.canvas_width, brand.canvas_height) == (1080, 1920)
    assert brand.safe_rect == (90, 250, 990, 1520)
    assert brand.handle == "@wien.vibs"
    assert brand.tagline_fa == TAGLINE
    assert brand.font_latin.name == "Montserrat-Bold.ttf"
    assert brand.font_persian.name == "Vazirmatn-Bold.ttf"
    assert brand.colors.gold == (255, 215, 0)
    assert brand.colors.white == (255, 255, 255)
    assert brand.colors.handle == (0xB4, 0xA0, 0x00)
    assert brand.colors.source == (200, 200, 200)
    assert brand.colors.text_box == (0, 0, 0, 170)
    assert brand.body_font_size.sizes()[0] == 52
    assert brand.body_font_size.sizes()[-1] == 30


def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = data
    for part in parents:
        node = node[part]
    if value is _DELETE:
        del node[last]
    else:
        node[last] = value


_DELETE = object()


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("colors.gold", "#FFD70", "hex colour"),
        ("colors.white", "white", "hex colour"),
        ("colors.handle", "#GGGGGG", "hex colour"),
        ("colors.text_box.color", 123, "hex colour"),
        ("colors.text_box.alpha", 256, "between 0 and 255"),
        ("colors.text_box.alpha", -1, ">= 0"),
        ("canvas.width", 0, ">= 1"),
        ("canvas.height", "1920", "must be an integer"),
        ("canvas.width", True, "must be an integer"),
        ("safe_zone.top", -5, ">= 0"),
        ("safe_zone.left", 1000, "no room inside the canvas"),
        ("safe_zone.bottom", 1700, "no room inside the canvas"),
        ("fonts.latin", "assets/fonts/Missing.ttf", "not found"),
        ("fonts.persian", "", "non-empty string"),
        ("handle", "  ", "non-empty string"),
        ("tagline_fa", _DELETE, "Missing required brand setting 'tagline_fa'"),
        ("body_font_size.step", 0, ">= 1"),
        ("body_font_size.minimum", 60, "minimum <= start"),
        ("body_font_size.step", 4, "whole steps"),
        ("layout.title_size", 0, ">= 1"),
        ("layout.line_spacing", 0, "positive number"),
        ("layout.line_spacing", "wide", "positive number"),
        ("layout.box_padding", -1, ">= 0"),
        ("layout", [1, 2], "must be a mapping"),
        ("colors", _DELETE, "Missing required brand setting 'colors'"),
    ],
)
def test_invalid_brand_is_rejected(tmp_path: Path, dotted: str, value: Any, message: str) -> None:
    data = _brand_data()
    _set(data, dotted, value)
    with pytest.raises(BrandError, match=message):
        load_brand(_write_brand(tmp_path, data), project_root=PROJECT_ROOT)


def test_brand_file_errors(tmp_path: Path) -> None:
    with pytest.raises(BrandError, match="not found"):
        load_brand(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("canvas: [unclosed", encoding="utf-8")
    with pytest.raises(BrandError, match="Invalid YAML"):
        load_brand(bad)
    with pytest.raises(BrandError, match="mapping at the top level"):
        load_brand(_write_brand(tmp_path, ["not", "a", "mapping"]))


def test_absolute_font_paths_are_kept(tmp_path: Path) -> None:
    data = _brand_data()
    for key in ("latin", "persian"):
        data["fonts"][key] = str(PROJECT_ROOT / data["fonts"][key])
    brand = load_brand(_write_brand(tmp_path, data), project_root=tmp_path)
    assert brand.font_latin == PROJECT_ROOT / "assets" / "fonts" / "Montserrat-Bold.ttf"
    # The relative Persian path now resolves against tmp_path, where no font exists.
    data["fonts"]["persian"] = "assets/fonts/Vazirmatn-Bold.ttf"
    with pytest.raises(BrandError, match=r"fonts\.persian"):
        load_brand(_write_brand(tmp_path, data), project_root=tmp_path)


# ---------------------------------------------------------------- shaping and wrapping


def _is_presentation_form(char: str) -> bool:
    return "\ufb50" <= char <= "\ufdff" or "\ufe70" <= char <= "\ufeff"


def test_shaping_joins_letters_and_is_not_plain_reversal() -> None:
    shaped = shape_persian_line(TAGLINE)
    assert shaped != TAGLINE[::-1]
    assert sum(_is_presentation_form(c) for c in shaped) >= 10
    # Joined (initial/medial/final) forms, not only isolated letters.
    names = [unicodedata.name(c) for c in shaped if _is_presentation_form(c)]
    assert any("INITIAL" in n for n in names)
    assert any("MEDIAL" in n for n in names)
    assert any("FINAL" in n for n in names)
    # Visual (RTL) order: the first logical word is drawn last, i.e. on the right.
    assert shaped.split(" ")[-1] == shape_persian_line("اتریش")


def test_shaping_keeps_zwnj_and_breaks_the_join() -> None:
    shaped = shape_persian_line("می‌شود")
    assert ZWNJ in shaped
    zwnj_at = shaped.index(ZWNJ)
    # Visual (RTL) order: the logical letter BEFORE the ZWNJ sits to its right (index + 1),
    # the letter AFTER it sits to its left (index - 1). No join may cross the ZWNJ.
    before = unicodedata.name(shaped[zwnj_at + 1])
    after = unicodedata.name(shaped[zwnj_at - 1])
    assert "YEH" in before and ("FINAL" in before or "ISOLATED" in before)
    assert "SHEEN" in after and ("INITIAL" in after or "ISOLATED" in after)


def test_shaping_keeps_latin_and_digits_in_reading_order() -> None:
    shaped = shape_persian_line("کاخ Schönbrunn در سال 1743 بازسازی شد.")
    assert "Schönbrunn" in shaped
    assert "1743" in shaped
    # RTL: the later number appears to the left of the earlier Latin word.
    assert shaped.index("1743") < shaped.index("Schönbrunn")
    # Wrapped line starting with a Latin word must still be laid out right-to-left.
    starts_latin = shape_persian_line("Schönbrunn در وین")
    assert starts_latin.endswith("Schönbrunn")


def test_wrap_keeps_logical_word_order(brand: Brand) -> None:
    from vienna_daily.overlay.render import _load_font

    font = _load_font(brand.font_persian, 40)
    lines = wrap_words(LONG_FA, 600, lambda line: font.getlength(shape_persian_line(line)))
    assert len(lines) > 3
    assert " ".join(lines).split() == LONG_FA.split()
    for line in lines:
        assert font.getlength(shape_persian_line(line)) <= 600
    # Wrapping happened BEFORE shaping: every line is still plain logical-order text.
    assert not any(_is_presentation_form(c) for line in lines for c in line)


def test_wrap_rules() -> None:
    measure = len  # 1 px per character
    assert wrap_words("aa bb cc", 5, measure) == ["aa bb", "cc"]
    assert wrap_words("aa\nbb cc", 10, measure) == ["aa", "bb cc"]
    assert wrap_words("  ", 10, measure) == []
    with pytest.raises(LineTooWideError):
        wrap_words("short enormousword", 5, measure)


# ---------------------------------------------------------------- rendering


def test_canvas_is_transparent_rgba(brand: Brand, rendered: dict[str, Image.Image]) -> None:
    for image in rendered.values():
        assert image.mode == "RGBA"
        assert image.size == (brand.canvas_width, brand.canvas_height)
        assert image.getpixel((0, 0)) == (0, 0, 0, 0)


@pytest.mark.parametrize("name", list(SAMPLES))
def test_everything_stays_inside_safe_zone(
    name: str, brand: Brand, rendered: dict[str, Image.Image]
) -> None:
    bbox = rendered[name].getchannel("A").getbbox()
    assert bbox is not None
    left, top, right, bottom = brand.safe_rect
    assert bbox[0] >= left and bbox[1] >= top
    assert bbox[2] <= right and bbox[3] <= bottom


def test_english_and_persian_share_one_font_size(brand: Brand) -> None:
    from vienna_daily.overlay.render import _body_blocks

    blocks = _body_blocks(SAMPLES["long"], brand, 40, 800)
    assert blocks[0].font.size == blocks[1].font.size == 40
    assert blocks[0].font.path != blocks[1].font.path


def test_long_text_shrinks_but_stays_at_or_above_minimum(
    brand: Brand, rendered: dict[str, Image.Image]
) -> None:
    # Long text must be at least as tall in total as short text, yet still fit.
    def height(name: str) -> int:
        bbox = rendered[name].getchannel("A").getbbox()
        assert bbox is not None
        return bbox[3] - bbox[1]

    assert height("long") > height("short")


def test_too_long_text_raises_clear_error(brand: Brand) -> None:
    with pytest.raises(TextTooLongError, match="minimum font size 30px"):
        render_overlay(TOO_LONG, brand)


def test_single_word_wider_than_safe_zone_raises(brand: Brand) -> None:
    spec = OverlaySpec(english="W" * 60, persian="وین")
    with pytest.raises(TextTooLongError, match="minimum font size"):
        render_overlay(spec, brand)


def test_too_wide_title_raises(brand: Brand) -> None:
    spec = OverlaySpec(title="VIENNA " * 10, english="Hi.", persian="سلام.")
    with pytest.raises(TextTooLongError, match="title"):
        render_overlay(spec, brand)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (OverlaySpec(english=" ", persian="سلام"), "english"),
        (OverlaySpec(english="Hi", persian=""), "persian"),
        (OverlaySpec(english="Hi", persian="سلام", title=" "), "title"),
        (OverlaySpec(english="Hi", persian="سلام", source=""), "source"),
    ],
)
def test_empty_text_is_rejected(brand: Brand, spec: OverlaySpec, message: str) -> None:
    with pytest.raises(OverlayError, match=message):
        render_overlay(spec, brand)


def test_output_is_deterministic(brand: Brand) -> None:
    first = to_png_bytes(render_overlay(SAMPLES["mixed"], brand))
    second = to_png_bytes(render_overlay(SAMPLES["mixed"], brand))
    assert first == second


def test_save_png_writes_identical_bytes(tmp_path: Path, rendered: dict[str, Image.Image]) -> None:
    path = save_png(rendered["short"], tmp_path / "nested" / "short.png")
    assert path.read_bytes() == to_png_bytes(rendered["short"])
    with Image.open(BytesIO(path.read_bytes())) as reopened:
        assert reopened.size == rendered["short"].size


@pytest.mark.parametrize("name", list(SAMPLES))
def test_matches_golden_image(name: str, rendered: dict[str, Image.Image]) -> None:
    golden = GOLDEN_DIR / f"overlay_{name}.png"
    actual = to_png_bytes(rendered[name])
    if UPDATE_GOLDEN:
        save_png(rendered[name], golden)
    assert golden.is_file(), f"Missing golden image {golden}; see module docstring"
    assert actual == golden.read_bytes(), f"{golden.name} differs from the rendered overlay"
