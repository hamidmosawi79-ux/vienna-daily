"""Stage 5.5 item 3: every config file is versioned and strict (unknown keys are errors)."""

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.content.settings import (
    DEFAULT_CONTENT,
    DEFAULT_TOPICS,
    ContentConfigError,
    load_topics,
    parse_content_settings,
    parse_topics,
)
from vienna_daily.core.config import DEFAULT_SETTINGS, PROJECT_ROOT
from vienna_daily.core.config_schema import SCHEMAS, VERSION_KEY, check_keys, read_yaml, upgrade
from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.settings import DEFAULT_INGEST, parse_ingest_settings
from vienna_daily.overlay.brand import DEFAULT_BRAND, BrandError, load_brand

CONFIG_DIR = PROJECT_ROOT / "config"


def real(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_every_config_file_has_a_schema_and_the_current_version() -> None:
    files = {schema.file for schema in SCHEMAS.values()}
    assert files == {p.name for p in CONFIG_DIR.glob("*.yaml")}
    for schema in SCHEMAS.values():
        assert real(CONFIG_DIR / schema.file)[VERSION_KEY] == schema.current
        assert set(schema.migrations) == set(range(schema.current))


def test_upgrade_strips_the_version_key() -> None:
    assert upgrade("ingest", {VERSION_KEY: 1, "a": 1}, ValueError) == {"a": 1}


def test_upgrade_warns_for_an_old_version(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert upgrade("topics", {"a": 1}, ValueError) == {"a": 1}
    assert "topics.yaml is config_version 0; read as version 1" in caplog.text


def test_brand_version_1_gets_the_shipped_captions() -> None:
    shipped = real(DEFAULT_BRAND)
    old = {k: v for k, v in shipped.items() if k != "captions"} | {VERSION_KEY: 1}
    assert upgrade("brand", old, ValueError)["captions"] == shipped["captions"]


def test_upgrade_refuses_a_newer_version() -> None:
    with pytest.raises(ValueError, match=r"topics\.yaml is config_version 9"):
        upgrade("topics", {VERSION_KEY: 9}, ValueError)


def test_settings_migration_leaves_a_broken_paths_entry_to_the_parser() -> None:
    assert upgrade("settings", {"paths": None}, ValueError) == {"paths": None}


def test_check_keys_lists_every_unknown_key() -> None:
    with pytest.raises(ValueError, match=r"Unknown x setting 'p\.b', 'p\.c' \(allowed here: a\)"):
        check_keys({"a": 1, "c": 2, "b": 3}, ("a",), "p.", ValueError, "x")


def test_read_yaml_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Thing file not found"):
        read_yaml(tmp_path / "none.yaml", "Thing", ValueError)
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        read_yaml(bad, "Thing", ValueError)
    bad.write_text("- a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping at the top level"):
        read_yaml(bad, "Thing", ValueError)


Parse = Callable[[Mapping[str, Any]], object]


@pytest.mark.parametrize(
    ("path", "parse", "error", "section", "message"),
    [
        (DEFAULT_INGEST, parse_ingest_settings, IngestConfigError, None, "ingest setting 'typo'"),
        (DEFAULT_INGEST, parse_ingest_settings, IngestConfigError, "proxy", "'proxy.typo'"),
        (DEFAULT_CONTENT, parse_content_settings, ContentConfigError, None, "content setting"),
        (DEFAULT_CONTENT, parse_content_settings, ContentConfigError, "retries", "'retries.typo'"),
        (DEFAULT_CONTENT, parse_content_settings, ContentConfigError, "models", "'models.typo'"),
    ],
)
def test_unknown_keys_are_errors(
    path: Path, parse: Parse, error: type[Exception], section: str | None, message: str
) -> None:
    data = real(path)
    assert parse(data)  # the real file is valid
    (data[section] if section else data)["typo"] = 1
    with pytest.raises(error, match=message):
        parse(data)


@pytest.mark.parametrize("section", [None, "canvas", "colors", "colors.text_box", "layout"])
def test_unknown_brand_keys_are_errors(tmp_path: Path, section: str | None) -> None:
    data = real(DEFAULT_BRAND)
    node = data
    for part in (section or "").split(".") if section else []:
        node = node[part]
    node["typo"] = 1
    brand = tmp_path / "brand.yaml"
    brand.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    where = f"{section}." if section else ""
    with pytest.raises(BrandError, match=rf"Unknown brand setting '{where}typo'"):
        load_brand(brand)


def test_real_files_load_and_topics_ignore_the_version_key() -> None:
    assert load_brand(DEFAULT_BRAND)
    categories = load_topics(DEFAULT_TOPICS)
    assert VERSION_KEY not in {c.name for c in categories}
    assert len(categories) == len(real(DEFAULT_TOPICS)) - 1


def test_version_0_files_still_load() -> None:
    """Files written before Stage 5.5 (no config_version) are read as version 1."""
    for path, parse in (
        (DEFAULT_INGEST, parse_ingest_settings),
        (DEFAULT_CONTENT, parse_content_settings),
        (DEFAULT_TOPICS, parse_topics),
    ):
        data = real(path)
        del data[VERSION_KEY]
        assert parse(data)
    assert real(DEFAULT_SETTINGS)[VERSION_KEY] == 1


def test_privacy_version_1_gets_the_head_fallback_and_head_size_flags() -> None:
    old = {"config_version": 1, "fallback": {"margin": 0.7},
           "proof": {"min_person_px": 40, "min_head_cover": 0.5}}  # fmt: skip
    new = upgrade("privacy", old, ValueError)
    assert new["fallback"] == {"head_min_cover": 0.5, "margin": 0.7}
    assert new["proof"] == {"min_head_px": 18, "track_iou": 0.3, "track_gap": 4,
                            "min_head_cover": 0.5}  # fmt: skip
    broken: dict[str, Any] = {"config_version": 1, "fallback": None, "proof": {}}
    assert upgrade("privacy", broken, ValueError) == {
        "enabled": True, "fallback": None, "proof": {}}  # fmt: skip


def test_privacy_version_2_flags_near_misses() -> None:
    old = {"config_version": 2, "detection": {"face_min_confidence": 0.35},
           "proof": {"min_head_px": 18, "min_head_cover": 0.5}}  # fmt: skip
    new = upgrade("privacy", old, ValueError)
    assert new["detection"] == {"face_flag_min": 0.2, "person_flag_min": 0.2,
                                "face_min_confidence": 0.35}  # fmt: skip
    assert new["proof"] == {"min_head_cover": 0.5}
    broken: dict[str, Any] = {"config_version": 2, "detection": None, "proof": {}}
    assert upgrade("privacy", broken, ValueError) == {
        "enabled": True, "detection": None, "proof": {}}  # fmt: skip


def test_privacy_version_2_flag_minimums_never_exceed_old_thresholds() -> None:
    old = {"config_version": 2, "detection": {"face_min_confidence": 0.15,
           "object_min_confidence": 0.1}, "proof": {}}  # fmt: skip
    new = upgrade("privacy", old, ValueError)
    assert new["detection"]["face_flag_min"] == 0.15
    assert new["detection"]["person_flag_min"] == 0.1


def test_privacy_version_3_gets_plausible_sizes_and_a_plate_margin() -> None:
    old = {"config_version": 3, "blur": {"dilate": 0.4}}
    new = upgrade("privacy", old, ValueError)
    assert new["plausible"]["face_big_confidence"] == 0.6
    assert new["blur"] == {"plate_dilate": 0.2, "plate_min_pad_px": 6, "zone_dilate": 0.05,
                           "dilate": 0.4}  # fmt: skip
    assert upgrade("privacy", {"config_version": 3, "blur": None}, ValueError) == {
        "enabled": True, "blur": None}  # fmt: skip


def test_privacy_version_5_gets_fewer_plate_zones() -> None:
    old = {"config_version": 5, "need": {"vehicle_min_px": 100, "face_min_px": 24},
           "fallback": {"plate_keep_confidence": 0.6, "head_share": 0.22}}  # fmt: skip
    new = upgrade("privacy", old, ValueError)
    assert new["need"] == {"vehicle_min_px": 140, "face_min_px": 24}
    assert new["fallback"] == {"plate_keep_confidence": 0.45, "head_share": 0.22}
    own = {"config_version": 5, "need": {"vehicle_min_px": 90},
           "fallback": {"plate_keep_confidence": 0.7}}  # fmt: skip
    kept = upgrade("privacy", own, ValueError)  # values the user chose are kept
    assert kept["need"] == {"vehicle_min_px": 90}
    assert kept["fallback"] == {"plate_keep_confidence": 0.7}
    assert upgrade("privacy", {"config_version": 5, "need": None}, ValueError) == {
        "enabled": True, "need": None}  # fmt: skip


def test_privacy_version_4_gets_the_output_size_policy() -> None:
    old = {
        "config_version": 4,
        "detection": {"face_flag_min": 0.2},
        "need": {"min_face_px": 12, "min_plate_height_px": 10},
        "plausible": {"face_big_px": 60},
        "fallback": {"margin": 0.7, "person_face_ratio": 0.085, "head_min_cover": 0.5,
                     "head_share": 0.22, "plate_zone": [0.05, 0.35, 0.95, 1.0]},
        "blur": {"dilate": 0.3, "zone_dilate": 0.05},
        "check": {"min_recall_face": 0.93, "min_cover": 0.95},
    }  # fmt: skip
    new = upgrade("privacy", old, ValueError)
    assert new["need"]["face_min_px"] == 24 and new["accept"]["face_alone"] == 0.75
    assert "plausible" not in new
    assert new["fallback"] == {
        "head_share": 0.22,
        "plate_zone": [0.0, 0.33, 1.0, 0.9],
        "bust_head": 0.6,
        "same_vehicle_iou": 0.6,
    }
    assert new["check"] == {"min_recall_face": 0.95, "min_cover": 0.95}
    assert new["blur"] == {"head_dilate": 0.25, "dilate": 0.3}
    strict = upgrade("privacy", {**old, "check": {"min_recall_face": 0.97}}, ValueError)
    assert strict["check"]["min_recall_face"] == 0.97  # never lowered
    shipped = yaml.safe_load((PROJECT_ROOT / "config" / "privacy.yaml").read_text("utf-8"))
    assert new["need"] == shipped["need"] and new["accept"] == shipped["accept"]


def test_an_older_privacy_file_keeps_the_blur_on() -> None:
    assert upgrade("privacy", {"config_version": 6}, ValueError) == {"enabled": True}
    off = {"config_version": 7, "enabled": False}
    assert upgrade("privacy", off, ValueError) == {"enabled": False}
