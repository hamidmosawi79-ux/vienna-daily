"""scenes.settings: config/scenes.yaml (Stage 6) and the usable-area rules."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.scenes.settings import (
    DEFAULT_SCENES,
    ScenesConfigError,
    load_scenes_settings,
    parse_scenes_settings,
)

COMMITTED: dict[str, Any] = yaml.safe_load(DEFAULT_SCENES.read_text(encoding="utf-8"))


def with_change(path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(COMMITTED)
    node = data
    *parents, key = path.split(".")
    for part in parents:
        node = node[part]
    node[key] = value
    return data


def test_the_committed_file_loads_with_the_agreed_values() -> None:
    settings = load_scenes_settings()
    assert settings.look_back_days == 30 and settings.warn_below_plans == 7
    assert settings.crop.max_upscale_9x16 == 1.26
    assert (settings.crop.center_bias, settings.crop.fast_motion_penalty) == (1.0, 1.0)
    assert settings.variety.max_same_clip_in_a_row >= 1
    exposure = settings.exposure
    assert (exposure.shadow_margin, exposure.highlight_margin) == (4.0, 4.0)
    assert (exposure.penalty_from, exposure.exclude_blown, exposure.exclude_crushed) == (
        0.005,
        0.02,
        0.05,
    )
    assert settings.scoring.exposure == 2.0
    assert settings.scoring.sun_penalty == 2.0 and settings.sun.exclude_share == 0.25
    assert settings.usable_area_for("DJI_20261130105642_0002_D.MP4").bottom == 0.22
    assert settings.usable_area_for("DJI_20261201121459_0005_D.MP4").bottom == 0.28
    dashboard = settings.usable_area_for(Path("D:/raw/DJI_20261112081549_0010_D.MP4"))
    assert dashboard.bottom == 0.29 and dashboard.rule == "DJI_20261112*"
    assert settings.usable_area_for("DJI_20261112084127_0011_D.MP4").bottom == 0.29


def test_a_clip_without_a_rule_uses_the_whole_frame() -> None:
    area = load_scenes_settings().usable_area_for("DJI_20261110082602_0009_D.MP4")
    assert (area.top, area.bottom, area.left, area.right, area.rule) == (0, 0, 0, 0, None)
    assert area.box(1920, 1080) == (0, 0, 1920, 1080)


def test_the_first_matching_rule_wins_case_insensitive() -> None:
    data = with_change(
        "usable_area",
        [{"pattern": "dji_2026*", "bottom": 0.1}, {"pattern": "DJI_*", "bottom": 0.4, "top": 0.05}],
    )
    settings = parse_scenes_settings(data)
    assert settings.usable_area_for("DJI_20261112_x.MP4").bottom == 0.1
    other = settings.usable_area_for("DJI_20251112_x.MP4")
    assert other.bottom == 0.4 and other.box(3840, 2160) == (0, 108, 3840, 1188)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("look_back_days", -1, "look_back_days"),
        ("look_back_days", "30", "look_back_days"),  # strict: no strings for numbers
        ("look_back_days", True, "look_back_days"),
        ("crop.max_upscale_9x16", 0.9, "max_upscale_9x16"),
        ("crop.max_upscale_9x16", 2.5, "max_upscale_9x16"),
        ("crop.center_bias", -0.1, "center_bias"),
        ("crop.fast_motion_penalty", 11, "fast_motion_penalty"),
        ("analysis.min_shot_seconds", 30, "min_shot_seconds must not be longer"),
        ("faces.exclude_area", 0.01, "exclude_area must not be smaller"),
        ("people.exclude_px", 100, "exclude_px must be above"),
        ("people.min_confidence", 1.0, "min_confidence"),
        ("exposure.penalty_from", 0.03, "penalty_from must be below"),
        ("exposure.exclude_blown", 0, "exclude_blown"),
        ("scoring.calibration", [[0.5, 0.6], [0.4, 0.7]], "must rise strictly"),
        ("scoring.calibration", [[0.5, 0.6, 0.7]], "each calibration anchor"),
        ("scoring.calibration", [[1.0, 0.9]], "must rise strictly"),
        ("analysis.sample_fps", 0, "sample_fps"),
        ("variety.max_same_clip_in_a_row", 0, "max_same_clip_in_a_row"),
        ("usable_area", [{"pattern": "x*", "bottom": 0.5}], "usable_area"),
        ("usable_area", [{"pattern": "x*", "bottm": 0.2}], "bottm"),  # typo: refused
        ("usable_area", [{"pattern": "raw/DJI_*", "bottom": 0.2}], "pattern"),  # no folders
        ("surprise", 1, "surprise"),
    ],
)
def test_bad_values_are_refused_with_the_file_and_key(path: str, value: Any, message: str) -> None:
    with pytest.raises(ScenesConfigError, match=message) as error:
        parse_scenes_settings(with_change(path, value), "config/scenes.yaml")
    assert "config/scenes.yaml" in str(error.value)


def test_a_newer_config_version_and_a_non_mapping_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ScenesConfigError, match="config_version 9"):
        parse_scenes_settings(with_change("config_version", 9))
    with pytest.raises(ScenesConfigError, match="must be a mapping"):
        parse_scenes_settings([1, 2])
    missing = tmp_path / "scenes.yaml"
    with pytest.raises(ScenesConfigError):
        load_scenes_settings(missing)
