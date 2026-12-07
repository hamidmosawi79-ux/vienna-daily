"""contracts.scenes: the shot plan render reads, and its decision."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from ingest_fakes import PROBE_1080P

from vienna_daily.contracts import ContractError, ShotPlan, ShotPlanDecision, validate
from vienna_daily.ingest.probe import parse_probe

INFO_4K = parse_probe(PROBE_1080P).model_copy(
    update={"width": 3840, "height": 2160, "fps": 119.88, "duration": 1535.9, "rotation": -180}
)
SHA = "a" * 64


def shot(
    sid: str, start: float, crop_9x16: dict[str, Any] | None, profiles: list[str]
) -> dict[str, Any]:
    return {
        "id": sid,
        "clip": "D:/raw/DJI_0010.MP4",
        "start": start,
        "end": start + 6.0,
        "scores": {
            "sharpness": 0.8,
            "brightness": 0.7,
            "motion": 0.5,
            "face_penalty": 0.0,
            "total": 2.0,
        },
        "face_closeup": False,
        "crop_16x9": {"x": 0, "y": 0, "width": 2726, "height": 1534, "upscale": 0.704},
        "crop_9x16": crop_9x16,
        "audio_lufs": -23.5,
        "profiles": profiles,
    }


CROP_9X16 = {"x": 1300, "y": 0, "width": 862, "height": 1534, "upscale": 1.252}


def plan() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "date": "2026-12-10",
        "created_at": "2026-12-06T18:00:00+01:00",
        "code": "abc123",
        "config_sha256": SHA,
        "versions": {"analysis": "1", "numpy": "2.5.5", "opencv": "5.1.0"},
        "clips": [
            {
                "path": "D:/raw/DJI_0010.MP4",
                "fingerprint": "f" * 64,
                "info": json.loads(INFO_4K.model_dump_json()),
                "upright_width": 3840,
                "upright_height": 2160,
                "usable_area": {
                    "top": 0, "bottom": 0.29, "left": 0, "right": 0, "rule": "DJI_20261112*"
                },
                "unused_seconds": 1400.0,
                "notes": [],
            }
        ],
        "shots": [
            shot("s001", 10.0, CROP_9X16, ["long_16x9", "vertical_9x16"]),
            shot("s002", 40.0, None, ["long_16x9"]),
        ],
        "profiles": {
            "long_16x9": {
                "width": 1920, "height": 1080, "shots": ["s001", "s002"], "seconds": 12.0
            },
            "vertical_9x16": {"width": 1080, "height": 1920, "shots": ["s001"], "seconds": 6.0},
        },
        "warnings": [],
    }  # fmt: skip


def test_a_good_plan_validates() -> None:
    parsed = validate(ShotPlan, plan(), "plan")
    assert parsed.shots[0].seconds == 6.0
    assert parsed.shots[0].crop_9x16 is not None and parsed.shots[0].crop_9x16.upscale > 1.0
    area = parsed.clips[0].usable_area.box(3840, 2160)
    assert area == (0, 0, 3840, 1534)  # the dashboard (bottom 29 %) is left out


def change(path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(plan())
    node: Any = data
    *parents, key = path.split(".")
    for part in parents:
        node = node[int(part)] if part.isdigit() else node[part]
    node[int(key) if key.isdigit() else key] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("shots.0.crop_16x9.upscale", 1.01, "16:9 must never upscale"),
        ("shots.0.crop_9x16.y", 10, "9:16 crop is outside the usable area"),  # into the dashboard
        ("shots.0.crop_9x16.x", 3000, "9:16 crop is outside"),
        ("shots.0.end", 5.0, "is not after start"),
        ("shots.0.end", 1600.0, "is not inside its clip"),
        ("shots.0.start", 1535.9, "is not after start|is not inside"),
        ("shots.0.clip", "D:/raw/other.MP4", "is not in clips"),
        ("shots.1.id", "s001", "used twice"),
        ("shots.1.profiles", ["long_16x9", "square"], "unknown profiles"),
        ("profiles.long_16x9.seconds", 13.0, "not the sum"),
        ("profiles.long_16x9.shots", ["s001", "s009"], "unknown shots"),
        ("shots.1.profiles", ["long_16x9", "vertical_9x16"], "do not match the picks"),
        ("shots.0.profiles", ["long_16x9"], "do not match the picks"),
        ("profiles.long_16x9.shots", ["s001", "s001"], "listed twice"),
        ("profiles.vertical_9x16.shots", [], "shots"),
        # the stored upscale must be what the profile really needs (1080 / 1534 = 0.704)
        ("shots.0.crop_16x9.upscale", 1.0, "is really 0.7040"),
        ("shots.0.crop_9x16.upscale", 1.1, "is really 1.2516"),
        ("shots.0.crop_16x9.height", 1000, "is not 1920:1080"),  # wrong aspect: would stretch
        ("shots.0.crop_9x16.width", 1080, "is not 1080:1920"),
        ("clips.0.upright_width", 2160, "does not match 3840x2160 rotated -180"),
        ("shots.0.crop_9x16.upscale", 2.5, "crop_9x16"),
        ("shots.0.id", "shot1", "id"),
        ("date", "2026-02-30", "date"),
        ("config_sha256", "nope", "config_sha256"),
    ],
)
def test_broken_plans_are_refused(path: str, value: Any, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        validate(ShotPlan, change(path, value), "plan")


def test_a_vertical_profile_needs_9x16_crops() -> None:
    data = plan()
    data["shots"][1]["profiles"] = ["long_16x9", "vertical_9x16"]
    data["profiles"]["vertical_9x16"] = {
        "width": 1080,
        "height": 1920,
        "shots": ["s001", "s002"],
        "seconds": 12.0,
    }
    with pytest.raises(ContractError, match="has no 9:16 crop"):
        validate(ShotPlan, data, "plan")


def test_clips_and_profile_names_are_checked() -> None:
    data = plan()
    data["clips"].append(copy.deepcopy(data["clips"][0]))
    with pytest.raises(ContractError, match="listed twice"):
        validate(ShotPlan, data, "plan")
    data = plan()
    data["profiles"]["Bad Name"] = data["profiles"].pop("long_16x9")
    data["shots"][0]["profiles"] = ["Bad Name", "vertical_9x16"]
    data["shots"][1]["profiles"] = ["Bad Name"]
    with pytest.raises(ContractError, match="not valid"):
        validate(ShotPlan, data, "plan")


def test_an_old_plan_without_a_version_is_upgraded_and_a_decision_validates() -> None:
    data = plan()
    del data["schema_version"]
    assert validate(ShotPlan, data, "plan").schema_version == 2
    decision = validate(
        ShotPlanDecision,
        {
            "date": "2026-12-10", "plan_sha256": SHA, "decision": "approved",
            "decided_at": "2026-12-06T19:00:00+01:00",
        },
        "decision",
    )  # fmt: skip
    assert decision.note == ""
    with pytest.raises(ContractError, match="decision"):
        validate(ShotPlanDecision, {**decision.model_dump(), "decision": "maybe"}, "decision")


def test_a_90_degree_clip_has_its_upright_size_turned() -> None:
    data = plan()
    data["clips"][0]["info"]["rotation"] = 90
    with pytest.raises(ContractError, match="does not match"):
        validate(ShotPlan, data, "plan")
    data["clips"][0]["upright_width"], data["clips"][0]["upright_height"] = 2160, 3840
    data["clips"][0]["usable_area"]["bottom"] = 0
    with pytest.raises(ContractError, match="outside the usable area"):
        validate(ShotPlan, data, "plan")  # the old crops no longer fit this frame: refused


def test_profiles_of_one_orientation_share_one_size() -> None:
    data = plan()
    data["profiles"]["preview_16x9"] = {
        "width": 1280, "height": 720, "shots": ["s002"], "seconds": 6.0
    }  # fmt: skip
    data["shots"][1]["profiles"] = ["long_16x9", "preview_16x9"]
    with pytest.raises(ContractError, match="another size"):
        validate(ShotPlan, data, "plan")


def test_a_version_1_plan_has_no_time_of_day_and_a_v2_plan_never_mixes() -> None:
    old = validate(ShotPlan, plan(), "plan")
    assert old.schema_version == 2 and old.time_of_day is None
    assert all(c.time_of_day is None for c in old.clips)
    assert all(s.scores.exposure is None for s in old.shots)
    data = plan()
    data["schema_version"] = 2
    data["time_of_day"] = "day"
    for clip in data["clips"]:
        clip["time_of_day"] = "day"
    assert validate(ShotPlan, data, "plan").time_of_day == "day"
    data["clips"][0]["time_of_day"] = "night"
    with pytest.raises(ContractError, match="a night clip in a day plan"):
        validate(ShotPlan, data, "plan")
