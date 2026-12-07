"""Load and validate config/scenes.yaml (Stage 6) into a typed, read-only object."""

from __future__ import annotations

from fnmatch import fnmatch
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vienna_daily.contracts import UsableArea
from vienna_daily.contracts.base import describe_errors
from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import read_yaml, upgrade

DEFAULT_SCENES = PROJECT_ROOT / "config" / "scenes.yaml"
NO_RULE = "no usable-area rule"


class ScenesConfigError(Exception):
    """config/scenes.yaml is missing, unreadable or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Analysis(_Strict):
    sample_fps: float = Field(gt=0, le=30)
    scene_threshold: float = Field(gt=0, lt=1)
    window_seconds: float = Field(gt=0, le=60)
    window_step_seconds: float = Field(gt=0, le=60)
    min_shot_seconds: float = Field(gt=0, le=60)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_shot_seconds > self.window_seconds:
            raise ValueError("min_shot_seconds must not be longer than window_seconds")
        return self


class Scoring(_Strict):
    sharpness: float = Field(ge=0, le=10)
    brightness: float = Field(ge=0, le=10)
    motion: float = Field(ge=0, le=10)
    face_penalty: float = Field(ge=0, le=10)
    exposure: float = Field(default=0.0, ge=0, le=10)  # weight of the exposure part score
    sun_penalty: float = Field(default=0.0, ge=0, le=10)  # x the share of samples with the sun
    person_penalty: float = Field(default=0.0, ge=0, le=10)  # x the person penalty (framing)
    # (raw weighted mean, total) anchors of a monotone piecewise-linear map (analysis.py);
    # empty: the total is the raw weighted mean
    calibration: list[list[float]] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _check_calibration(self) -> Self:
        points = [(0.0, 0.0), *(tuple(a) for a in self.calibration), (1.0, 1.0)]
        if any(len(p) != 2 for p in points):
            raise ValueError("each calibration anchor is [raw, total]")
        if any(not (a[0] < b[0] and a[1] < b[1]) for a, b in pairwise(points)):
            raise ValueError("calibration anchors must rise strictly, inside 0..1")
        return self


class Exposure(_Strict):
    """Crushed shadows and blown highlights, measured on the proxy's raw luma (Y plane).

    The margins are in 8-bit codes of LIMITED (TV) range, where black is 16 and white 235: a
    pixel at or below 16 + shadow_margin counts as crushed, at or above 235 - highlight_margin
    as blown. A full-range proxy uses the same margins scaled to 0..255 (x 255/219).
    Score: 1 while both shares are at most penalty_from, falling linearly to 0 at the share
    that excludes the shot (exclude_blown / exclude_crushed); a shot ABOVE either is not used.
    No exposure is corrected anywhere."""

    shadow_margin: float = Field(default=4.0, ge=0, le=50)
    highlight_margin: float = Field(default=4.0, ge=0, le=50)
    penalty_from: float = Field(default=0.005, ge=0, lt=1)
    exclude_blown: float = Field(default=0.02, gt=0, le=1)
    exclude_crushed: float = Field(default=0.05, gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.penalty_from >= min(self.exclude_blown, self.exclude_crushed):
            raise ValueError("penalty_from must be below exclude_blown and exclude_crushed")
        return self


class Similar(_Strict):
    """Near-duplicates (scenes/analysis.py look_hash): a shot whose look is this close to a
    shot already chosen is not picked (the car stood still: time gaps do not help)."""

    min_look_distance: float = Field(default=0.15, ge=0, le=0.5)  # 0: no check


class Sun(_Strict):
    """The sun (or a strong light) in frame (scenes/analysis.py sun_in_frame)."""

    exclude_share: float = Field(default=0.25, ge=0, le=1)  # above: the shot is not used


class Daylight(_Strict):
    """Where the footage is filmed and which clips a plan uses (scenes/daylight.py)."""

    latitude: float = Field(default=48.2082, ge=-66, le=66)  # no polar day / night
    longitude: float = Field(default=16.3738, ge=-180, le=180)
    timezone: str = Field(default="Europe/Vienna", min_length=1)
    margin_minutes: float = Field(default=30.0, ge=0, le=180)
    plan: Literal["day", "night"] = "day"  # a plan uses only clips of this time of day

    @model_validator(mode="after")
    def _check(self) -> Self:
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {self.timezone!r}") from exc
        return self


class Faces(_Strict):
    min_confidence: float = Field(gt=0, lt=1)
    closeup_area: float = Field(gt=0, lt=1)
    exclude_area: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.exclude_area < self.closeup_area:
            raise ValueError("exclude_area must not be smaller than closeup_area")
        return self


class People(_Strict):
    """People close to the camera (privacy: their faces are large and the blur may miss
    them, docs/MODELS.md): the tallest person's height in the OUTPUT, in pixels."""

    min_confidence: float = Field(gt=0, lt=1)  # YOLOX-s on the proxy
    close_px: float = Field(gt=0)  # from this height: a penalty, rising linearly ...
    exclude_px: float = Field(gt=0)  # ... to this height: the shot is not used at all

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.exclude_px <= self.close_px:
            raise ValueError("people.exclude_px must be above people.close_px")
        return self


class Variety(_Strict):
    max_same_clip_in_a_row: int = Field(ge=1, le=100)
    min_gap_seconds: float = Field(ge=0, le=3600)
    # at most this share of a plan's shots from one clip (plan.clip_cap: of a plan of
    # full-length windows; shorter shots only make the share smaller)
    max_clip_share: float = Field(default=1.0, gt=0, le=1)


class Crop(_Strict):
    max_upscale_9x16: float = Field(ge=1.0, le=2.0)
    center_bias: float = Field(ge=0, le=10)  # cost per unit of distance from the centre
    fast_motion_penalty: float = Field(ge=0, le=10)  # cost of fast (blurred) motion


class UsableRule(_Strict):
    pattern: str = Field(min_length=1, pattern=r"^[^/\\]+$")  # a file name, no folders
    top: float = Field(default=0.0, ge=0, lt=0.5)
    bottom: float = Field(default=0.0, ge=0, lt=0.5)
    left: float = Field(default=0.0, ge=0, lt=0.5)
    right: float = Field(default=0.0, ge=0, lt=0.5)


class ScenesSettings(_Strict):
    # config_version is checked and removed by core.config_schema.upgrade
    look_back_days: int = Field(ge=0, le=3650)
    warn_below_plans: int = Field(ge=0, le=365)
    analysis: Analysis
    scoring: Scoring
    exposure: Exposure = Field(default_factory=Exposure)
    daylight: Daylight = Field(default_factory=Daylight)
    sun: Sun = Field(default_factory=Sun)
    similar: Similar = Field(default_factory=Similar)
    faces: Faces
    people: People
    variety: Variety
    crop: Crop
    usable_area: list[UsableRule] = Field(default_factory=list)

    def usable_area_for(self, clip: Path | str) -> UsableArea:
        """The first rule whose pattern matches the clip's file name (case-insensitive);
        none: the whole frame, with rule None (the plan notes NO_RULE)."""
        name = Path(clip).name.lower()
        for rule in self.usable_area:
            if fnmatch(name, rule.pattern.lower()):
                return UsableArea(
                    top=rule.top,
                    bottom=rule.bottom,
                    left=rule.left,
                    right=rule.right,
                    rule=rule.pattern,
                )
        return UsableArea(top=0.0, bottom=0.0, left=0.0, right=0.0, rule=None)


def parse_scenes_settings(data: object, where: str = "config/scenes.yaml") -> ScenesSettings:
    if not isinstance(data, dict):
        raise ScenesConfigError(f"{where} must be a mapping")
    data = upgrade("scenes", data, ScenesConfigError, where)
    try:
        return ScenesSettings.model_validate(data)
    except ValidationError as exc:
        raise ScenesConfigError(f"{where}: {describe_errors(exc)}") from exc


def load_scenes_settings(path: Path | str | None = None) -> ScenesSettings:
    path = Path(path) if path else DEFAULT_SCENES
    return parse_scenes_settings(
        dict(read_yaml(path, "Scenes settings", ScenesConfigError)), str(path)
    )
