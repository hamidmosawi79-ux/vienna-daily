"""Load and validate config/scenes.yaml (Stage 6) into a typed, read-only object."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Self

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


class Faces(_Strict):
    min_confidence: float = Field(gt=0, lt=1)
    closeup_area: float = Field(gt=0, lt=1)
    exclude_area: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.exclude_area < self.closeup_area:
            raise ValueError("exclude_area must not be smaller than closeup_area")
        return self


class Variety(_Strict):
    max_same_clip_in_a_row: int = Field(ge=1, le=100)
    min_gap_seconds: float = Field(ge=0, le=3600)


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
    faces: Faces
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
