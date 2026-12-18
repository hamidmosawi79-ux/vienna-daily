"""Load and validate config/privacy.yaml (Stage 7b) into a typed, read-only object."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vienna_daily.contracts.base import describe_errors
from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import read_yaml, upgrade

DEFAULT_PRIVACY = PROJECT_ROOT / "config" / "privacy.yaml"


class PrivacyConfigError(Exception):
    """config/privacy.yaml is missing, unreadable or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Detection(_Strict):
    every_nth_frame: int = Field(ge=1, le=2)
    face_scale: float = Field(gt=0, le=1)
    face_min_confidence: float = Field(gt=0, lt=1)
    face_flag_min: float = Field(gt=0, lt=1)  # near misses from here (flagged, not pixelated)
    person_flag_min: float = Field(gt=0, lt=1)
    object_min_confidence: float = Field(gt=0, lt=1)
    object_tiles: tuple[int, int]  # columns, rows of YOLOX tiles (plus the whole frame)
    object_tile_overlap: float = Field(ge=0, le=0.5)  # share of a tile shared with the next
    small_tiles: tuple[int, int]  # columns, rows of upscaled YuNet tiles
    small_tile_overlap: float = Field(ge=0, le=0.5)
    small_tile_up: float = Field(ge=1, le=4)  # 1: no small-face pass
    plate_min_confidence: float = Field(gt=0, lt=1)
    plate_input_width: int = Field(ge=320, le=3840, multiple_of=32)
    plate_min_aspect: float = Field(gt=0)
    plate_max_aspect: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.face_flag_min > self.face_min_confidence:
            raise ValueError("face_flag_min must not be above face_min_confidence")
        if self.person_flag_min > self.object_min_confidence:
            raise ValueError("person_flag_min must not be above object_min_confidence")
        if self.plate_min_aspect >= self.plate_max_aspect:
            raise ValueError("plate_min_aspect must be below plate_max_aspect")
        if not all(1 <= n <= 4 for n in (*self.object_tiles, *self.small_tiles)):
            raise ValueError("object_tiles and small_tiles: 1..4 columns and 1..4 rows")
        return self


class Need(_Strict):  # the smallest identifiable sizes, in OUTPUT pixels (render/windows.py)
    face_min_px: float = Field(gt=0)  # face height
    person_min_px: float = Field(gt=0)  # person height
    plate_min_px: float = Field(gt=0)  # plate width
    vehicle_min_px: float = Field(gt=0)  # vehicle width


class Accept(_Strict):  # what counts as a face, person or plate (masks.judge_boxes)
    face_on_person: float = Field(gt=0, lt=1)  # score of a face on a person found
    face_alone: float = Field(gt=0, lt=1)  # score of a face with no person around it
    close_up_share: float = Field(gt=0, le=1)  # face / person box height: a close-up
    person: float = Field(gt=0, lt=1)
    plate: float = Field(gt=0, lt=1)
    plate_min_aspect: float = Field(gt=0)
    plate_max_aspect: float = Field(gt=0)
    plate_inside: float = Field(gt=0, le=1)  # share of the plate box inside its vehicle's
    plate_max_share: float = Field(gt=0, le=1)  # of its vehicle's height
    flag_band: float = Field(ge=0, le=0.2)  # this much below a score: flagged on the proof

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.plate_min_aspect >= self.plate_max_aspect:
            raise ValueError("accept.plate_min_aspect must be below accept.plate_max_aspect")
        if self.face_on_person > self.face_alone:
            raise ValueError("face_on_person must not be above face_alone")
        return self


class Fallback(_Strict):
    head_share: float = Field(gt=0, le=1)
    bust_head: float = Field(gt=0, le=2)  # the head is at least this share of the box's WIDTH
    vehicle_plate_ratio: float = Field(gt=0, le=1)
    plate_keep_confidence: float = Field(gt=0, lt=1)
    vehicle_trust_px: float = Field(gt=0)  # OUTPUT px: a vehicle this wide with no plate found
    # anywhere on it keeps its plate zone open (masks.no_plate_in_view), flagged on the proof
    plate_aspect: float = Field(gt=1)
    same_vehicle_iou: float = Field(gt=0, lt=1)  # two vehicle boxes overlapping this much: one
    plate_zone: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _check(self) -> Self:
        x0, y0, x1, y1 = self.plate_zone
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("plate_zone must be x0 < x1 and y0 < y1, all within 0..1")
        return self


class Blur(_Strict):
    dilate: float = Field(ge=0, le=2)
    head_dilate: float = Field(ge=0, le=2)
    min_pad_px: int = Field(ge=0)
    plate_dilate: float = Field(ge=0, le=2)
    plate_min_pad_px: int = Field(ge=0)
    hold_frames: int = Field(ge=0, le=30)
    blocks_across: int = Field(ge=1, le=8)  # more blocks would start to show detail
    min_block_px: int = Field(ge=4)


class Check(_Strict):
    min_recall_face: float = Field(gt=0, le=1)  # the measured floor (known limit)
    min_recall_plate: float = Field(gt=0, le=1)
    min_cover: float = Field(ge=0.95, le=1)  # lead rule: hidden means fully covered


class Proof(_Strict):
    min_head_cover: float = Field(gt=0, le=1)  # a near miss is flagged below this cover
    # a face or head FOUND (sure) and this tall in the output is flagged unless fully covered
    flag_min_px: float = Field(default=14.0, gt=0)
    track_iou: float = Field(gt=0, lt=1)  # the same person in the next detected frame ...
    track_gap: int = Field(ge=1, le=30)  # ... at most this many detected frames later
    # the same person also when its centre is within this many box widths (small boxes
    # jitter by a few pixels, far below any IoU threshold)
    track_reach: float = Field(default=1.0, gt=0, le=3)
    # near boxes of ONE frame are one near miss when this share of the smaller lies inside
    # the other (the detector passes on tiles and scales are never merged)
    group_overlap: float = Field(default=0.5, gt=0, le=1)
    # a near miss is shown only when its track is seen in at least this many detected frames
    # (lead 2026-12-14: most weak face flags last one frame: texture, not people)
    min_seen: int = Field(default=5, ge=1, le=30)


class PrivacySettings(_Strict):
    # config_version is checked and removed by core.config_schema.upgrade
    detection: Detection
    need: Need
    accept: Accept
    fallback: Fallback
    blur: Blur
    check: Check
    proof: Proof

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.blur.hold_frames < self.detection.every_nth_frame - 1:
            raise ValueError(
                "blur.hold_frames must cover the frames between detections "
                "(at least detection.every_nth_frame - 1)"
            )
        d, a = self.detection, self.accept
        for name, floor, score in (
            ("face_on_person", min(d.face_flag_min, d.face_min_confidence), a.face_on_person),
            ("person", min(d.person_flag_min, d.object_min_confidence), a.person),
            ("plate", d.plate_min_confidence, a.plate),
        ):
            if score - a.flag_band < floor - 1e-9:  # the detector drops what should be flagged
                raise ValueError(f"accept.{name} - flag_band is below the detection minimum")
        return self


def parse_privacy_settings(data: object, where: str = "config/privacy.yaml") -> PrivacySettings:
    if not isinstance(data, dict):
        raise PrivacyConfigError(f"{where} must be a mapping")
    data = upgrade("privacy", data, PrivacyConfigError, where)
    for section, key in (
        ("fallback", "plate_zone"),
        ("detection", "object_tiles"),
        ("detection", "small_tiles"),
    ):
        if isinstance(data.get(section), dict) and isinstance(data[section].get(key), list):
            data[section] = {**data[section], key: tuple(data[section][key])}  # YAML: no tuples
    try:
        return PrivacySettings.model_validate(data)
    except ValidationError as exc:
        raise PrivacyConfigError(f"{where}: {describe_errors(exc)}") from exc


def load_privacy_settings(path: Path | str | None = None) -> PrivacySettings:
    path = Path(path) if path else DEFAULT_PRIVACY
    return parse_privacy_settings(
        dict(read_yaml(path, "Privacy settings", PrivacyConfigError)), str(path)
    )
