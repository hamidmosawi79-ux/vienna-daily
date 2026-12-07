"""Contracts of Stage 6 (scene selection): the shot plan render reads, and its decision.

A ShotPlan is written once per publication date to data/store/shot_plans/ (create-only) and
never changed. Hamid approves or rejects it with a separate ShotPlanDecision file that names
the plan's SHA-256; only approved plans count for the no-reuse history, and render (Stage 7)
refuses a plan without an approval for exactly that file. An approved plan is replaced only
through a ShotPlanSupersede record (create-only, next to it): it stops counting once the
plan that replaces it is approved; it is never deleted or changed.

Coordinates: every crop window is in pixels of the UPRIGHT source frame at full source
resolution (the source's rotation already applied, as ffmpeg's autorotate shows it). Times are
seconds from the start of the source's video stream. Render reads the SOURCE file (never the
proxy) and checks its fingerprint first.

Upscale = output height / crop height (crops have the output's aspect ratio, within
ASPECT_TOLERANCE, so this is also the width factor). The plan checks every stored `upscale`
against the profile it feeds; render recomputes it and does not trust the stored value. 16:9
never upscales (<= 1.0, enforced here); 9:16 may, up to scenes.yaml crop.max_upscale_9x16
(checked by the planner; capped at MAX_UPSCALE here). Every crop above 1.0 is flagged on the
contact sheet. All horizontal profiles share one output size, and so do all vertical ones
(one crop and one upscale per orientation).
"""

from __future__ import annotations

import re
from typing import Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from vienna_daily.contracts.base import Contract
from vienna_daily.contracts.clip import MediaInfo
from vienna_daily.contracts.fact import IsoDate
from vienna_daily.contracts.render import PROFILE_NAME
from vienna_daily.contracts.run import SHA256

MAX_UPSCALE = 2.0  # sanity cap; the configured limit is far lower
ASPECT_TOLERANCE = 0.01  # crop aspect vs output aspect (relative)
UPSCALE_TOLERANCE = 1e-3
SHOT_ID = r"^s[0-9]{3}$"


def _shot_plan_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 0 never existed on disk; the step keeps the one-step-per-version rule."""
    return {**data, "schema_version": 1}


def _shot_plan_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 adds the time of day (plan and clips) and the exposure score; a version 1
    plan recorded neither: they stay None."""
    return {**data, "schema_version": 2}


class UsableArea(Contract):
    """Fractions of the upright frame left out on each side (e.g. a dashboard at the bottom),
    from the first scenes.yaml usable_area rule whose pattern matches the file name."""

    CONTRACT: ClassVar[str] = "usable_area"
    VERSION: ClassVar[int] = 1

    top: float = Field(ge=0, lt=0.5)
    bottom: float = Field(ge=0, lt=0.5)
    left: float = Field(ge=0, lt=0.5)
    right: float = Field(ge=0, lt=0.5)
    rule: str | None  # the matching pattern; None: no rule matched (the whole frame is used)

    def box(self, width: int, height: int) -> tuple[int, int, int, int]:
        """(x, y, w, h) of the usable area in a width x height upright frame."""
        x, y = round(width * self.left), round(height * self.top)
        return x, y, width - x - round(width * self.right), height - y - round(height * self.bottom)


class PlanClip(Contract):
    """One source clip the planner looked at."""

    CONTRACT: ClassVar[str] = "plan_clip"
    VERSION: ClassVar[int] = 2

    path: str = Field(min_length=1)
    fingerprint: str = Field(min_length=1)  # clips.db fingerprint; render checks it
    info: MediaInfo
    upright_width: int = Field(gt=0)  # info.width/height with the rotation applied
    upright_height: int = Field(gt=0)
    usable_area: UsableArea
    unused_seconds: float = Field(ge=0)  # footage still unused after this plan (look-back)
    notes: tuple[str, ...] = ()  # e.g. "no usable-area rule", "1080p: 16:9 only"
    # from the capture time and Vienna's sunrise / sunset (None: a version 1 plan)
    time_of_day: Literal["day", "night", "unknown"] | None = None

    @model_validator(mode="after")
    def _upright(self) -> Self:
        turned = self.info.rotation % 180 == 90
        expected = (
            (self.info.height, self.info.width) if turned else (self.info.width, self.info.height)
        )
        if (self.upright_width, self.upright_height) != expected:
            raise ValueError(
                f"clip {self.path}: upright size {self.upright_width}x{self.upright_height} does "
                f"not match {self.info.width}x{self.info.height} rotated {self.info.rotation}"
            )
        return self


class CropWindow(Contract):
    CONTRACT: ClassVar[str] = "crop_window"
    VERSION: ClassVar[int] = 1

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    upscale: float = Field(gt=0, le=MAX_UPSCALE)  # output height / crop height (see above)


class ShotScores(Contract):
    """Each part in 0..1 (higher is better; face_penalty: higher is worse) and the weighted
    total the selection ranks by."""

    CONTRACT: ClassVar[str] = "shot_scores"
    VERSION: ClassVar[int] = 2

    sharpness: float = Field(ge=0, le=1)
    brightness: float = Field(ge=0, le=1)
    motion: float = Field(ge=0, le=1)
    face_penalty: float = Field(ge=0, le=1)
    exposure: float | None = Field(default=None, ge=0, le=1)  # None: a version 1 plan
    total: float


class Shot(Contract):
    CONTRACT: ClassVar[str] = "shot"
    VERSION: ClassVar[int] = 2

    id: str = Field(pattern=SHOT_ID)
    clip: str = Field(min_length=1)  # a PlanClip.path
    start: float = Field(ge=0)  # source seconds
    end: float = Field(gt=0)
    scores: ShotScores
    face_closeup: bool  # a face above faces.closeup_area was seen
    crop_16x9: CropWindow  # never upscaled
    crop_9x16: CropWindow | None  # None: not usable for 9:16 (e.g. 1080p source)
    audio_lufs: float | None  # integrated loudness of the shot's audio; None: no audio
    profiles: tuple[str, ...]  # the profiles that use this shot

    @property
    def seconds(self) -> float:
        return self.end - self.start

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"shot {self.id}: end {self.end} is not after start {self.start}")
        if self.crop_16x9.upscale > 1.0:
            raise ValueError(f"shot {self.id}: 16:9 must never upscale")
        return self


class ProfilePick(Contract):
    """The shots one output profile uses, in order, and their total length."""

    CONTRACT: ClassVar[str] = "profile_pick"
    VERSION: ClassVar[int] = 1

    width: int = Field(gt=0)  # the profile's output size (from config/render.yaml)
    height: int = Field(gt=0)
    shots: tuple[str, ...] = Field(min_length=1)
    seconds: float = Field(gt=0)

    @property
    def vertical(self) -> bool:
        return self.height > self.width


class ShotPlan(Contract):
    CONTRACT: ClassVar[str] = "shot_plan"
    VERSION: ClassVar[int] = 2
    UPGRADES = (_shot_plan_0_to_1, _shot_plan_1_to_2)

    schema_version: Literal[2] = 2
    date: IsoDate  # the publication date
    created_at: str = Field(min_length=1)  # ISO 8601 with offset
    code: str = Field(min_length=1)  # git commit
    config_sha256: str = Field(pattern=SHA256)  # scenes.yaml + render.yaml as used
    # numpy / opencv / face model / analysis versions (the analysis cache is keyed by them too)
    versions: dict[str, str]
    clips: tuple[PlanClip, ...]
    shots: tuple[Shot, ...]
    profiles: dict[str, ProfilePick]
    warnings: tuple[str, ...] = ()  # e.g. "unused footage left: 4 plans (below 7)"
    # every shot comes from clips of this time of day (None: a version 1 plan)
    time_of_day: Literal["day", "night"] | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        clips = {clip.path: clip for clip in self.clips}
        if len(clips) != len(self.clips):
            raise ValueError("a clip is listed twice")
        ids = [shot.id for shot in self.shots]
        if len(set(ids)) != len(ids):
            raise ValueError("a shot id is used twice")
        for shot in self.shots:
            clip = clips.get(shot.clip)
            if clip is None:
                raise ValueError(f"shot {shot.id}: clip {shot.clip} is not in clips")
            if self.time_of_day is not None and clip.time_of_day != self.time_of_day:
                raise ValueError(
                    f"shot {shot.id}: a {clip.time_of_day} clip in a {self.time_of_day} plan"
                )
            if shot.end > clip.info.duration + 0.5 or shot.start >= clip.info.duration:
                raise ValueError(f"shot {shot.id}: is not inside its clip")
            area = clip.usable_area.box(clip.upright_width, clip.upright_height)
            for name, crop in (("16:9", shot.crop_16x9), ("9:16", shot.crop_9x16)):
                if crop is not None and not _inside(crop, area):
                    raise ValueError(f"shot {shot.id}: {name} crop is outside the usable area")
            unknown = set(shot.profiles) - set(self.profiles)
            if unknown:
                raise ValueError(f"shot {shot.id}: unknown profiles {sorted(unknown)}")
        by_id = {shot.id: shot for shot in self.shots}
        sizes: dict[bool, tuple[int, int]] = {}
        for name, pick in self.profiles.items():
            if not _is_name(name):
                raise ValueError(f"profile name {name!r} is not valid")
            if sizes.setdefault(pick.vertical, (pick.width, pick.height)) != (
                pick.width,
                pick.height,
            ):
                raise ValueError(
                    f"profile {name}: another profile of its orientation has another size"
                )
            if len(set(pick.shots)) != len(pick.shots):
                raise ValueError(f"profile {name}: a shot is listed twice")
            missing = [sid for sid in pick.shots if sid not in by_id]
            if missing:
                raise ValueError(f"profile {name}: unknown shots {missing}")
            if abs(sum(by_id[sid].seconds for sid in pick.shots) - pick.seconds) > 0.01:
                raise ValueError(f"profile {name}: seconds is not the sum of its shots")
            for sid in pick.shots:
                _check_crop(name, pick, by_id[sid])
        for shot in self.shots:
            using = {name for name, pick in self.profiles.items() if shot.id in pick.shots}
            if set(shot.profiles) != using or len(set(shot.profiles)) != len(shot.profiles):
                raise ValueError(
                    f"shot {shot.id}: profiles {list(shot.profiles)} do not match the picks "
                    f"that use it {sorted(using)}"
                )
        return self


class ShotPlanDecision(Contract):
    """Hamid's decision on one plan file (create-only, next to the plan)."""

    CONTRACT: ClassVar[str] = "shot_plan_decision"
    VERSION: ClassVar[int] = 1

    date: IsoDate
    plan_sha256: str = Field(pattern=SHA256)  # of the plan file's bytes
    decision: Literal["approved", "rejected"]
    decided_at: str = Field(min_length=1)
    note: str = ""


PLAN_NAME = r"^shot-plan-\d{4}-\d{2}-\d{2}-\d{2}\.json$"


class ShotPlanSupersede(Contract):
    """The lead's replacement of an approved plan (create-only, next to it, written with the
    new plan): `plan` stops counting once `by` is APPROVED through the normal decision. Until
    then, or if `by` is rejected, `plan` stays approved."""

    CONTRACT: ClassVar[str] = "shot_plan_supersede"
    VERSION: ClassVar[int] = 1

    date: IsoDate
    plan: str = Field(pattern=PLAN_NAME)  # the replaced plan's file name
    plan_sha256: str = Field(pattern=SHA256)
    by: str = Field(pattern=PLAN_NAME)  # the replacing plan's file name
    by_sha256: str = Field(pattern=SHA256)
    created_at: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ShotReject(Contract):
    """The lead's rejection of a time range of one clip (create-only, data/store/shot_rejects/):
    no plan ever picks a shot that overlaps it. Matched by the clip's fingerprint (a renamed or
    moved file keeps it); `clip` is the file name, for people."""

    CONTRACT: ClassVar[str] = "shot_reject"
    VERSION: ClassVar[int] = 1

    clip: str = Field(min_length=1)
    fingerprint: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    reason: str = Field(min_length=1)
    created_at: str = Field(min_length=1)

    @model_validator(mode="after")
    def _a_range(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"end {self.end} must be after start {self.start}")
        return self


def _check_crop(name: str, pick: ProfilePick, shot: Shot) -> None:
    """The crop this profile uses has its aspect ratio and the stated upscale."""
    crop = shot.crop_9x16 if pick.vertical else shot.crop_16x9
    if crop is None:
        raise ValueError(f"profile {name}: shot {shot.id} has no 9:16 crop")
    aspect, wanted = crop.width / crop.height, pick.width / pick.height
    if abs(aspect / wanted - 1) > ASPECT_TOLERANCE:
        raise ValueError(
            f"profile {name}: shot {shot.id} crop {crop.width}x{crop.height} is not "
            f"{pick.width}:{pick.height}"
        )
    factor = pick.height / crop.height
    if abs(factor - crop.upscale) > UPSCALE_TOLERANCE:
        raise ValueError(
            f"profile {name}: shot {shot.id} upscale {crop.upscale} is really {factor:.4f}"
        )


def _inside(crop: CropWindow, area: tuple[int, int, int, int]) -> bool:
    x, y, w, h = area
    return (
        crop.x >= x
        and crop.y >= y
        and crop.x + crop.width <= x + w
        and crop.y + crop.height <= y + h
    )


def _is_name(name: str) -> bool:
    return re.fullmatch(PROFILE_NAME, name) is not None
