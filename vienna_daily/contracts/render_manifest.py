"""Contract of a render's manifest (Stage 7): what one output video was made from, written
create-only next to the video in its data/output/<platform>/<clip>/ folder (rebuildable output;
the precious inputs, the approved plan and fact, stay in data/store). docs/adr/0004.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from vienna_daily.contracts.base import Contract
from vienna_daily.contracts.fact import IsoDate
from vienna_daily.contracts.render import Encoder, RenderProfile
from vienna_daily.contracts.run import SHA256, FileRef

SHOT_ID = r"^s[0-9]{3}$"


def _render_manifest_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 0 never existed on disk; the step keeps the one-step-per-version rule."""
    return {**data, "schema_version": 1}


class RenderedShot(Contract):
    """One shot as it went into the video (from the approved plan)."""

    CONTRACT: ClassVar[str] = "rendered_shot"
    VERSION: ClassVar[int] = 1

    id: str = Field(pattern=SHOT_ID)
    clip: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def _a_span(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"shot {self.id}: end {self.end} must be after start {self.start}")
        return self


class QaCheck(Contract):
    """One quality check after the render (Stage 7e)."""

    CONTRACT: ClassVar[str] = "qa_check"
    VERSION: ClassVar[int] = 1

    name: str = Field(min_length=1)
    ok: bool
    detail: str = ""


class RenderManifest(Contract):
    CONTRACT: ClassVar[str] = "render_manifest"
    VERSION: ClassVar[int] = 1
    UPGRADES = (_render_manifest_0_to_1,)

    schema_version: Literal[1] = 1
    date: IsoDate  # the publication date (the plan's and the fact's)
    created_at: str = Field(min_length=1)
    code: str = Field(min_length=1)  # git commit
    config_sha256: str = Field(pattern=SHA256)  # render.yaml + brand.yaml + scenes.yaml
    versions: dict[str, str]  # ffmpeg, numpy, opencv, ...
    profile: RenderProfile
    encoder: Encoder  # the one actually used
    plan: FileRef  # the approved shot plan (sha256 set)
    fact: FileRef  # the approved fact file (sha256 set)
    sources: tuple[FileRef, ...] = Field(min_length=1)  # fingerprint set, read only
    shots: tuple[RenderedShot, ...] = Field(min_length=1)
    models: dict[str, str] = Field(default_factory=dict)  # detector file -> its sha256; {}: no blur
    blurred: dict[str, int] = Field(default_factory=dict)  # e.g. faces, plates, vehicles
    output: FileRef  # the video (sha256 set)
    qa: tuple[QaCheck, ...] = ()

    @property
    def privacy_blur(self) -> bool:
        """False: rendered with the privacy blur switched off (no detectors were used)."""
        return bool(self.models)
