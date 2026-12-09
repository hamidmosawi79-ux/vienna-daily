"""Contracts of publishing (docs/adr/0004, 0005).

- PublishJob: what core asks a publisher plugin to publish (in memory).
- PublishPlan, ReviewPackage and ReviewDecision: the create-only Stage 8 proposal, bundle and
  separate human decision for each output.
- PublishReceipt: what a publisher returns for a successful upload.
- PublishResult: what core reports for one job (published, skipped as a duplicate, dry run).
- PublishRecord: one row of data/store/publish.db.

The duplicate key of a job is `<video sha256>:<platform>:<profile>` (publish_key): the same
file on the same platform in the same profile is published at most once.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import Field, model_validator

from vienna_daily.contracts.base import Contract
from vienna_daily.contracts.fact import IsoDate
from vienna_daily.contracts.render import PROFILE_NAME
from vienna_daily.contracts.run import FileRef

PLATFORM_NAME = r"^[a-z][a-z0-9_]*$"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Platform = Annotated[str, Field(pattern=PLATFORM_NAME)]
ProfileName = Annotated[str, Field(pattern=PROFILE_NAME)]


def publish_key(video_sha256: str, platform: str, profile: str) -> str:
    return f"{video_sha256}:{platform}:{profile}"


def _file_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Keep the one-step schema rule for version-1 files created in this stage."""
    return {**data, "schema_version": 1}


class PublishJob(Contract):
    CONTRACT: ClassVar[str] = "publish_job"
    VERSION: ClassVar[int] = 1

    fact_date: IsoDate
    video: str = Field(min_length=1)  # path of the rendered file
    platform: Platform  # the publisher plugin's name in plugins.yaml
    profile: ProfileName  # the render profile the video was made with (render.yaml)
    title: str = Field(min_length=1, max_length=200)
    description: str = ""
    tags: tuple[str, ...] = ()


class PublishReceipt(Contract):
    CONTRACT: ClassVar[str] = "publish_receipt"
    VERSION: ClassVar[int] = 1

    remote_id: str = Field(min_length=1)  # the platform's id of the post
    url: str = ""


class PublishResult(Contract):
    CONTRACT: ClassVar[str] = "publish_result"
    VERSION: ClassVar[int] = 1

    key: str
    video_sha256: Sha256
    platform: Platform
    profile: ProfileName
    status: Literal["dry_run", "published", "skipped_duplicate"]
    remote_id: str = ""
    url: str = ""


class PublishPlan(Contract):
    """One platform/profile upload proposal; always pending a human's separate approval."""

    CONTRACT: ClassVar[str] = "publish_plan"
    VERSION: ClassVar[int] = 1
    UPGRADES = (_file_0_to_1,)

    schema_version: Literal[1] = 1
    created_at: str = Field(min_length=1)
    job: PublishJob
    result: PublishResult
    fact: FileRef
    caption: FileRef
    video: FileRef
    render_manifest: FileRef
    successful_qa: tuple[str, ...] = Field(min_length=1)
    approval_status: Literal["pending"] = "pending"

    @model_validator(mode="after")
    def _consistent_dry_run(self) -> Self:
        if self.result.status != "dry_run":
            raise ValueError("review plans must not contain a real publish result")
        if (self.job.platform, self.job.profile) != (self.result.platform, self.result.profile):
            raise ValueError("job and result platform/profile do not match")
        if self.result.video_sha256 != self.video.sha256 or self.result.key != publish_key(
            self.video.sha256 or "", self.job.platform, self.job.profile
        ):
            raise ValueError("publish result does not match the reviewed video")
        if self.job.video != self.video.path:
            raise ValueError("job video path does not match the reviewed video")
        if (
            self.fact.role != "fact"
            or self.caption.role != "caption"
            or self.video.role != "video"
            or self.render_manifest.role != "render_manifest"
        ):
            raise ValueError("review plan file roles are invalid")
        if not self.video.sha256:
            raise ValueError("review plans require a hashed video and successful QA")
        return self


class ReviewPackage(Contract):
    """One platform's review bundle, containing one pending plan per rendered profile."""

    CONTRACT: ClassVar[str] = "review_package"
    VERSION: ClassVar[int] = 1
    UPGRADES = (_file_0_to_1,)

    schema_version: Literal[1] = 1
    date: IsoDate
    created_at: str = Field(min_length=1)
    platform: Platform
    fact: FileRef
    plans: tuple[FileRef, ...] = Field(min_length=1)
    status: Literal["pending_review"] = "pending_review"

    @model_validator(mode="after")
    def _plan_refs(self) -> Self:
        if any(ref.role != "publish_plan" or not ref.sha256 for ref in self.plans):
            raise ValueError("review package plans must be hashed publish_plan files")
        if self.fact.role != "fact":
            raise ValueError("review package fact reference has an invalid role")
        return self


class ReviewDecision(Contract):
    """A human's separate decision for one immutable, platform/profile-specific plan."""

    CONTRACT: ClassVar[str] = "review_decision"
    VERSION: ClassVar[int] = 1
    UPGRADES = (_file_0_to_1,)

    schema_version: Literal[1] = 1
    plan: FileRef
    decision: Literal["approved", "rejected"]
    decided_at: str = Field(min_length=1)
    note: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def _plan_ref(self) -> Self:
        if self.plan.role != "publish_plan" or not self.plan.sha256:
            raise ValueError("review decision requires a hashed publish_plan reference")
        return self


class PublishRecord(Contract):
    CONTRACT: ClassVar[str] = "publish_record"
    VERSION: ClassVar[int] = 1

    key: str
    video_sha256: Sha256
    platform: Platform
    profile: ProfileName
    fact_date: IsoDate
    # started: an attempt began and did not finish (crash): it may run again.
    # needs_review: the plugin returned but its receipt was invalid or the file changed:
    # the upload may exist, so nothing runs again until a person checks.
    status: Literal["started", "succeeded", "failed", "needs_review"]
    attempts: int = Field(ge=1)
    started_at: str = Field(min_length=1)
    finished_at: str = ""
    remote_id: str = ""
    url: str = ""
    error: str = ""
