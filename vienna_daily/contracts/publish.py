"""Contracts of publishing (docs/adr/0004, 0005).

- PublishJob: what core asks a publisher plugin to publish (in memory).
- PublishReceipt: what a publisher returns for a successful upload.
- PublishResult: what core reports for one job (published, skipped as a duplicate, dry run).
- PublishRecord: one row of data/store/publish.db.

The duplicate key of a job is `<video sha256>:<platform>:<profile>` (publish_key): the same
file on the same platform in the same profile is published at most once.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import Field

from vienna_daily.contracts.base import Contract
from vienna_daily.contracts.fact import IsoDate
from vienna_daily.contracts.render import PROFILE_NAME

PLATFORM_NAME = r"^[a-z][a-z0-9_]*$"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Platform = Annotated[str, Field(pattern=PLATFORM_NAME)]
ProfileName = Annotated[str, Field(pattern=PROFILE_NAME)]


def publish_key(video_sha256: str, platform: str, profile: str) -> str:
    return f"{video_sha256}:{platform}:{profile}"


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
