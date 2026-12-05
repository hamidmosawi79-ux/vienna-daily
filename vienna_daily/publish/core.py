"""Publish one rendered video to one platform: the rules every publisher plugin runs under.

    result = publish(job, config, settings, registry, profiles)

1. The job is checked first (enabled publisher, known profile, the video exists) and the
   video's SHA-256 gives the duplicate key `<sha256>:<platform>:<profile>`.
2. Publishing is OFF unless BOTH settings.yaml has dry_run: false AND publish.yaml has
   real_publish: true. Otherwise it is a dry run: it logs what it would do and returns
   status "dry_run". No publisher is built or called, no credential is read, publish.db is not
   opened.
3. A real publish opens data/store/publish.db (created on the first real publish). A key
   already recorded as succeeded is skipped (status "skipped_duplicate"); a started (aborted)
   or failed attempt runs again.
4. The publisher's credentials are read from .env or the Windows Credential Manager, the
   attempt is recorded as started, the plugin is called, and the attempt is closed as
   succeeded or failed. Credential values are removed from everything stored, logged or
   raised.

Run one publish process at a time: a started row cannot tell a crashed attempt from one
still running in another process (the Stage 8 scheduler runs publishes one by one).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from vienna_daily.contracts import ContractError, validate
from vienna_daily.contracts.publish import (
    PublishJob,
    PublishReceipt,
    PublishRecord,
    PublishResult,
    publish_key,
)
from vienna_daily.contracts.render import RenderProfile
from vienna_daily.core.config import PROJECT_ROOT, Config
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade
from vienna_daily.core.credentials import CredentialError, Credentials, read_credential
from vienna_daily.plugins.registry import Registry
from vienna_daily.publish.log import DATABASE, AlreadyPublishedError, PublishError, PublishLog

DEFAULT_PUBLISH = PROJECT_ROOT / "config" / "publish.yaml"
logger = logging.getLogger(__name__)

ReadCredential = Callable[[Config, str], str]


@dataclass(frozen=True)
class PublishSettings:
    real_publish: bool = False  # the second switch; dry_run (settings.yaml) is the first


def parse_publish_settings(data: Mapping[str, Any], where: str = "publish.yaml") -> PublishSettings:
    data = upgrade("publish", data, PublishError, where)
    check_keys(data, ("real_publish",), "", PublishError, "publish.yaml")
    real = data.get("real_publish", False)
    if not isinstance(real, bool):
        raise PublishError(f"{where}: 'real_publish' must be true or false, got {real!r}")
    return PublishSettings(real_publish=real)


def load_publish_settings(path: Path | str | None = None) -> PublishSettings:
    path = Path(path) if path else DEFAULT_PUBLISH
    return parse_publish_settings(read_yaml(path, "Publish", PublishError), path.name)


def is_real(config: Config, settings: PublishSettings) -> bool:
    """True only when both switches are on."""
    return config.dry_run is False and settings.real_publish is True


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _now(clock: Callable[[], datetime]) -> str:
    return clock().isoformat(timespec="seconds")


def publish(
    job: PublishJob,
    config: Config,
    settings: PublishSettings,
    registry: Registry,
    profiles: Mapping[str, RenderProfile],
    clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    read: ReadCredential = read_credential,
) -> PublishResult:
    """Publish `job` under the rules in the module docstring."""
    job = validate(PublishJob, job.model_dump(), "publish job")
    if job.platform not in registry.enabled("publishers"):
        raise PublishError(f"No enabled publisher {job.platform!r} in plugins.yaml")
    if job.profile not in profiles:
        raise PublishError(f"Unknown render profile {job.profile!r} (render.yaml)")
    video = Path(job.video)
    if not video.is_file():
        raise PublishError(f"Video not found: {video}")
    sha = file_sha256(video)
    key = publish_key(sha, job.platform, job.profile)
    result = {"key": key, "video_sha256": sha, "platform": job.platform, "profile": job.profile}

    if not is_real(config, settings):
        reason = "dry_run is true" if config.dry_run else "real_publish is false (publish.yaml)"
        logger.info(
            "DRY RUN (%s): would publish %s to %s as %s", reason, video.name, job.platform, key
        )
        return validate(PublishResult, {**result, "status": "dry_run"}, "publish result")

    with PublishLog(config.store_dir / DATABASE.name) as log:
        done = log.get(key)
        if done is not None and done.status == "succeeded":
            logger.info("Already published, skipped: %s (%s)", key, done.remote_id)
            return validate(
                PublishResult,
                {
                    **result,
                    "status": "skipped_duplicate",
                    "remote_id": done.remote_id,
                    "url": done.url,
                },
                "publish result",
            )
        publisher = registry.publisher(job.platform)
        try:
            credentials = Credentials({n: read(config, n) for n in publisher.credential_names})
        except CredentialError as exc:
            raise PublishError(str(exc)) from None  # before anything is recorded
        record = validate(
            PublishRecord,
            {
                **result,
                "fact_date": job.fact_date,
                "status": "started",
                "attempts": 1,
                "started_at": _now(clock),
            },
            "publish record",
        )
        try:
            attempt = log.begin(record)
        except AlreadyPublishedError:
            done = log.get(key)
            return validate(
                PublishResult,
                {
                    **result,
                    "status": "skipped_duplicate",
                    "remote_id": done.remote_id if done else "",
                    "url": done.url if done else "",
                },
                "publish result",
            )
        logger.info("Publishing %s to %s (attempt %d): %s", video.name, job.platform, attempt, key)
        try:
            receipt = publisher.publish(job, video, credentials)
            receipt = validate(PublishReceipt, receipt.model_dump(), "publish receipt")
        except Exception as exc:  # any plugin failure is recorded, then raised as PublishError
            text = exc.args[0] if isinstance(exc, ContractError) and exc.args else str(exc)
            message = credentials.redact(f"{type(exc).__name__}: {text}")
            log.finish(key, "failed", _now(clock), error=message)
            logger.error("Publish failed (attempt %d) %s: %s", attempt, key, message)
            raise PublishError(
                f"{job.platform} publish failed (attempt {attempt}): {message}"
            ) from None
        remote_id = credentials.redact(receipt.remote_id)
        url = credentials.redact(receipt.url)
        log.finish(key, "succeeded", _now(clock), remote_id=remote_id, url=url)
    logger.info("Published %s: %s %s", key, remote_id, url)
    return validate(
        PublishResult,
        {**result, "status": "published", "remote_id": remote_id, "url": url},
        "publish result",
    )
