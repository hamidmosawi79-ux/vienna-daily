"""Publish one rendered video to one platform: the rules every publisher plugin runs under.

    result = publish(job, config, settings, registry, profiles)

1. The job is checked first (enabled publisher, known profile, the video exists) and the
   video's SHA-256 gives the duplicate key `<sha256>:<platform>:<profile>`.
2. Publishing is OFF unless BOTH settings.yaml has dry_run: false AND publish.yaml has
   real_publish: true. Otherwise it is a dry run: it logs what it would do and returns
   status "dry_run". No publisher is built or called, no credential is read, publish.db is not
   opened.
3. A real publish takes data/store/publish.lock for the whole run (lock.py: a second run is
   refused; a lock left by a crash is reported, never removed automatically), then opens
   data/store/publish.db (created on the first real publish). A key
   already recorded as succeeded is skipped (status "skipped_duplicate"); a started (aborted)
   or failed attempt runs again.
4. The publisher's credentials are read from .env or the Windows Credential Manager, the
   attempt is recorded as started, the plugin is called, and the attempt is closed:
   - failed: the plugin raised (nothing uploaded, as far as we know): may run again;
   - needs_review: the plugin returned, but its receipt is invalid or the file changed
     during the upload. The upload may exist, so the key is blocked until a person checks;
   - succeeded.
   Credential values are removed from everything stored, logged or raised.

Publishing is at-least-once only in one case: if publish.db cannot record a success after a
successful upload (the error names the upload id), or the process dies during the upload,
the row stays `started` and the next run uploads again.

Only one real publish runs at a time (the lock), so a `started` row always belongs to a run
that ended.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from vienna_daily.contracts import validate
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
from vienna_daily.publish.lock import LOCK_NAME, PublishLock
from vienna_daily.publish.log import (
    DATABASE,
    AlreadyPublishedError,
    NeedsReviewError,
    PublishError,
    PublishLog,
)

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
    if not video.is_absolute():  # relative to the project, not to the current folder
        video = config.project_root / video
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

    with (
        PublishLock(config.store_dir / LOCK_NAME, clock),
        PublishLog(config.store_dir / DATABASE.name) as log,
    ):
        done = log.get(key)
        if done is not None and done.status == "needs_review":
            raise PublishError(_review_text(key, done.error))
        if done is not None and done.status == "succeeded":
            logger.info("Already published, skipped: %s (%s)", key, done.remote_id)
            return _skipped(result, done)
        publisher = registry.publisher(job.platform)
        try:
            credentials = Credentials({n: read(config, n) for n in publisher.credential_names})
        except CredentialError as exc:
            missing = str(exc)  # names the credential only, never a value
        else:
            missing = ""
        if missing:
            raise PublishError(missing)  # before anything is recorded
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
        except NeedsReviewError as exc:
            raise PublishError(str(exc)) from None
        except AlreadyPublishedError:
            return _skipped(result, log.get(key))
        logger.info("Publishing %s to %s (attempt %d): %s", video.name, job.platform, attempt, key)

        # The upload. Raised outside the except block, so the plugin's exception (which may
        # hold a credential) is neither chained nor kept as __context__.
        failure = ""
        try:
            returned: Any = publisher.publish(job, video, credentials)
        except Exception as exc:  # any plugin failure: recorded, then raised as PublishError
            failure = describe(exc, credentials)
        if failure:
            _record(log, key, "failed", clock, error=failure)
            logger.error("Publish failed (attempt %d) %s: %s", attempt, key, failure)
            raise PublishError(f"{job.platform} publish failed (attempt {attempt}): {failure}")

        # The plugin returned: the platform may hold the upload now. From here an attempt is
        # never "failed" (that would upload again); a problem means "needs_review".
        # Every check here is guarded: an exception (a receipt that cannot be read, a video
        # deleted or locked before the re-hash) must still close the attempt.
        problem = ""
        receipt = None
        try:
            data = returned.model_dump() if isinstance(returned, BaseModel) else returned
            receipt = validate(PublishReceipt, data, "publish receipt")
        except Exception as exc:
            problem = "invalid receipt: " + describe(exc, credentials)
        if not problem:
            try:
                if file_sha256(video) != sha:
                    problem = "the video file changed during the upload"
            except OSError as exc:
                problem = "the video could not be read after the upload: " + describe(
                    exc, credentials
                )
        if problem:
            _record(log, key, "needs_review", clock, error=problem[:MAX_ERROR])
            logger.error("Publish needs review (attempt %d) %s: %s", attempt, key, problem)
            raise PublishError(_review_text(key, problem[:MAX_ERROR]))
        assert receipt is not None  # set whenever there is no problem
        remote_id = credentials.redact(receipt.remote_id)
        url = credentials.redact(receipt.url)
        _record(log, key, "succeeded", clock, remote_id=remote_id, url=url)
    logger.info("Published %s: %s %s", key, remote_id, url)
    return validate(
        PublishResult,
        {**result, "status": "published", "remote_id": remote_id, "url": url},
        "publish result",
    )


MAX_ERROR = 500  # characters of an error kept in publish.db and messages


def describe(exc: BaseException, credentials: Credentials) -> str:
    """`Type: message` of a plugin's exception, credentials removed, length capped."""
    return credentials.redact(f"{type(exc).__name__}: {exc}")[:MAX_ERROR]


def _skipped(result: Mapping[str, str], done: PublishRecord | None) -> PublishResult:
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


def _review_text(key: str, problem: str) -> str:
    return (
        f"{key} needs review: {problem}. The upload may exist on the platform. Nothing is "
        "published again for this key until a person checks the platform and resolves the "
        "publish.db row (Stage 8 adds a command for it)."
    )


def _record(
    log: PublishLog, key: str, status: str, clock: Callable[[], datetime], **fields: str
) -> None:
    """Close the attempt; one retry if the database fails (e.g. locked). If it still fails
    after a successful upload, the row stays 'started' and the next run would upload again:
    the error says so, with the upload id, so a person can record it."""
    last = ""
    for _ in range(2):
        try:
            log.finish(key, status, _now(clock), **fields)
            return
        except sqlite3.Error as exc:
            last = f"{type(exc).__name__}: {exc}"
    raise PublishError(
        f"Could not record {status!r} for {key} in publish.db ({last}). The row stays "
        f"'started', so the next run would publish again. {fields or ''}"
    )
