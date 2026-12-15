"""Publish one rendered video to one platform: the rules every publisher plugin runs under.

    result = publish(job, config, flags, registry, profiles)

1. The job is checked first (enabled publisher, known profile, the video exists) and the
   video's SHA-256 gives the duplicate key `<sha256>:<platform>:<profile>`.
2. Publishing is OFF unless BOTH settings.yaml has dry_run: false AND the feature flag
   real_publish is on (config/flags.yaml, vienna_daily/core/flags.py). Otherwise it is a dry
   run: it logs what it would do and returns status "dry_run". No publisher is built or
   called, no credential is read, publish.db is not opened.
3. A real publish takes data/store/publish.lock for the whole run (lock.py: a second run is
   refused; a lock left by a crash is reported, never removed automatically). Before upload,
   the create-only Stage 8 plan, approval decision, video, caption, fact and render-manifest
   hashes must still match. Every platform/profile output needs its own approved decision.
   Core then opens data/store/publish.db (created on the first real publish). A key
   already recorded as succeeded is skipped (status "skipped_duplicate"); a started (aborted)
   or failed attempt runs again.
4. The publisher's credentials are read from .env or the Windows Credential Manager, the
   attempt is recorded as started, the plugin is called, and the attempt is closed:
   - failed: the plugin raised (nothing uploaded, as far as we know): may run again;
   - needs_review: the plugin returned, but its receipt is invalid or the file changed
     during the upload. The upload may exist, so the key is blocked until a person checks;
   - succeeded.
   Credential values are removed from everything stored, logged or raised.

Publishing is at-least-once in two cases: if publish.db cannot record a success after a
successful upload (the error names the upload id), or the process dies during the upload,
the row stays `started` and the next run uploads again.

Only one real publish runs at a time (the lock), so a `started` row always belongs to a run
that ended.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from vienna_daily.contracts import ContractError, validate
from vienna_daily.contracts.publish import (
    PublishJob,
    PublishPlan,
    PublishReceipt,
    PublishRecord,
    PublishResult,
    ReviewDecision,
    publish_key,
)
from vienna_daily.contracts.render import RenderProfile
from vienna_daily.core.config import Config
from vienna_daily.core.credentials import CredentialError, Credentials, read_credential
from vienna_daily.core.flags import Flags
from vienna_daily.core.run_manifest import file_ref
from vienna_daily.plugins.protocols import UploadMayExistError
from vienna_daily.plugins.registry import Registry
from vienna_daily.publish.lock import LOCK_NAME, PublishLock
from vienna_daily.publish.log import (
    DATABASE,
    AlreadyPublishedError,
    NeedsReviewError,
    PublishError,
    PublishLog,
)

logger = logging.getLogger(__name__)

ReadCredential = Callable[[Config, str], str]


def is_real(config: Config, flags: Flags) -> bool:
    """True only when both switches are on: dry_run false and the real_publish flag."""
    return config.dry_run is False and flags.is_on("real_publish")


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
    flags: Flags,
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

    if not is_real(config, flags):
        reason = "dry_run is true" if config.dry_run else "the real_publish flag is off"
        logger.info(
            "DRY RUN (%s): would publish %s to %s as %s", reason, video.name, job.platform, key
        )
        return validate(PublishResult, {**result, "status": "dry_run"}, "publish result")

    _require_review_approval(job, video, sha, key)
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
        _require_review_approval(job, video, sha, key)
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
        may_exist = ""
        try:
            returned: Any = publisher.publish(job, video, credentials)
        except UploadMayExistError as exc:  # failed after the platform may hold the video
            may_exist = "the upload may exist: " + describe(exc, credentials)
        except Exception as exc:  # any plugin failure: recorded, then raised as PublishError
            failure = describe(exc, credentials)
        if may_exist:
            may_exist = may_exist[:MAX_ERROR]
            _record(log, key, "needs_review", clock, error=may_exist)
            logger.error("Publish needs review (attempt %d) %s: %s", attempt, key, may_exist)
            raise PublishError(_review_text(key, may_exist))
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


def _require_review_approval(job: PublishJob, video: Path, sha: str, key: str) -> None:
    """Require an unchanged, individually approved Stage 8 plan before a real upload."""
    plan_path = video.parent / f"publish_plan_{job.profile}.json"
    decision_path = video.parent / f"review_decision_{job.profile}.json"
    caption_path = video.parent / f"caption_{job.profile}.txt"
    if any(
        path.is_symlink() or path.is_junction() for path in (plan_path, decision_path, caption_path)
    ):
        raise PublishError("the review plan, decision and caption must not be links")
    if not plan_path.is_file() or not decision_path.is_file() or not caption_path.is_file():
        raise PublishError(
            f"real publish requires an approved Stage 8 plan, decision and caption for "
            f"{job.platform}/{job.profile}"
        )
    try:
        plan = validate(
            PublishPlan,
            json.loads(plan_path.read_text(encoding="utf-8")),
            str(plan_path),
        )
        decision = validate(
            ReviewDecision,
            json.loads(decision_path.read_text(encoding="utf-8")),
            str(decision_path),
        )
        if any(
            not Path(path).is_absolute()
            for path in (plan.fact.path, plan.caption.path, plan.render_manifest.path)
        ):
            raise PublishError("the Stage 8 plan must reference absolute input paths")
        current_plan = file_ref("publish_plan", plan_path)
        current_video = file_ref("video", video)
        current_fact = file_ref("fact", Path(plan.fact.path))
        current_caption = file_ref("caption", caption_path)
        current_manifest = file_ref("render_manifest", Path(plan.render_manifest.path))
        caption_text = caption_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError, ContractError) as exc:
        raise PublishError(f"the Stage 8 approval could not be verified: {exc}") from exc

    if caption_text != f"{plan.job.title}\n\n{plan.job.description}\n":
        raise PublishError("the approved caption does not match the publish plan")
    expected_job = validate(
        PublishJob,
        {**job.model_dump(), "video": str(video)},
        "publish job for Stage 8 approval",
    )
    if decision.decision != "approved" or decision.plan != current_plan:
        raise PublishError("the Stage 8 plan has no matching approval for this output")
    if (
        plan.job != expected_job
        or plan.result.key != key
        or plan.result.status != "dry_run"
        or plan.video != current_video
        or plan.video.sha256 != sha
        or plan.fact != current_fact
        or plan.caption != current_caption
        or plan.render_manifest != current_manifest
    ):
        raise PublishError("the Stage 8 plan no longer matches the approved output or caption")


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
        "publish.db row manually."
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
