"""data/store/publish.db: what was published where, so nothing is published twice.

One row per duplicate key (`<video sha256>:<platform>:<profile>`). A key whose row is
`succeeded` is never published again, nor one that `needs_review` (the plugin returned but
something is wrong: the upload may exist). `started` (the run stopped mid-attempt) and
`failed` rows may run again; `attempts` counts every try.

publish.db is precious (data/store, auto_migrate=False, docs/adr/0006): an older database is
refused and migrated only by `migrate_db --apply`. It is created only by the first real
publish; a dry run never opens it. Credentials are never stored here (core redacts them).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType

from vienna_daily.contracts import ContractError, validate
from vienna_daily.contracts.publish import PublishRecord
from vienna_daily.core.migrations import Database, MigrationError, load_migrations, migrate

DATABASE = Database(
    "publish.db",
    load_migrations("vienna_daily.publish"),
    auto_migrate=False,  # precious data: migrate only via migrate_db --apply
)


class PublishError(Exception):
    """A publish was refused or failed; the message never contains a credential."""


class AlreadyPublishedError(PublishError):
    """The duplicate key is already recorded as succeeded."""


class NeedsReviewError(PublishError):
    """The duplicate key needs a person's review before anything is published for it."""


FINISHED = ("succeeded", "failed", "needs_review")


class PublishLog:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None)  # explicit BEGINs
        self._conn.row_factory = sqlite3.Row
        try:
            migrate(self._conn, DATABASE, None)
        except MigrationError as exc:
            self._conn.close()
            raise PublishError(str(exc)) from exc

    def __enter__(self) -> PublishLog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def get(self, key: str) -> PublishRecord | None:
        row = self._conn.execute("SELECT * FROM publish_log WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return validate(PublishRecord, dict(row), f"publish.db row {key}")
        except ContractError as exc:
            raise PublishError(str(exc)) from None

    def begin(self, record: PublishRecord) -> int:
        """Record that an attempt starts (status started) and return its attempt number.
        Under the write lock: AlreadyPublishedError if the key succeeded meanwhile."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            current = self.get(record.key)
            if current is not None and current.status == "succeeded":
                raise AlreadyPublishedError(f"{record.key} is already published")
            if current is not None and current.status == "needs_review":
                raise NeedsReviewError(f"{record.key} needs review: {current.error}")
            attempts = (current.attempts if current else 0) + 1
            self._conn.execute(
                "INSERT INTO publish_log (key, video_sha256, platform, profile, fact_date, "
                "status, attempts, started_at) VALUES (?, ?, ?, ?, ?, 'started', ?, ?) "
                "ON CONFLICT (key) DO UPDATE SET status = 'started', attempts = excluded.attempts,"
                " started_at = excluded.started_at, finished_at = '', error = ''",
                (
                    record.key,
                    record.video_sha256,
                    record.platform,
                    record.profile,
                    record.fact_date,
                    attempts,
                    record.started_at,
                ),
            )
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return attempts

    def finish(
        self, key: str, status: str, at: str, remote_id: str = "", url: str = "", error: str = ""
    ) -> None:
        """Close the started attempt of `key` as succeeded, failed or needs_review."""
        if status not in FINISHED:
            raise PublishError(f"{status!r} is not a finished status")
        cursor = self._conn.execute(
            "UPDATE publish_log SET status = ?, finished_at = ?, remote_id = ?, url = ?, "
            "error = ? WHERE key = ? AND status = 'started'",
            (status, at, remote_id, url, error, key),
        )
        if cursor.rowcount != 1:
            raise PublishError(f"{key} has no started attempt to finish")
