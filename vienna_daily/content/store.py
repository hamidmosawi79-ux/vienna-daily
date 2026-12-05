"""SQLite store of daily facts (data/store/content.db) with a word-set repeat check."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from vienna_daily.contracts import (
    ROW_CONTENT_FIELDS,
    ContractError,
    FactFile,
    StoredFact,
    content_sha256,
    fact_file_path,
    read_fact_file,
    validate,
)
from vienna_daily.core.migrations import (
    Database,
    MigrationError,
    load_migrations,
    migrate,
)

# Very common English words carry no meaning for "is this the same fact?" and would inflate
# the overlap between any two sentences, so they are left out of the word sets.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
    ]
)
_WORD = re.compile(r"\w+", re.UNICODE)

# Schema: numbered SQL files in vienna_daily/content/migrations (docs/adr/0003).
DATABASE = Database(
    "content.db",
    load_migrations("vienna_daily.content"),
    # Columns that code before migrations added on open; used only to adopt such databases.
    legacy_columns={
        "facts": (
            ("research_answer", "TEXT NOT NULL DEFAULT ''"),
            ("verification", "TEXT NOT NULL DEFAULT 'null'"),
            ("approved_at", "TEXT NOT NULL DEFAULT ''"),
            ("rejected_at", "TEXT NOT NULL DEFAULT ''"),
        )
    },
    auto_migrate=False,  # precious data: migrate only via migrate_db --apply
)
# Every column of a fact row except its id, in table order.
_FACT_COLUMNS = (
    "date, topic, english, persian, sources, status, created_at, "
    "research_answer, verification, approved_at, rejected_at, approved_sha256"
)


class StoreError(Exception):
    """Raised when a fact cannot be stored or read."""


class ApprovalError(StoreError, ContractError):
    """An approved fact may not be used: its content changed after the approval (a
    ContractError per docs/adr/0004, and a StoreError for the CLI)."""


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sources_json(fact: StoredFact) -> str:
    return json.dumps([source.model_dump() for source in fact.sources], ensure_ascii=False)


def _verification_json(fact: StoredFact) -> str:
    verification = fact.verification
    return json.dumps(
        verification.model_dump(mode="json") if verification is not None else None,
        ensure_ascii=False,
    )


def word_set(text: str) -> frozenset[str]:
    """Lower-case words of `text` (Unicode-normalised, punctuation and stopwords removed)."""
    normalised = unicodedata.normalize("NFKC", text).casefold()
    return frozenset(w for w in _WORD.findall(normalised) if w not in STOPWORDS)


def similarity(first: str, second: str) -> float:
    """Jaccard similarity of the two word sets: 0.0 (nothing shared) to 1.0 (same words)."""
    a, b = word_set(first), word_set(second)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


STATUS_DRAFT = "draft"
STATUS_APPROVED = "approved"  # the ONLY status later stages (video, publishing) may use
STATUS_REJECTED = "rejected"
_REPLACEABLE = (STATUS_DRAFT, STATUS_REJECTED)  # a new draft may overwrite these


def _to_fact(row: sqlite3.Row) -> StoredFact:
    """A facts / facts_history row as the StoredFact contract (validated: a row that does not
    match is a StoreError naming the date and field, not a wrong fact downstream)."""
    try:
        return validate(
            StoredFact,
            {
                "date": row["date"],
                "topic": row["topic"],
                "english": row["english"],
                "persian": row["persian"],
                "sources": json.loads(row["sources"]),
                "status": row["status"],
                "created_at": row["created_at"],
                "research_answer": row["research_answer"],
                "verification": json.loads(row["verification"]),
                "approved_at": row["approved_at"],
                "rejected_at": row["rejected_at"],
                "approved_sha256": row["approved_sha256"],
            },
            f"content.db fact {row['date']}",
        )
    except (ContractError, ValueError) as exc:
        raise StoreError(str(exc)) from exc


class FactStore:
    """Facts keyed by date.

    Adding a fact for a date that already has one replaces it only if the stored fact is a
    draft or was rejected (a rejected fact is first copied to facts_history). Any other status
    (approved, later published) is protected and add() refuses. Only a human review moves a
    draft to approved or rejected (set_status).
    """

    def __init__(self, db_path: Path | str, threshold: float) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise StoreError(f"Repeat threshold must be between 0 and 1, got {threshold}")
        self.db_path = Path(db_path)
        self.threshold = threshold
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        try:
            # content.db is precious: an older one is refused here (MigrationNeeded) and
            # migrated only by devtools/migrate_db --apply. A new one is created at the latest.
            migrate(self._conn, DATABASE, None)
        except MigrationError as exc:
            self._conn.close()
            raise StoreError(str(exc)) from exc

    def __enter__(self) -> FactStore:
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

    def get(self, day: str) -> StoredFact | None:
        """The stored fact for `day` (YYYY-MM-DD), or None."""
        rows = self._rows("SELECT * FROM facts WHERE date = ?", (day,))
        return rows[0] if rows else None

    def check_replaceable(self, day: str) -> None:
        """Raise StoreError if `day` has a fact that may not be replaced (not draft/rejected)."""
        existing = self.get(day)
        if existing is not None and existing.status not in _REPLACEABLE:
            raise StoreError(
                f"The fact for {day} has status '{existing.status}' and is protected; "
                "only drafts and rejected facts can be replaced"
            )

    def add(self, fact: StoredFact) -> None:
        """Insert the fact, or replace the same date's draft or rejected fact.

        A replaced rejected fact is copied to facts_history first (replaced_at = the new
        fact's created_at), in the same transaction as the replacement.
        """
        if fact.status != STATUS_DRAFT or fact.approved_sha256 or fact.approved_at:
            raise StoreError(
                "add() stores new drafts only; a decision is made by human review (set_status)"
            )
        self.check_replaceable(fact.date)  # single-writer CLI: no concurrent writers expected
        existing = self.get(fact.date)
        with self._conn:
            if existing is not None and existing.status == STATUS_REJECTED:
                self._conn.execute(
                    f"INSERT INTO facts_history ({_FACT_COLUMNS}, replaced_at) "
                    f"SELECT {_FACT_COLUMNS}, ? FROM facts WHERE date = ?",
                    (fact.created_at, fact.date),
                )
            self._conn.execute(
                """
                INSERT INTO facts (date, topic, english, persian, sources, status, created_at,
                                   research_answer, verification, approved_at, rejected_at,
                                   approved_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    topic = excluded.topic, english = excluded.english,
                    persian = excluded.persian, sources = excluded.sources,
                    status = excluded.status, created_at = excluded.created_at,
                    research_answer = excluded.research_answer,
                    verification = excluded.verification,
                    approved_at = excluded.approved_at, rejected_at = excluded.rejected_at,
                    approved_sha256 = excluded.approved_sha256
                """,
                (
                    fact.date,
                    fact.topic,
                    fact.english,
                    fact.persian,
                    _sources_json(fact),
                    fact.status,
                    fact.created_at,
                    fact.research_answer,
                    _verification_json(fact),
                    fact.approved_at,
                    fact.rejected_at,
                    fact.approved_sha256,
                ),
            )

    def history(self, day: str) -> list[tuple[StoredFact, str]]:
        """Replaced rejected facts for `day` as (fact, replaced_at), oldest first."""
        rows = self._conn.execute(
            "SELECT * FROM facts_history WHERE date = ? ORDER BY id", (day,)
        ).fetchall()
        return [(_to_fact(row), row["replaced_at"]) for row in rows]

    def set_status(
        self,
        day: str,
        status: str,
        at: str,
        approved_sha256: str = "",
        *,
        from_status: str = STATUS_DRAFT,
        content: StoredFact | None = None,
    ) -> StoredFact:
        """Human review: move the fact for `day` from `from_status` to approved or rejected,
        stamped `at`. Approving needs the content_sha256 of the fact file the human saw: the
        approval is bound to that content (docs/adr/0004). from_status "approved" is only for
        re-deciding an approval that is no longer valid (review checks that first).

        `content` (re-approving changed content only, after the content gates passed again):
        the row's content fields are replaced by it; the previous row is copied to
        facts_history first (replaced_at = `at`), in the same transaction."""
        if from_status not in (STATUS_DRAFT, STATUS_APPROVED):
            raise StoreError(
                f"A review starts from a draft or an approved fact, not {from_status!r}"
            )
        if status not in (STATUS_APPROVED, STATUS_REJECTED):
            raise StoreError(f"A review can only set approved or rejected, not {status!r}")
        if (status == STATUS_APPROVED) != bool(_SHA256.fullmatch(approved_sha256)):
            raise StoreError("Approving needs the content SHA-256 (and only approving takes one)")
        if content is not None and (
            status != STATUS_APPROVED or from_status != STATUS_APPROVED or content.date != day
        ):
            raise StoreError("New content is only taken when re-approving the same date")
        existing = self.get(day)
        if existing is None:
            raise StoreError(f"No fact stored for {day}")
        if existing.status != from_status:
            raise StoreError(
                f"The fact for {day} has status '{existing.status}'; only drafts can be reviewed"
            )
        column = "approved_at" if status == STATUS_APPROVED else "rejected_at"
        with self._conn:
            if content is not None:
                self._conn.execute(
                    f"INSERT INTO facts_history ({_FACT_COLUMNS}, replaced_at) "
                    f"SELECT {_FACT_COLUMNS}, ? FROM facts WHERE date = ? AND status = ?",
                    (at, day, from_status),
                )
                self._conn.execute(
                    "UPDATE facts SET topic = ?, english = ?, persian = ?, sources = ?, "
                    "research_answer = ?, verification = ? WHERE date = ? AND status = ?",
                    (
                        content.topic,
                        content.english,
                        content.persian,
                        _sources_json(content),
                        content.research_answer,
                        _verification_json(content),
                        day,
                        from_status,
                    ),
                )
            changed = self._conn.execute(
                f"UPDATE facts SET status = ?, {column} = ?, approved_sha256 = ? "
                "WHERE date = ? AND status = ?",
                (status, at, approved_sha256, day, from_status),
            ).rowcount
            if changed != 1:  # raising inside `with` rolls the update back
                raise StoreError(f"The fact for {day} changed during the review; nothing changed")
        updated = self.get(day)
        assert updated is not None  # the row was just read and updated
        return updated

    def approved(self, day: str, content_dir: Path) -> FactFile | None:
        """The approved fact for `day` (its validated fact file), or None if there is no
        approved fact. Later stages must use only this (docs/adr/0004).

        The approval is bound to the content: ApprovalError if the fact file's content no
        longer has the SHA-256 recorded at approval, if content.db's row and the file differ,
        or if the file is not marked approved. Any change after approval invalidates it.
        """
        row = self.get(day)
        if row is None or row.status != STATUS_APPROVED:
            return None
        if not row.approved_sha256:
            raise ApprovalError(
                f"The fact for {day} is approved but has no content SHA-256 (approved before "
                "approvals were bound to content); it cannot be used"
            )
        try:
            fact = read_fact_file(fact_file_path(content_dir, day))
        except ContractError as exc:
            raise ApprovalError(f"The approved fact for {day} cannot be read: {exc}") from exc
        actual = content_sha256(fact)
        if actual != row.approved_sha256:
            raise ApprovalError(
                f"The fact for {day} changed after approval: approved content SHA-256 "
                f"{row.approved_sha256}, now {actual}. The approval is invalid"
            )
        if fact.status != STATUS_APPROVED:
            raise ApprovalError(f"The fact file for {day} is not marked approved ({fact.status})")
        file_content = fact.model_dump(mode="json", include=set(ROW_CONTENT_FIELDS))
        row_content = row.model_dump(mode="json", include=set(ROW_CONTENT_FIELDS))
        if file_content != row_content:
            changed = sorted(k for k in ROW_CONTENT_FIELDS if file_content[k] != row_content[k])
            raise ApprovalError(
                f"content.db and the fact file for {day} differ after approval ({changed}); "
                "the approval is invalid"
            )
        return fact

    def _rows(self, query: str, params: Sequence[Any]) -> list[StoredFact]:
        return [_to_fact(row) for row in self._conn.execute(query, params).fetchall()]

    def recent(self, n: int, exclude_date: str | None = None) -> list[StoredFact]:
        """The `n` most recent facts by date, newest first (optionally skipping one date)."""
        if n <= 0:
            return []
        return self._rows(
            "SELECT * FROM facts WHERE date IS NOT ? ORDER BY date DESC LIMIT ?",
            (exclude_date, n),
        )

    def for_topic(self, topic: str, n: int, exclude_date: str | None = None) -> list[StoredFact]:
        """The `n` most recent facts for `topic`, newest first (optionally skipping a date)."""
        if n <= 0:
            return []
        return self._rows(
            "SELECT * FROM facts WHERE topic = ? AND date IS NOT ? ORDER BY date DESC LIMIT ?",
            (topic, exclude_date, n),
        )

    def all(self) -> list[StoredFact]:
        return self._rows("SELECT * FROM facts ORDER BY date", ())

    def is_repeat(self, text: str, exclude_date: str | None = None) -> bool:
        """True if `text` is as similar as the threshold (or more) to any stored English fact."""
        return any(
            similarity(text, fact.english) >= self.threshold
            for fact in self.all()
            if fact.date != exclude_date
        )
