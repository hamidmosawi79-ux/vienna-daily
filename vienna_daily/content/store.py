"""SQLite store of daily facts (data/store/content.db) with a word-set repeat check."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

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

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    topic TEXT NOT NULL,
    english TEXT NOT NULL,
    persian TEXT NOT NULL,
    sources TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    research_answer TEXT NOT NULL DEFAULT '',
    verification TEXT NOT NULL DEFAULT 'null',
    approved_at TEXT NOT NULL DEFAULT '',
    rejected_at TEXT NOT NULL DEFAULT ''
)
"""
# Columns added after the first schema: (name, definition). Older databases get them on open.
_ADDED_COLUMNS = (
    ("research_answer", "TEXT NOT NULL DEFAULT ''"),
    ("verification", "TEXT NOT NULL DEFAULT 'null'"),
    ("approved_at", "TEXT NOT NULL DEFAULT ''"),
    ("rejected_at", "TEXT NOT NULL DEFAULT ''"),
)
# Every column of a fact row except its id, in table order.
_FACT_COLUMNS = (
    "date, topic, english, persian, sources, status, created_at, "
    "research_answer, verification, approved_at, rejected_at"
)
# Rejected facts that were replaced by a new draft for the same date (audit trail).
_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    topic TEXT NOT NULL,
    english TEXT NOT NULL,
    persian TEXT NOT NULL,
    sources TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    research_answer TEXT NOT NULL,
    verification TEXT NOT NULL,
    approved_at TEXT NOT NULL,
    rejected_at TEXT NOT NULL,
    replaced_at TEXT NOT NULL
)
"""


class StoreError(Exception):
    """Raised when a fact cannot be stored or read."""


@dataclass(frozen=True)
class StoredFact:
    date: str  # YYYY-MM-DD
    topic: str
    english: str
    persian: str
    sources: tuple[dict[str, Any], ...]
    status: str
    created_at: str  # ISO 8601
    research_answer: str = ""  # grounded answer the fact was written from (audit trail)
    verification: dict[str, Any] | None = None  # {"verdict", "answer", "sources", ...}
    approved_at: str = ""  # ISO 8601, set by a human approval
    rejected_at: str = ""  # ISO 8601, set by a human rejection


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
    return StoredFact(
        date=row["date"],
        topic=row["topic"],
        english=row["english"],
        persian=row["persian"],
        sources=tuple(json.loads(row["sources"])),
        status=row["status"],
        created_at=row["created_at"],
        research_answer=row["research_answer"],
        verification=json.loads(row["verification"]),
        approved_at=row["approved_at"],
        rejected_at=row["rejected_at"],
    )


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
        with self._conn:
            self._conn.execute(_SCHEMA)
            present = {row["name"] for row in self._conn.execute("PRAGMA table_info(facts)")}
            for name, definition in _ADDED_COLUMNS:
                if name not in present:  # database created by an older version
                    self._conn.execute(f"ALTER TABLE facts ADD COLUMN {name} {definition}")
            self._conn.execute(_HISTORY_SCHEMA)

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
                                   research_answer, verification, approved_at, rejected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    topic = excluded.topic, english = excluded.english,
                    persian = excluded.persian, sources = excluded.sources,
                    status = excluded.status, created_at = excluded.created_at,
                    research_answer = excluded.research_answer,
                    verification = excluded.verification,
                    approved_at = excluded.approved_at, rejected_at = excluded.rejected_at
                """,
                (
                    fact.date,
                    fact.topic,
                    fact.english,
                    fact.persian,
                    json.dumps(list(fact.sources), ensure_ascii=False),
                    fact.status,
                    fact.created_at,
                    fact.research_answer,
                    json.dumps(fact.verification, ensure_ascii=False),
                    fact.approved_at,
                    fact.rejected_at,
                ),
            )

    def history(self, day: str) -> list[tuple[StoredFact, str]]:
        """Replaced rejected facts for `day` as (fact, replaced_at), oldest first."""
        rows = self._conn.execute(
            "SELECT * FROM facts_history WHERE date = ? ORDER BY id", (day,)
        ).fetchall()
        return [(_to_fact(row), row["replaced_at"]) for row in rows]

    def set_status(self, day: str, status: str, at: str) -> StoredFact:
        """Human review: move the draft for `day` to approved or rejected, stamped `at`."""
        if status not in (STATUS_APPROVED, STATUS_REJECTED):
            raise StoreError(f"A review can only set approved or rejected, not {status!r}")
        existing = self.get(day)
        if existing is None:
            raise StoreError(f"No fact stored for {day}")
        if existing.status != STATUS_DRAFT:
            raise StoreError(
                f"The fact for {day} has status '{existing.status}'; only drafts can be reviewed"
            )
        column = "approved_at" if status == STATUS_APPROVED else "rejected_at"
        with self._conn:
            self._conn.execute(
                f"UPDATE facts SET status = ?, {column} = ? WHERE date = ? AND status = ?",
                (status, at, day, STATUS_DRAFT),
            )
        updated = self.get(day)
        assert updated is not None  # the row was just read and updated
        return updated

    def approved(self, day: str) -> StoredFact | None:
        """The fact for `day` only if a human approved it. Later stages must use only this."""
        fact = self.get(day)
        return fact if fact is not None and fact.status == STATUS_APPROVED else None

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
