"""SQLite store of daily facts (data/work/content.db) with a word-set repeat check."""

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
    verification TEXT NOT NULL DEFAULT 'null'
)
"""
# Columns added after the first schema: (name, definition). Older databases get them on open.
_ADDED_COLUMNS = (
    ("research_answer", "TEXT NOT NULL DEFAULT ''"),
    ("verification", "TEXT NOT NULL DEFAULT 'null'"),
)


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
    verification: dict[str, Any] | None = None  # {"verdict", "answer", "sources"}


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


class FactStore:
    """Facts keyed by date.

    Adding a fact for a date that already has one replaces it only while the stored fact is
    still a draft; any other status (e.g. a published fact) is protected and add() refuses.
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
        """Raise StoreError if `day` already has a fact that is no longer a draft."""
        existing = self.get(day)
        if existing is not None and existing.status != STATUS_DRAFT:
            raise StoreError(
                f"The fact for {day} has status '{existing.status}' and is protected; "
                "only drafts can be replaced"
            )

    def add(self, fact: StoredFact) -> None:
        """Insert the fact, or replace the same date's fact if that one is still a draft."""
        self.check_replaceable(fact.date)  # single-writer CLI: no concurrent writers expected
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO facts (date, topic, english, persian, sources, status, created_at,
                                   research_answer, verification)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    topic = excluded.topic, english = excluded.english,
                    persian = excluded.persian, sources = excluded.sources,
                    status = excluded.status, created_at = excluded.created_at,
                    research_answer = excluded.research_answer,
                    verification = excluded.verification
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
                ),
            )

    def _rows(self, query: str, params: Sequence[Any]) -> list[StoredFact]:
        rows = self._conn.execute(query, params).fetchall()
        return [
            StoredFact(
                date=row["date"],
                topic=row["topic"],
                english=row["english"],
                persian=row["persian"],
                sources=tuple(json.loads(row["sources"])),
                status=row["status"],
                created_at=row["created_at"],
                research_answer=row["research_answer"],
                verification=json.loads(row["verification"]),
            )
            for row in rows
        ]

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
