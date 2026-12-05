"""Tests for vienna_daily.content.store (SQLite fact store + repeat check)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from content_fakes import PERSIAN_SHORT, force_status, stored_fact

from vienna_daily.content.store import (
    DATABASE,
    ApprovalError,
    FactStore,
    StoreError,
    similarity,
    word_set,
)
from vienna_daily.contracts import StoredFact
from vienna_daily.core.migrations import migrate
from vienna_daily.core.safe_files import sha256


def _fact(day: str, english: str, topic: str = "topic") -> StoredFact:
    return stored_fact(
        date=day,
        topic=topic,
        english=english,
        persian=PERSIAN_SHORT,
        sources=({"title": "wien.gv.at", "url": "https://www.wien.gv.at/x", "resolved": True},),
        status="draft",
        created_at=f"{day}T08:00:00+01:00",
    )


def test_word_set_normalises() -> None:
    assert word_set("The U-Bahn, the U6!") == frozenset({"u", "bahn", "u6"})
    assert word_set("") == frozenset()


def test_similarity() -> None:
    assert similarity("Vienna has trams.", "vienna HAS trams") == 1.0
    assert similarity("Vienna trams", "Salzburg mountains") == 0.0
    assert similarity("", "") == 0.0
    # {vienna, trams, run, all, night} vs {vienna, trams, run, every, day}: 3 of 7
    assert similarity("Vienna trams run all night", "Vienna trams run every day") == 3 / 7


def test_add_and_recent(tmp_path: Path) -> None:
    with FactStore(tmp_path / "sub" / "content.db", 0.6) as store:
        store.add(_fact("2026-12-01", "First fact about trams."))
        store.add(_fact("2026-12-03", "Third fact about coffee."))
        store.add(_fact("2026-12-02", "Second fact about parks."))
        recent = store.recent(2)
        assert [f.date for f in recent] == ["2026-12-03", "2026-12-02"]
        assert recent[0].sources[0].url == "https://www.wien.gv.at/x"
        assert recent[0].persian == PERSIAN_SHORT
        assert [f.date for f in store.recent(5, exclude_date="2026-12-03")] == [
            "2026-12-02",
            "2026-12-01",
        ]
        assert store.recent(0) == []


def test_for_topic(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        for day in ("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"):
            store.add(_fact(day, f"Tram fact {day}.", topic="trams"))
        store.add(_fact("2026-12-05", "Coffee fact.", topic="coffee"))
        assert [f.date for f in store.for_topic("trams", 3)] == [
            "2026-12-04",
            "2026-12-03",
            "2026-12-02",
        ]
        assert [f.date for f in store.for_topic("trams", 3, exclude_date="2026-12-04")] == [
            "2026-12-03",
            "2026-12-02",
            "2026-12-01",
        ]
        assert store.for_topic("coffee", 3)[0].english == "Coffee fact."
        assert store.for_topic("parks", 3) == []
        assert store.for_topic("trams", 0) == []


def test_only_drafts_are_replaced(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        assert store.get("2026-12-01") is None
        store.check_replaceable("2026-12-01")  # nothing stored yet: fine
        store.add(_fact("2026-12-01", "Draft text."))
        store.check_replaceable("2026-12-01")  # a draft: fine
        store.add(_fact("2026-12-01", "Published text."))  # replaces the draft
        force_status(tmp_path / "content.db", "2026-12-01", "published")
        with pytest.raises(StoreError, match="status 'published' and is protected"):
            store.check_replaceable("2026-12-01")
        with pytest.raises(StoreError, match="protected"):
            store.add(_fact("2026-12-01", "New draft."))
        kept = store.get("2026-12-01")  # unchanged
        assert kept is not None and (kept.english, kept.status) == ("Published text.", "published")


def test_audit_trail_round_trip(tmp_path: Path) -> None:
    verification = {
        "verdict": "SUPPORTED",
        "answer": "SUPPORTED\nWhy.",
        "sources": [],
        "official_source": False,
    }
    fact = stored_fact(
        "2026-12-01",
        "topic",
        "English.",
        PERSIAN_SHORT,
        (),
        "draft",
        "t",
        research_answer="Grounded answer.",
        verification=verification,
    )
    db = tmp_path / "content.db"
    with FactStore(db, 0.6) as store:
        store.add(fact)
    with FactStore(db, 0.6) as reopened:
        assert reopened.get("2026-12-01") == fact


def test_old_database_is_migrated(tmp_path: Path) -> None:
    db = tmp_path / "content.db"
    old = sqlite3.connect(db)  # schema of Stage 4 / 4.1: no audit columns
    with old:
        old.execute(
            "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT NOT NULL UNIQUE,"
            " topic TEXT NOT NULL, english TEXT NOT NULL, persian TEXT NOT NULL,"
            " sources TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        old.execute(
            "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
            " VALUES ('2026-12-01', 't', 'Old fact.', 'x', '[]', 'draft', 't')"
        )
    old.close()
    file_before = sha256(db)
    # content.db is precious: a normal open refuses, changes nothing, writes no backup.
    with pytest.raises(StoreError, match=r"not migrated automatically: run .*migrate_db --apply"):
        FactStore(db, 0.6)
    assert sha256(db) == file_before
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    report = migrate(conn, DATABASE, tmp_path / "backups", explicit=True)  # = migrate_db --apply
    conn.close()
    assert report.backup is not None and report.adopted
    with FactStore(db, 0.6) as store:
        legacy = store.get("2026-12-01")
        assert legacy is not None
        assert (legacy.english, legacy.research_answer, legacy.verification) == (
            "Old fact.",
            "",
            None,
        )
        store.add(_fact("2026-12-02", "New fact."))  # new columns are writable
        assert [f.date for f in store.all()] == ["2026-12-01", "2026-12-02"]
    assert len(list((tmp_path / "backups").iterdir())) == 1


def test_a_new_content_database_is_created_at_the_latest_version(tmp_path: Path) -> None:
    """Refusing applies to existing data only: a missing content.db is simply created."""
    with FactStore(tmp_path / "content.db", 0.6):
        pass
    conn = sqlite3.connect(tmp_path / "content.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == DATABASE.latest
    conn.close()


HASH = "a" * 64


def test_set_status_only_from_draft(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        with pytest.raises(StoreError, match="No fact stored"):
            store.set_status("2026-12-01", "approved", "t", HASH)
        store.add(_fact("2026-12-01", "Draft."))
        with pytest.raises(StoreError, match="only set approved or rejected"):
            store.set_status("2026-12-01", "published", "t")
        assert store.approved("2026-12-01", tmp_path) is None
        with pytest.raises(StoreError, match="Approving needs the content SHA-256"):
            store.set_status("2026-12-01", "approved", "t")
        with pytest.raises(StoreError, match="only approving takes one"):
            store.set_status("2026-12-01", "rejected", "t", HASH)
        updated = store.set_status("2026-12-01", "approved", "2026-12-01T10:00:00+01:00", HASH)
        assert (updated.status, updated.approved_at, updated.rejected_at) == (
            "approved",
            "2026-12-01T10:00:00+01:00",
            "",
        )
        assert updated.approved_sha256 == HASH
        with pytest.raises(ApprovalError, match="cannot be read"):  # no fact file here
            store.approved("2026-12-01", tmp_path)
        with pytest.raises(StoreError, match="only drafts can be reviewed"):
            store.set_status("2026-12-01", "rejected", "t")
        with pytest.raises(StoreError, match="protected"):
            store.add(_fact("2026-12-01", "Replacement."))
        store.add(_fact("2026-12-02", "Other."))
        rejected = store.set_status("2026-12-02", "rejected", "2026-12-02T10:00:00+01:00")
        assert (rejected.status, rejected.rejected_at) == ("rejected", "2026-12-02T10:00:00+01:00")
        assert store.approved("2026-12-02", tmp_path) is None
        assert store.approved("2026-12-09", tmp_path) is None


def test_rejected_fact_is_replaced_and_kept_in_history(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        store.add(_fact("2026-12-01", "First try."))
        store.set_status("2026-12-01", "rejected", "2026-12-01T10:00:00+01:00")
        store.check_replaceable("2026-12-01")  # rejected: may be remade
        new = stored_fact(
            "2026-12-01", "topic", "Second try.", PERSIAN_SHORT, (), "draft", "2026-12-01T11:00"
        )
        store.add(new)
        assert store.get("2026-12-01") == new  # rejected_at cleared on the new draft
        assert store.history("2026-12-01") == [
            (
                stored_fact(
                    "2026-12-01",
                    "topic",
                    "First try.",
                    PERSIAN_SHORT,
                    ({"title": "wien.gv.at", "url": "https://www.wien.gv.at/x", "resolved": True},),
                    "rejected",
                    "2026-12-01T08:00:00+01:00",
                    rejected_at="2026-12-01T10:00:00+01:00",
                ),
                "2026-12-01T11:00",
            )
        ]
        store.add(_fact("2026-12-01", "Third try."))  # draft over draft: no history row
        assert len(store.history("2026-12-01")) == 1
        assert store.history("2026-12-02") == []


def test_approved_fact_is_never_replaced(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        store.add(_fact("2026-12-01", "Approved text."))
        store.set_status("2026-12-01", "approved", "t", HASH)
        with pytest.raises(StoreError, match="only drafts and rejected facts can be replaced"):
            store.add(_fact("2026-12-01", "New."))
        fact = store.get("2026-12-01")
        assert fact is not None and fact.english == "Approved text."
        assert store.history("2026-12-01") == []


def test_add_same_date_replaces(tmp_path: Path) -> None:
    db = tmp_path / "content.db"
    with FactStore(db, 0.6) as store:
        store.add(_fact("2026-12-01", "Old text."))
        store.add(_fact("2026-12-01", "New text.", topic="other"))
    with FactStore(db, 0.6) as reopened:  # persisted on disk
        facts = reopened.all()
    assert len(facts) == 1
    assert (facts[0].english, facts[0].topic) == ("New text.", "other")


def test_is_repeat(tmp_path: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as store:
        store.add(_fact("2026-12-01", "The Ringstrasse is about 5.3 kilometres long."))
        assert store.is_repeat("The Ringstrasse is about 5.3 kilometres long!")
        assert store.is_repeat("Ringstrasse: about 5.3 kilometres long, a lovely walk.")
        assert not store.is_repeat("Vienna has more than 1,000 drinking fountains.")
        # The same date never counts as a repeat of itself (re-running a date).
        assert not store.is_repeat(
            "The Ringstrasse is about 5.3 kilometres long.", exclude_date="2026-12-01"
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_threshold(tmp_path: Path, threshold: float) -> None:
    with pytest.raises(StoreError):
        FactStore(tmp_path / "content.db", threshold)
