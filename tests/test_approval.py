"""Stage 5.5 item 1b: an approval is bound to the content it approved (docs/adr/0004)."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.content.daily_fact import approved_overlay_spec, review
from vienna_daily.content.store import DATABASE, ApprovalError, FactStore, StoreError
from vienna_daily.contracts import (
    CONTENT_FIELDS,
    ROW_CONTENT_FIELDS,
    FactFile,
    StoredFact,
    canonical_content,
    content_sha256,
    fact_file_path,
    read_fact_file,
    validate,
    write_fact_file,
)
from vienna_daily.core.migrations import migrate, table_checksums

FIXTURE = Path(__file__).parent / "contracts" / "fixtures" / "fact_file_v1.json"
DAY = "2026-11-30"
AT = "2026-11-30T09:00:00+01:00"
# Golden value: the canonical serialization must never change silently (it would invalidate
# every approval made before). Changing it is a contract change with its own migration.
# Not a secret: the SHA-256 of the public test fixture above (detect-secrets sees hex entropy).
FIXTURE_SHA256 = (
    "7b8c17efa8015649af337e1279e35de21d3732911c568e16882c8eae42746a76"  # pragma: allowlist secret
)


def draft() -> FactFile:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return validate(FactFile, {**data, "status": "draft", "approved_at": ""}, "fixture")


@pytest.fixture
def content(tmp_path: Path) -> Path:
    return tmp_path / "content"


@pytest.fixture
def store(tmp_path: Path, content: Path) -> Any:
    """A store holding the fixture fact as a draft (row + file), then approved by review."""
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, row, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)
        assert review(DAY, "approve", fact_store, content, lambda: _now(), lambda _: "y")
        yield fact_store


def _now() -> Any:
    from datetime import datetime

    return datetime.fromisoformat(AT)


def edit_file(content: Path, **changes: Any) -> None:
    path = fact_file_path(content, DAY)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **changes}, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------------- the hash


def test_the_canonical_form_is_stable() -> None:
    fact = read_fact_file(FIXTURE)
    assert content_sha256(fact) == FIXTURE_SHA256
    text = canonical_content(fact).decode("utf-8")
    assert '"status"' not in text and '"approved_at"' not in text and '"models"' not in text
    assert " " not in text.split('"english"')[0]  # compact separators


def test_review_binds_the_approval_to_the_content(store: FactStore, content: Path) -> None:
    row = store.get(DAY)
    assert row is not None and row.approved_sha256 == content_sha256(draft())
    fact = store.approved(DAY, content)
    assert fact is not None and (fact.status, fact.approved_at) == ("approved", AT)


def test_rejecting_stores_no_hash(tmp_path: Path, content: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, row, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)
        assert review(DAY, "reject", fact_store, content, _now, lambda _: "y")
        stored = fact_store.get(DAY)
        assert stored is not None and stored.approved_sha256 == ""


# ------------------------------------------------- any change after approval invalidates


CHANGES = {
    "date": "2026-11-29",
    "category": "food",
    "topic": "Another topic",
    "english": "A different English text.",
    "persian": "متن دیگر",
    "research_answer": "Another answer.",
    "sources": [{"title": "x", "url": "https://x.example", "resolved": True}],
    "screen_source": "x.example",
    "verification": {
        "verdict": "SUPPORTED",
        "answer": "S",
        "sources": [],
        "official_source": False,
    },
}


def test_every_content_field_is_covered() -> None:
    assert set(CHANGES) == set(CONTENT_FIELDS)


@pytest.mark.parametrize("field", sorted(CHANGES))
def test_a_changed_fact_file_invalidates_the_approval(
    store: FactStore, content: Path, field: str
) -> None:
    edit_file(content, **{field: CHANGES[field]})
    with pytest.raises(ApprovalError, match="changed after approval"):
        store.approved(DAY, content)


@pytest.mark.parametrize(
    "changes",
    [
        {"models": {"research": "other"}},
        {"token_usage": {"total": 1}},
        {"created_at": "2026-01-01T00:00:00+01:00"},
        {"approved_at": "2026-12-31T00:00:00+01:00"},
    ],
)
def test_audit_fields_do_not_invalidate_the_approval(
    store: FactStore, content: Path, changes: dict[str, Any]
) -> None:
    edit_file(content, **changes)
    assert store.approved(DAY, content) is not None


def test_a_changed_database_row_invalidates_the_approval(
    store: FactStore, content: Path, tmp_path: Path
) -> None:
    conn = sqlite3.connect(tmp_path / "content.db")
    conn.execute("UPDATE facts SET english = 'Edited in the database.' WHERE date = ?", (DAY,))
    conn.commit()
    conn.close()
    with pytest.raises(ApprovalError, match=r"differ after approval \(\['english'\]\)"):
        store.approved(DAY, content)


def test_a_file_no_longer_marked_approved_is_refused(store: FactStore, content: Path) -> None:
    edit_file(content, status="draft")
    with pytest.raises(ApprovalError, match="not marked approved"):
        store.approved(DAY, content)


def test_a_missing_or_broken_file_is_refused(store: FactStore, content: Path) -> None:
    fact_file_path(content, DAY).write_text("{", encoding="utf-8")
    with pytest.raises(ApprovalError, match="cannot be read"):
        store.approved(DAY, content)


def test_an_approval_without_a_hash_is_refused(tmp_path: Path, content: Path) -> None:
    """A fact approved before approvals were bound to content cannot be used."""
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "created_at"})
        fact_store.add(validate(StoredFact, {**row, "status": "approved"}, "row"))
        with pytest.raises(ApprovalError, match="no content SHA-256"):
            fact_store.approved(DAY, content)


# --------------------------------------------------------------------- render refuses


def test_render_uses_only_an_intact_approved_fact(store: FactStore, content: Path) -> None:
    spec = approved_overlay_spec(DAY, store, content)
    assert (spec.english, spec.source) == (draft().english, "Source: wien.gv.at")
    edit_file(content, english="Changed after approval.")
    with pytest.raises(ApprovalError, match="changed after approval"):
        approved_overlay_spec(DAY, store, content)


def test_render_refuses_a_fact_that_is_not_approved(tmp_path: Path, content: Path) -> None:
    with (
        FactStore(tmp_path / "content.db", 0.6) as fact_store,
        pytest.raises(StoreError, match="No approved Daily Fact"),
    ):
        approved_overlay_spec(DAY, fact_store, content)


def test_review_refuses_when_row_and_file_differ(tmp_path: Path, content: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, {**row, "english": "Row text."}, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)
        with pytest.raises(StoreError, match="differ"):
            review(DAY, "approve", fact_store, content, _now, lambda _: "y")
        stored = fact_store.get(DAY)
        assert stored is not None and stored.status == "draft"


# ---------------------------------------------------------------------- migration 0002


def test_migration_0002_keeps_every_row(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "content.db")
    conn.executescript(DATABASE.migrations[0].sql + "PRAGMA user_version = 1;")
    conn.execute(
        "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
        " VALUES ('2026-12-02', 't', 'E.', 'P', '[]', 'draft', 'now')"
    )
    conn.commit()
    columns = {"facts": ("id", "date", "english", "status"), "facts_history": ("id", "date")}
    before = table_checksums(conn, columns)
    report = migrate(conn, DATABASE, tmp_path / "bk", explicit=True)
    assert (report.from_version, report.to_version) == (1, 2) and report.backup is not None
    assert table_checksums(conn, columns) == before
    assert conn.execute("SELECT approved_sha256 FROM facts").fetchall() == [("",)]
    conn.close()


def test_an_outdated_content_db_is_refused_on_open(tmp_path: Path) -> None:
    """ADR 0006: content.db at version 1 is not migrated by a normal run."""
    conn = sqlite3.connect(tmp_path / "content.db")
    conn.executescript(DATABASE.migrations[0].sql + "PRAGMA user_version = 1;")
    conn.close()
    with pytest.raises(StoreError, match=r"run .*migrate_db --apply first"):
        FactStore(tmp_path / "content.db", 0.6)
