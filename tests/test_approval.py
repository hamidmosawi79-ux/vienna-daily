"""Stage 5.5 item 1b: an approval is bound to the content it approved (docs/adr/0004)."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from content_fakes import (
    REDIRECT,
    FakeGenerate,
    force_status,
    make_client,
    make_settings,
    redirect_opener,
    response,
)

from vienna_daily.content.daily_fact import (
    DailyFactMaker,
    GateError,
    approved_overlay_spec,
    review,
)
from vienna_daily.content.settings import load_topics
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
from vienna_daily.overlay import load_brand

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
        fact_store.add(validate(StoredFact, {**row, "status": "draft"}, "row"))
        force_status(tmp_path / "content.db", DAY, "approved")  # as an old approval left it
        write_fact_file(fact_file_path(content, DAY), fact)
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


# ------------------------------------------------- re-deciding an invalid approval


def test_a_valid_approval_is_protected(store: FactStore, content: Path) -> None:
    with pytest.raises(StoreError, match="approval is valid; it is protected"):
        review(DAY, "reject", store, content, _now, lambda _: "y")


def gate_maker(fact_store: FactStore, *verify: Any) -> tuple[DailyFactMaker, FakeGenerate]:
    """A real DailyFactMaker over the fake Gemini client; `verify`: the scripted verify calls."""
    fake = FakeGenerate(research=list(verify))
    settings = make_settings()
    maker = DailyFactMaker(
        make_client(fake, settings=settings, opener=redirect_opener({VERIFY_LINK: VERIFY_URL})),
        fact_store,
        settings,
        load_topics(),
        load_brand(),
        clock=_now,
    )
    return maker, fake


VERIFY_LINK = REDIRECT + "v1"
VERIFY_URL = "https://www.wien.gv.at/verify"


def supported() -> Any:
    return response("SUPPORTED\nStadt Wien states this.", [("wien.gv.at", VERIFY_LINK)])


def no_recheck(_: FactFile) -> FactFile:
    raise AssertionError("the content gates ran for unchanged content")


def state(fact_store: FactStore, content: Path) -> tuple[Any, ...]:
    return (
        fact_store.get(DAY),
        fact_store.history(DAY),
        fact_file_path(content, DAY).read_bytes(),
    )


EDITED = "An edited English fact text for the fixture."


def test_changed_content_is_re_approved_only_after_the_gates_pass(
    store: FactStore, content: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old_row = store.get(DAY)
    edit_file(content, english=EDITED)
    with pytest.raises(ApprovalError):
        store.approved(DAY, content)
    maker, fake = gate_maker(store, supported())
    assert review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    out = capsys.readouterr().out
    assert "approval is no longer valid" in out and "Content gates passed again" in out
    assert [kind for kind, _model, _prompt in fake.calls] == ["research"]  # one 4.1 verify call
    fact = store.approved(DAY, content)  # row, file and hash agree again
    assert fact is not None and fact.english == EDITED
    assert fact.verification is not None and fact.verification.answer.startswith("SUPPORTED")
    assert fact.verification.sources[0].url == VERIFY_URL
    assert fact.models["verify"] == "model-a" and fact.token_usage["calls"] >= 1
    assert [row for row, _at in store.history(DAY)] == [old_row]  # old approval kept


def test_hand_edited_sources_do_not_choose_the_on_screen_source(
    store: FactStore, content: Path
) -> None:
    fake_source = {"title": "statistik.at", "url": "https://www.statistik.at/x", "resolved": True}
    edit_file(content, english=EDITED, sources=[fake_source])
    maker, _fake = gate_maker(store, supported())
    assert review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    fact = store.approved(DAY, content)
    assert fact is not None and "statistik" not in fact.screen_source
    assert "wien.gv.at" in fact.screen_source  # from the fresh verification


def test_rejecting_changed_content_is_refused_when_row_and_file_differ(
    store: FactStore, content: Path
) -> None:
    edit_file(content, english=EDITED)
    before = state(store, content)
    with pytest.raises(StoreError, match="differ"):
        review(DAY, "reject", store, content, _now, lambda _: "y")
    assert state(store, content) == before


def test_a_human_alone_cannot_re_approve_changed_content(store: FactStore, content: Path) -> None:
    edit_file(content, category="food")
    before = state(store, content)
    with pytest.raises(StoreError, match="needs the content gates again"):
        review(DAY, "approve", store, content, _now, lambda _: "y")  # no recheck given
    assert state(store, content) == before


@pytest.mark.parametrize(
    ("english", "match"),
    [
        ("The 3 trams ran 7 times on 9 days.", "numbers"),  # 4.2: more than 2 numbers
        ("The line is 5 km long.", "Persian numbers differ"),  # 4.2: Persian lacks the 5
        ("The largest fact text.", "ranking word"),
        ("An  edited text.", "extra whitespace"),
    ],
)
def test_changed_content_failing_a_text_gate_changes_nothing(
    store: FactStore, content: Path, english: str, match: str
) -> None:
    edit_file(content, english=english)
    before = state(store, content)
    maker, fake = gate_maker(store)  # no Gemini call may happen
    with pytest.raises(GateError, match=match):
        review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    assert state(store, content) == before and fake.calls == []


@pytest.mark.parametrize(
    "verify",
    [
        response("CONTRADICTED\nNo.", [("wien.gv.at", VERIFY_LINK)]),
        response("SUPPORTED\nYes.", []),  # no sources
    ],
)
def test_changed_content_failing_verification_changes_nothing(
    store: FactStore, content: Path, verify: Any
) -> None:
    edit_file(content, english=EDITED)
    before = state(store, content)
    maker, _fake = gate_maker(store, verify)
    with pytest.raises(GateError, match="did not pass the content gates again"):
        review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    assert state(store, content) == before


def test_changed_content_too_long_for_the_layout_is_refused(
    store: FactStore, content: Path
) -> None:
    # No trailing space, so the whitespace gate passes and the length gate (180) decides.
    edit_file(content, english=" ".join(["A long edited text."] * 10))  # 199 chars
    maker, fake = gate_maker(store)
    with pytest.raises(GateError, match="chars"):
        review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    assert fake.calls == []


def test_changed_content_that_repeats_a_stored_fact_is_refused(
    store: FactStore, content: Path
) -> None:
    row = draft().model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "created_at"})
    store.add(
        validate(
            StoredFact, {**row, "date": "2026-11-01", "status": "draft", "english": EDITED}, "row"
        )
    )
    edit_file(content, english=EDITED)  # now the same text as 2026-11-01
    maker, fake = gate_maker(store)
    with pytest.raises(GateError, match="too similar"):
        review(DAY, "approve", store, content, _now, lambda _: "y", maker.recheck)
    assert fake.calls == []


def test_an_approval_without_a_hash_needs_the_gates(tmp_path: Path, content: Path) -> None:
    """Approved before 0002: unchanged content cannot be proven, so the gates run."""
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, row, "row"))
        force_status(tmp_path / "content.db", DAY, "approved")
        write_fact_file(fact_file_path(content, DAY), fact)
        with pytest.raises(StoreError, match="needs the content gates again"):
            review(DAY, "approve", fact_store, content, _now, lambda _: "y")
        maker, _fake = gate_maker(fact_store, supported())
        assert review(DAY, "approve", fact_store, content, _now, lambda _: "y", maker.recheck)
        assert fact_store.approved(DAY, content) is not None


def test_answering_no_leaves_an_invalid_approval_unusable(store: FactStore, content: Path) -> None:
    edit_file(content, category="food")
    before = state(store, content)
    maker, _fake = gate_maker(store, supported())
    assert not review(DAY, "approve", store, content, _now, lambda _: "n", maker.recheck)
    assert state(store, content) == before
    with pytest.raises(ApprovalError):
        store.approved(DAY, content)


def test_new_content_is_taken_only_when_re_approving(store: FactStore) -> None:
    row = store.get(DAY)
    assert row is not None
    with pytest.raises(StoreError, match="only taken when re-approving"):
        store.set_status(DAY, "approved", AT, "a" * 64, content=row)  # from a draft


def test_an_invalid_approval_can_be_rejected(store: FactStore, content: Path) -> None:
    edit_file(content, category="food")
    assert review(DAY, "reject", store, content, _now, lambda _: "y")
    row = store.get(DAY)
    assert row is not None and (row.status, row.approved_sha256) == ("rejected", "")
    assert read_fact_file(fact_file_path(content, DAY)).status == "rejected"


def test_a_crash_before_the_file_write_is_repaired_by_review(
    tmp_path: Path, content: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, row, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)

        def fail(*_: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("vienna_daily.content.daily_fact.write_fact_file", fail)
        with pytest.raises(OSError, match="disk full"):
            review(DAY, "approve", fact_store, content, _now, lambda _: "y")
        with pytest.raises(ApprovalError, match="not marked approved"):  # never usable
            fact_store.approved(DAY, content)
        monkeypatch.undo()
        stored = fact_store.get(DAY)
        assert stored is not None and stored.approved_sha256 == content_sha256(fact)
        # Unchanged content: re-approved without the gates, but re-hashed.
        assert review(DAY, "approve", fact_store, content, _now, lambda _: "y", no_recheck)
        assert fact_store.approved(DAY, content) is not None
        assert fact_store.history(DAY) == []


def test_a_row_file_mismatch_is_refused_before_asking(tmp_path: Path, content: Path) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, {**row, "english": "Row text."}, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)

        def never(_: str) -> str:
            raise AssertionError("asked")

        with pytest.raises(StoreError, match="differ"):
            review(DAY, "approve", fact_store, content, _now, never)


def test_the_review_shows_the_research_answer(
    tmp_path: Path, content: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact = draft()
        row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
        fact_store.add(validate(StoredFact, row, "row"))
        write_fact_file(fact_file_path(content, DAY), fact)
        review(DAY, "approve", fact_store, content, _now, lambda _: "n")
    assert f"Research answer: {' '.join(fact.research_answer.split())}" in capsys.readouterr().out


# ------------------------------------------------------- only review makes decisions


@pytest.mark.parametrize(
    "changes",
    [{"status": "approved"}, {"approved_sha256": "a" * 64}, {"approved_at": "t"}],
)
def test_add_stores_drafts_only(tmp_path: Path, changes: dict[str, Any]) -> None:
    fact = draft()
    row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        with pytest.raises(StoreError, match="new drafts only"):
            fact_store.add(validate(StoredFact, {**row, **changes}, "row"))
        assert fact_store.get(DAY) is None


def test_a_hash_with_a_trailing_newline_is_refused(tmp_path: Path) -> None:
    fact = draft()
    row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact_store.add(validate(StoredFact, row, "row"))
        with pytest.raises(StoreError, match="needs the content SHA-256"):
            fact_store.set_status(DAY, "approved", AT, "a" * 64 + "\n")
        with pytest.raises(StoreError, match="starts from a draft or an approved fact"):
            fact_store.set_status(DAY, "approved", AT, "a" * 64, from_status="rejected")


def test_set_status_refuses_when_the_row_changed_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fact = draft()
    row = fact.model_dump(mode="json", include={*ROW_CONTENT_FIELDS, "status", "created_at"})
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        fact_store.add(validate(StoredFact, row, "row"))
        read = fact_store.get

        def stale(day: str) -> StoredFact | None:  # another writer decided in between
            current = read(day)
            force_status(tmp_path / "content.db", DAY, "rejected")
            return current

        monkeypatch.setattr(fact_store, "get", stale)
        with pytest.raises(StoreError, match="changed during the review"):
            fact_store.set_status(DAY, "approved", AT, "a" * 64)
        monkeypatch.undo()
        stored = fact_store.get(DAY)
        assert stored is not None and (stored.status, stored.approved_sha256) == ("rejected", "")


def test_an_approval_error_is_a_contract_error() -> None:
    """ADR 0004: a later stage that catches ContractError also catches the refusal."""
    from vienna_daily.contracts import ContractError

    assert issubclass(ApprovalError, ContractError) and issubclass(ApprovalError, StoreError)
