"""Tests for vienna_daily.content.daily_fact. Gemini, HTTP and ffmpeg are fully mocked."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from content_fakes import (
    FAKE_CREDENTIAL,
    PERSIAN_RING,
    PERSIAN_SHORT,
    REDIRECT,
    FakeGenerate,
    api_error,
    json_response,
    make_client,
    make_settings,
    redirect_opener,
    response,
)
from PIL import Image

from vienna_daily.content import daily_fact
from vienna_daily.content.daily_fact import (
    DailyFact,
    DailyFactMaker,
    NoFactToday,
    Verification,
    main,
    numbers,
    parse_verdict,
    pick_topic,
    research_prompt,
    save_fact,
    save_preview,
    source_line,
    verify_prompt,
)
from vienna_daily.content.gemini import ENV_NAME, GeminiClient, GeminiError, Source
from vienna_daily.content.settings import Category, ContentSettings, load_topics
from vienna_daily.content.store import FactStore, StoredFact, StoreError
from vienna_daily.core.config import Config
from vienna_daily.overlay import Brand, load_brand
from vienna_daily.overlay.preview import PreviewError

DAY = date(2026, 12, 2)
VIENNA = ZoneInfo("Europe/Vienna")
NOW = datetime(2026, 12, 1, 9, 30, tzinfo=VIENNA)
ENGLISH = "The Ringstrasse is about 5.3 kilometres long."
ANSWER = (  # what a grounded research call returns; the writing call styles it into ENGLISH
    "The Ringstrasse in Vienna is about 5.3 kilometres long. It was built in the 19th century "
    "where the old city walls stood."
)
SOURCES = [("wien.gv.at", REDIRECT + "1"), ("wikipedia.org", REDIRECT + "2")]
FINAL_URL = "https://www.wien.gv.at/stadtentwicklung/ringstrasse.html"
VERIFY_URL = "https://www.wienerlinien.at/120-jahre-oeffis"
OPENER = redirect_opener({REDIRECT + "1": FINAL_URL, REDIRECT + "v1": VERIFY_URL})
VERIFY_SOURCES = [("wienerlinien.at", REDIRECT + "v1")]
SUPPORTED_ANSWER = "SUPPORTED\nWiener Linien and Stadt Wien both state this."
LONG_ENGLISH = (
    "The Ringstrasse is about 5.3 kilometres long, it replaced the old city walls in the "
    "nineteenth century, and today trams run along almost all of it past the Opera, the Parliament "
    "and the City Hall."
)


@pytest.fixture(scope="module")
def brand() -> Brand:
    return load_brand()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[FactStore]:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        yield fact_store


CATEGORIES = load_topics()


def _supported(text: str = SUPPORTED_ANSWER) -> Any:
    """A grounded verify answer (same response shape as research), 48 tokens."""
    return response(text, VERIFY_SOURCES, tokens=(40, 8), queries=["ringstrasse length"])


def _maker(
    fake: FakeGenerate, store: FactStore, brand: Brand, settings: ContentSettings | None = None
) -> DailyFactMaker:
    settings = settings or make_settings()
    return DailyFactMaker(
        make_client(fake, settings=settings, opener=OPENER),
        store,
        settings,
        CATEGORIES,
        brand,
        clock=lambda: NOW,
    )


def _good_research(text: str = ENGLISH) -> Any:
    return response(text, SOURCES, tokens=(200, 30))


# ------------------------------------------------------------------------- topic choice


def test_topic_choice_is_deterministic() -> None:
    assert pick_topic(DAY, CATEGORIES) == pick_topic(date(2026, 12, 2), CATEGORIES)
    category, topic = pick_topic(DAY, CATEGORIES)
    expected = CATEGORIES[DAY.toordinal() % 8]
    assert category == expected.name
    assert topic in expected.topics


def test_eight_days_cover_every_category() -> None:
    days = [DAY + timedelta(days=i) for i in range(8)]
    assert {pick_topic(d, CATEGORIES)[0] for d in days} == {c.name for c in CATEGORIES}


def test_topic_rotates_per_visit_and_per_attempt() -> None:
    cats = (Category("only", ("t0", "t1", "t2")),)
    day = date.fromordinal(30)  # ordinal 30 -> topic index 30 % 3 = 0
    assert pick_topic(day, cats) == ("only", "t0")
    assert pick_topic(day, cats, attempt=1) == ("only", "t1")
    assert pick_topic(day, cats, attempt=3) == ("only", "t0")
    assert pick_topic(day + timedelta(days=1), cats) == ("only", "t1")
    eight = tuple(Category(f"c{i}", ("a", "b")) for i in range(8))
    later = date.fromordinal(16)  # category 0, visit 2 -> topic index 2 % 2 = 0
    assert pick_topic(later, eight) == ("c0", "a")
    assert pick_topic(later + timedelta(days=8), eight) == ("c0", "b")


def test_pick_topic_needs_categories() -> None:
    with pytest.raises(ValueError, match="No topic categories"):
        pick_topic(DAY, ())


# ---------------------------------------------------------------------------- happy path


def test_make_fact(store: FactStore, brand: Brand) -> None:
    store.add(
        StoredFact("2026-11-30", "x", "Vienna has many trams.", PERSIAN_SHORT, (), "draft", "t")
    )
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)

    category, topic = pick_topic(DAY, CATEGORIES)
    assert (fact.category, fact.topic) == (category, topic)
    assert fact.english == ENGLISH  # rewritten from the research answer by the writing call
    assert fact.persian == PERSIAN_RING
    assert fact.research_answer == ANSWER
    assert fact.sources == (
        Source("wien.gv.at", FINAL_URL, True),
        Source("wikipedia.org", REDIRECT + "2", False),
    )
    assert fact.models == {"research": "model-a", "writing": "model-a", "verify": "model-a"}
    assert fact.token_usage["calls"] == 3  # research + writing + verify
    assert fact.token_usage["total"] == 230 + 15 + 48
    assert fact.verification == Verification(
        "SUPPORTED", SUPPORTED_ANSWER, (Source("wienerlinien.at", VERIFY_URL, True),)
    )
    # The on-screen source stays the first research source, not the verify source.
    assert fact.overlay_spec().source == "Source: wien.gv.at"
    assert fact.created_at == "2026-12-01T09:30:00+01:00"
    assert fact.status == "draft"

    # Research prompt: short and question-like; no style rules, no list of earlier facts.
    research_text = fake.calls[0][2]
    assert research_text == research_prompt(topic)
    assert research_text.startswith("Use Google Search.")
    assert topic in research_text
    assert len(research_text) < 400
    assert "Vienna has many trams." not in research_text  # other topic: not listed
    assert "Pick a different fact" not in research_text
    for absent in ("Audience", "Persian", "characters", "Earlier facts"):
        assert absent not in research_text
    # Writing prompt: works from the research answer and carries the accuracy rules.
    writing_text = fake.calls[1][2]
    assert ANSWER in writing_text
    assert "Use ONLY claims that are stated in the researched answer" in writing_text
    assert "Never invent numbers, dates or names" in writing_text
    assert "at most 180 characters" in writing_text
    # Verify prompt: a third grounded call, short, containing the final English.
    kind, _, verify_text = fake.calls[2]
    assert kind == "research"  # grounded (Google Search tool)
    assert verify_text == verify_prompt(ENGLISH)
    assert f'"{ENGLISH}"' in verify_text
    assert len(verify_text) < 400
    assert verify_text.startswith("Use Google Search, preferring official sources")
    assert verify_text.splitlines()[-1] == (
        "First line: SUPPORTED, CONTRADICTED or UNCLEAR. Then one sentence why."
    )


def test_research_prompt_same_topic_line() -> None:
    assert "Pick a different fact" not in research_prompt("trams")
    prompt = research_prompt("trams", ["First.", "Second."])
    assert prompt.splitlines()[-1] == "Pick a different fact from: First. / Second."
    assert len(prompt.splitlines()) == 2


def test_same_topic_facts_in_research_prompt(store: FactStore, brand: Brand) -> None:
    _, topic = pick_topic(DAY, CATEGORIES)
    for day, text in [
        ("2026-08-01", "Oldest same-topic fact."),
        ("2026-09-01", "Third newest fact."),
        ("2026-10-01", "Second newest fact."),
        ("2026-11-01", "Newest fact."),
    ]:
        store.add(StoredFact(day, topic, text, PERSIAN_SHORT, (), "draft", "t"))
    store.add(StoredFact("2026-11-15", "other topic", "Other.", PERSIAN_SHORT, (), "draft", "t"))
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    _maker(fake, store, brand).make(DAY)
    assert fake.calls[0][2].splitlines()[-1] == (
        "Pick a different fact from: Newest fact. / Second newest fact. / Third newest fact."
    )


def test_rerun_of_same_date_not_rejected_against_own_draft(store: FactStore, brand: Brand) -> None:
    _, topic = pick_topic(DAY, CATEGORIES)
    store.add(StoredFact(DAY.isoformat(), topic, ENGLISH, PERSIAN_RING, (), "draft", "t"))
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert fact.english == ENGLISH  # identical to its own earlier draft: still accepted
    assert "Pick a different fact" not in fake.calls[0][2]  # own draft is not "earlier"


# ---------------------------------------------------------------------------- rejections


def test_zero_sources_rejected_then_next_topic(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(
        research=[response(ENGLISH, []), _good_research(), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.topic == pick_topic(DAY, CATEGORIES, attempt=1)[1]
    assert fact.token_usage["calls"] == 4  # rejected attempt still counts


def test_low_confidence_rejected(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(
        research=[_good_research(), _good_research(), _supported()],
        writing=[
            json_response(ENGLISH, PERSIAN_RING, "low"),
            json_response(ENGLISH, PERSIAN_RING),
        ],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.topic == pick_topic(DAY, CATEGORIES, attempt=1)[1]


@pytest.mark.parametrize(
    ("research", "writing", "reason"),
    [
        (response(ENGLISH, []), [], r"no sources \(searches: 0\)"),
        (response(ENGLISH, None), [], r"no sources \(searches: 0\)"),
        (response(ENGLISH, [], queries=["a", "b"]), [], r"no sources \(searches: 2\)"),
        (response("   ", SOURCES), [], "grounded answer is empty"),
        (
            _good_research(),
            [json_response("See https://wien.gv.at for more.", PERSIAN_RING)],
            "link",
        ),
        (_good_research(), [json_response("  ", PERSIAN_RING)], "empty English"),
        (_good_research(), [json_response(ENGLISH, PERSIAN_RING, "low")], "confidence is 'low'"),
        (_good_research(), [response("not json")], "valid JSON"),
        (_good_research(), [response('{"english": "x"}')], "missing"),
        (_good_research(), [json_response(ENGLISH, "No Persian here")], "no Persian script"),
    ],
)
def test_single_attempt_rejections(
    store: FactStore, brand: Brand, research: Any, writing: list[Any], reason: str
) -> None:
    fake = FakeGenerate(research=[research], writing=writing)
    with pytest.raises(NoFactToday, match=reason):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)


def test_too_long_is_shortened_once(store: FactStore, brand: Brand) -> None:
    short = "The Ringstrasse is about 5.3 km long."
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[
            json_response(LONG_ENGLISH, PERSIAN_RING),
            json_response(short, PERSIAN_RING),
        ],
    )
    assert len(LONG_ENGLISH) > 180
    fact = _maker(fake, store, brand).make(DAY)
    assert (fact.english, fact.persian) == (short, PERSIAN_RING)
    assert fact.research_answer == ANSWER
    shorten = fake.calls[2][2]
    assert "SAME fact" in shorten
    assert LONG_ENGLISH in shorten  # the too-long version
    assert ANSWER in shorten  # and the same research answer
    assert "Use ONLY claims" in shorten


def test_too_long_twice_rejected(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(
        research=[_good_research(LONG_ENGLISH)],
        writing=[
            json_response(LONG_ENGLISH, PERSIAN_RING),
            json_response(LONG_ENGLISH, PERSIAN_RING),
        ],
    )
    with pytest.raises(NoFactToday, match="still too long after shortening: English is"):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)


def test_persian_too_long_and_layout_checks(store: FactStore, brand: Brand) -> None:
    # Within the character limits but far too many words for the overlay.
    huge = " ".join(["Vienna"] * 300) + " 5.3"  # same number as PERSIAN_RING
    settings = make_settings(flow_retries=0, english_max_chars=5000, persian_max_chars=20)
    fake = FakeGenerate(
        research=[_good_research(huge)],
        writing=[json_response(huge, PERSIAN_RING), json_response(huge, PERSIAN_RING)],
    )
    with pytest.raises(NoFactToday, match="Persian is"):
        _maker(fake, store, brand, settings).make(DAY)

    settings = make_settings(flow_retries=0, english_max_chars=5000)
    fake = FakeGenerate(
        research=[_good_research(huge)],
        writing=[json_response(huge, PERSIAN_RING), json_response(huge, PERSIAN_RING)],
    )
    with pytest.raises(NoFactToday, match="overlay does not fit"):
        _maker(fake, store, brand, settings).make(DAY)


def test_shortened_text_with_link_rejected(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(
        research=[_good_research(LONG_ENGLISH)],
        writing=[
            json_response(LONG_ENGLISH, PERSIAN_RING),
            json_response("Ring: www.wien.gv.at", PERSIAN_SHORT),
        ],
    )
    with pytest.raises(NoFactToday, match="link"):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)


def test_repeat_rejected(store: FactStore, brand: Brand) -> None:
    store.add(StoredFact("2026-11-01", "ring", ENGLISH, PERSIAN_RING, (), "draft", "t"))
    fake = FakeGenerate(
        research=[_good_research("The Ringstrasse is about 5.3 kilometres long!")],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    with pytest.raises(NoFactToday, match="too similar"):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)


def test_no_fact_today_after_all_attempts(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(research=[response(ENGLISH, []) for _ in range(4)])
    with pytest.raises(NoFactToday) as caught:
        _maker(fake, store, brand).make(DAY)
    message = str(caught.value)
    assert "after 4 attempts" in message
    topics = [pick_topic(DAY, CATEGORIES, attempt)[1] for attempt in range(4)]
    assert len(set(topics)) == 4
    assert all(topic in message for topic in topics)
    assert len(fake.calls) == 4


def test_gemini_failure_is_not_a_rejection(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(research=[api_error(404, "gone"), api_error(404, "gone")])
    with pytest.raises(GeminiError):
        _maker(fake, store, brand).make(DAY)
    assert len(fake.calls) == 2  # no retry with another topic


def test_429_falls_back_inside_the_flow(store: FactStore, brand: Brand) -> None:
    fake = FakeGenerate(
        research=[*[api_error(429, "quota") for _ in range(4)], _good_research(), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.models == {"research": "model-b", "writing": "model-a", "verify": "model-a"}


# ------------------------------------------------------------------------- verification


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("SUPPORTED\nWhy.", "SUPPORTED"),
        ("supported", "SUPPORTED"),
        ("**Supported.**\nWhy.", "SUPPORTED"),
        ("\n  CONTRADICTED:\nWiener Linien says 1928.", "CONTRADICTED"),
        ("Unclear", "UNCLEAR"),
        ("Mostly supported\nWhy.", None),
        ("SUPPORTED, but the year is 1928.", None),
        ("The statement is SUPPORTED.", None),
        ("", None),
    ],
)
def test_parse_verdict(answer: str, verdict: str | None) -> None:
    assert parse_verdict(answer) == verdict


@pytest.mark.parametrize(
    ("verify_answer", "sources", "reason"),
    [
        ("CONTRADICTED\nWiener Linien gives 1928.", VERIFY_SOURCES, "not SUPPORTED (CONTRADICTED)"),
        ("UNCLEAR\nSources disagree.", VERIFY_SOURCES, "not SUPPORTED (UNCLEAR)"),
        ("Mostly accurate.\nClose enough.", VERIFY_SOURCES, "not SUPPORTED (None)"),
        (SUPPORTED_ANSWER, [], "verification has no sources (searches: 1)"),
    ],
)
def test_verification_rejections(
    store: FactStore, brand: Brand, verify_answer: str, sources: list[tuple[str, str]], reason: str
) -> None:
    fake = FakeGenerate(
        research=[_good_research(ANSWER), response(verify_answer, sources, queries=["q"])],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    with pytest.raises(NoFactToday) as caught:
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    message = str(caught.value)
    assert reason in message
    assert verify_answer.splitlines()[0] in message  # the verify answer is reported


def test_contradicted_moves_to_next_topic(store: FactStore, brand: Brand) -> None:
    other = "Trams run along the 5.3 km Ring every day."
    fake = FakeGenerate(
        research=[
            _good_research(ANSWER),
            _supported("CONTRADICTED\nWiener Linien gives 1928."),
            _good_research(ANSWER),
            _supported(),
        ],
        writing=[json_response(other, PERSIAN_RING), json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.topic == pick_topic(DAY, CATEGORIES, attempt=1)[1]
    assert fact.verification.verdict == "SUPPORTED"
    assert fact.token_usage["calls"] == 6  # both verify calls are counted


def test_verify_uses_verify_models(store: FactStore, brand: Brand) -> None:
    settings = make_settings(verify_models=("verify-x",))
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand, settings).make(DAY)
    assert [model for _, model, _ in fake.calls] == ["model-a", "model-a", "verify-x"]
    assert fact.models["verify"] == "verify-x"


def test_persian_script_pattern() -> None:
    pattern = daily_fact._ARABIC_SCRIPT.pattern
    assert [ord(c) for c in pattern] == [ord("["), 0x0600, ord("-"), 0x06FF, ord("]")]
    assert daily_fact._ARABIC_SCRIPT.search(PERSIAN_RING)
    assert not daily_fact._ARABIC_SCRIPT.search("Vienna has 28 tram lines.")


# ------------------------------------------------------------- Persian numbers and links


def _fa(digits: str) -> str:
    """ASCII digits -> Persian digits; "." -> Arabic decimal separator, "," -> thousands."""
    table = {str(i): chr(0x06F0 + i) for i in range(10)} | {".": chr(0x066B), ",": chr(0x066C)}
    return "".join(table.get(c, c) for c in digits)


def test_numbers_normalises_persian_digits_and_separators() -> None:
    assert numbers("about 5.3 km") == numbers(_fa("5.3")) == {"5.3"}
    assert numbers("1,100 stops") == numbers(_fa("1,100")) == numbers("1100") == {"1100"}
    assert numbers("U4 since 1976") == numbers(_fa("U4 1976")) == {"4", "1976"}
    assert numbers(chr(0x0661) + chr(0x0669)) == {"19"}  # Arabic-Indic digits too
    assert numbers("no numbers here") == frozenset()


@pytest.mark.parametrize(
    ("persian", "reason"),
    [
        (PERSIAN_SHORT, r"missing \['5.3'\], extra \['1700'\]"),  # different number
        (PERSIAN_RING + " " + _fa("1928"), r"missing \[\], extra \['1928'\]"),  # added number
        (PERSIAN_RING + " www.wien.gv.at", "fact text contains a link"),  # link in Persian
    ],
)
def test_persian_checks_reject(store: FactStore, brand: Brand, persian: str, reason: str) -> None:
    fake = FakeGenerate(
        research=[_good_research(ANSWER)], writing=[json_response(ENGLISH, persian)]
    )
    with pytest.raises(NoFactToday, match=reason):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert len(fake.calls) == 2  # rejected before the verify call


def test_rejection_logs_candidate_english(
    store: FactStore, brand: Brand, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeGenerate(
        research=[response(ENGLISH, []), _good_research(ANSWER), _supported("UNCLEAR\nNo.")],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    logger = logging.getLogger("vienna_daily.content.daily_fact")
    caplog.set_level(logging.WARNING, logger=logger.name)
    logger.addHandler(caplog.handler)  # setup_logging elsewhere may stop propagation
    try:
        with pytest.raises(NoFactToday):
            _maker(fake, store, brand, make_settings(flow_retries=1)).make(DAY)
    finally:
        logger.removeHandler(caplog.handler)
    warnings = sorted({r.getMessage() for r in caplog.records if r.levelno == logging.WARNING})
    assert len(warnings) == 2
    first, second = sorted(warnings, key=lambda m: m.startswith("Attempt 2"))
    assert "no sources" in first and "candidate English: (none written yet)" in first
    assert "not SUPPORTED (UNCLEAR)" in second
    assert f"candidate English: {ENGLISH!r}" in second


# ------------------------------------------------------------------- on-screen source


def test_source_line_prefers_first_resolved_source() -> None:
    unresolved = Source("univie.ac.at", REDIRECT + "u", False)
    resolved = Source("wikipedia.org", "https://de.wikipedia.org/wiki/U-Bahn_Wien", True)
    assert source_line([unresolved, resolved]) == "Source: de.wikipedia.org"
    assert source_line([resolved, unresolved]) == "Source: de.wikipedia.org"
    assert source_line([unresolved]) == "Source: univie.ac.at"  # none resolved: first title


def test_fact_shows_resolved_source_when_first_is_unresolved(
    store: FactStore, brand: Brand
) -> None:
    sources = [("univie.ac.at", REDIRECT + "x"), ("wien.gv.at", REDIRECT + "1")]
    fake = FakeGenerate(
        research=[response(ANSWER, sources), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.sources[0].resolved is False  # the order of sources is kept
    assert fact.overlay_spec().source == "Source: wien.gv.at"


# ------------------------------------------------------------------- protected dates


def test_save_fact_refuses_protected_date_and_keeps_json(tmp_path: Path, store: FactStore) -> None:
    content_dir = tmp_path / "content"
    path = save_fact(_fact(), content_dir, store)
    store.add(
        StoredFact(_fact().date, "t", ENGLISH, PERSIAN_RING, (), "published", "2026-12-02T08:00")
    )
    before = path.read_bytes()
    with pytest.raises(StoreError, match="protected"):
        save_fact(_fact(), content_dir, store)
    assert path.read_bytes() == before  # JSON of the protected fact left untouched
    stored = store.get(_fact().date)
    assert stored is not None and stored.status == "published"


# --------------------------------------------------------------------------------- output


def _fact() -> DailyFact:
    return DailyFact(
        date="2026-12-02",
        category="history & buildings",
        topic="The Ringstrasse",
        english=ENGLISH,
        persian=PERSIAN_RING,
        research_answer=ANSWER,
        sources=(Source("wien.gv.at", FINAL_URL, True),),
        verification=Verification(
            "SUPPORTED", SUPPORTED_ANSWER, (Source("wienerlinien.at", VERIFY_URL, True),)
        ),
        models={"research": "model-a", "writing": "model-a", "verify": "model-a"},
        token_usage={"total": 293, "calls": 3},
        created_at="2026-12-01T09:30:00+01:00",
    )


def test_json_output_shape(tmp_path: Path, store: FactStore) -> None:
    path = save_fact(_fact(), tmp_path / "work" / "content", store)
    assert path.name == "2026-12-02_daily_fact.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == [
        "date",
        "category",
        "topic",
        "english",
        "persian",
        "research_answer",
        "sources",
        "verification",
        "models",
        "token_usage",
        "created_at",
        "status",
    ]
    assert data["sources"] == [{"title": "wien.gv.at", "url": FINAL_URL, "resolved": True}]
    assert data["verification"] == {
        "verdict": "SUPPORTED",
        "answer": SUPPORTED_ANSWER,
        "sources": [{"title": "wienerlinien.at", "url": VERIFY_URL, "resolved": True}],
    }
    assert data["models"]["verify"] == "model-a"
    assert data["persian"] == PERSIAN_RING
    assert data["status"] == "draft"
    row = store.recent(1)[0]
    assert (row.date, row.status, row.english) == ("2026-12-02", "draft", ENGLISH)
    assert row.sources == ({"title": "wien.gv.at", "url": FINAL_URL, "resolved": True},)
    # The audit trail is in the database too, not only in the JSON file.
    assert row.research_answer == ANSWER
    assert row.verification == data["verification"]


def test_overlay_spec_uses_title_and_domain() -> None:
    spec = _fact().overlay_spec()
    assert spec.title == "VIENNA DAILY"
    assert spec.source == "Source: wien.gv.at"


def _blank_frame(video: Path, at: float, brand: Brand) -> Image.Image:
    return Image.new("RGBA", (brand.canvas_width, brand.canvas_height), (40, 60, 80, 255))


def test_save_preview(tmp_path: Path, brand: Brand, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daily_fact, "extract_frame", _blank_frame)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    path = save_preview(_fact(), video, 30.0, tmp_path / "preview", brand)
    assert path.name == "daily_fact_2026-12-02.png"
    with Image.open(path) as image:
        assert image.size == (1080, 1920)
    with pytest.raises(PreviewError, match="not found"):
        save_preview(_fact(), tmp_path / "missing.mp4", 1.0, tmp_path, brand)
    with pytest.raises(PreviewError, match="0 or more"):
        save_preview(_fact(), video, -1.0, tmp_path, brand)


# ------------------------------------------------------------------------------------ CLI


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGenerate:
    """main() wired to a temp project: fake config, fake Gemini, no log handlers."""
    config = Config(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "raw",
        timezone="Europe/Vienna",
        secrets={ENV_NAME: FAKE_CREDENTIAL},
    )
    fake = FakeGenerate()

    def from_config(cfg: Config, settings: ContentSettings) -> GeminiClient:
        assert cfg.secret(ENV_NAME) == FAKE_CREDENTIAL
        return make_client(fake, settings=settings, opener=OPENER)

    monkeypatch.setattr(daily_fact, "load_config", lambda: config)
    monkeypatch.setattr(daily_fact, "setup_logging", lambda path: None)
    monkeypatch.setattr(GeminiClient, "from_config", from_config)
    monkeypatch.setattr(daily_fact, "extract_frame", _blank_frame)
    return fake


def test_cli_writes_json_store_and_preview(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.research.extend([_good_research(), _supported()])
    cli.writing.append(json_response(ENGLISH, PERSIAN_RING))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")

    assert main(["--date", "2026-12-02", "--preview", str(video), "--at", "30"]) == 0

    json_path = tmp_path / "data" / "work" / "content" / "2026-12-02_daily_fact.json"
    png_path = tmp_path / "data" / "output" / "preview" / "daily_fact_2026-12-02.png"
    assert json_path.is_file()
    assert png_path.is_file()
    printed = capsys.readouterr().out
    assert str(json_path.resolve()) in printed
    assert str(png_path.resolve()) in printed
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["status"] == "draft"
    assert data["research_answer"] == ENGLISH  # the grounded answer, kept as an audit trail
    datetime.fromisoformat(data["created_at"])
    with FactStore(tmp_path / "data" / "work" / "content.db", 0.6) as db:
        assert [f.date for f in db.all()] == ["2026-12-02"]


def test_cli_refuses_protected_date_before_api_calls(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with FactStore(tmp_path / "data" / "work" / "content.db", 0.6) as db:
        db.add(StoredFact("2026-12-02", "t", ENGLISH, PERSIAN_RING, (), "published", "t"))
    assert main(["--date", "2026-12-02"]) == 1
    assert "StoreError" in capsys.readouterr().err
    assert cli.calls == []  # no tokens spent


def test_cli_no_fact_today(cli: FakeGenerate, capsys: pytest.CaptureFixture[str]) -> None:
    cli.research.extend(response(ENGLISH, []) for _ in range(4))
    assert main(["--date", "2026-12-02"]) == 1
    error = capsys.readouterr().err
    assert "NoFactToday" in error
    assert FAKE_CREDENTIAL not in error


@pytest.mark.parametrize(
    "argv",
    [
        ["--date", "02.12.2026"],
        ["--date", "2026-12-02", "--preview", "clip.mp4"],
        ["--date", "2026-12-02", "--at", "3"],
    ],
)
def test_cli_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2
