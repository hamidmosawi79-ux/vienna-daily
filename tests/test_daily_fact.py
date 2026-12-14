"""Tests for vienna_daily.content.daily_fact. Gemini, HTTP and ffmpeg are fully mocked."""

from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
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
    force_status,
    json_response,
    make_client,
    make_settings,
    redirect_opener,
    response,
    stored_fact,
)
from PIL import Image

from vienna_daily.content import daily_fact
from vienna_daily.content.daily_fact import (
    DailyFact,
    DailyFactMaker,
    NoFactToday,
    Verification,
    counted_numbers,
    is_official,
    main,
    numbers,
    own_wording,
    parse_verdict,
    pick_topic,
    ranking_pattern,
    research_prompt,
    review,
    review_text,
    save_fact,
    save_preview,
    source_domain,
    source_line,
    verify_prompt,
)
from vienna_daily.content.gemini import ENV_NAME, GeminiClient, GeminiError, Source
from vienna_daily.content.settings import (
    Category,
    ContentSettings,
    load_content_settings,
    load_topics,
)
from vienna_daily.content.store import FactStore, StoreError
from vienna_daily.contracts import ContractError, SourceRef
from vienna_daily.core.config import Config
from vienna_daily.core.migrations import read_only_uri, table_checksums
from vienna_daily.core.run_manifest import RunManifestError, RunRecorder, read_manifest
from vienna_daily.core.safe_files import sha256
from vienna_daily.overlay import Brand, OverlayError, load_brand, render_overlay
from vienna_daily.overlay.preview import PreviewError
from vienna_daily.plugins.protocols import NoSettings
from vienna_daily.plugins.registry import PluginError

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
        stored_fact("2026-11-30", "x", "Vienna has many trams.", PERSIAN_SHORT, (), "draft", "t")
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
        "SUPPORTED",
        SUPPORTED_ANSWER,
        (Source("wienerlinien.at", VERIFY_URL, True),),
        official_source=True,
    )
    # Both wien.gv.at (research) and wienerlinien.at (verify) are official: research first.
    assert fact.screen_source == "wien.gv.at"
    assert fact.overlay_spec().source == "Source: wien.gv.at"
    assert fact.created_at == "2026-12-01T09:30:00+01:00"
    assert fact.status == "draft"

    # Research prompt: short and question-like; no style rules, no list of earlier facts.
    research_text = fake.calls[0][2]
    assert research_text == research_prompt(topic)
    assert research_text.startswith("Use Google Search.")
    assert research_text.endswith("Avoid rankings.")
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
    assert "No rankings or superlatives at all" in writing_text
    assert "even if the researched answer states them" in writing_text
    assert "Keep exactly what each number measures" in writing_text
    assert "At most 2 numbers in total (years count; line names like U5 do not)" in writing_text
    assert "Do not use ranking words even as idioms" in writing_text
    assert "route length vs\n  track length" in writing_text
    assert "at most 180 characters" in writing_text
    # Verify prompt: a third grounded call, short, containing the final English.
    kind, _, verify_text = fake.calls[2]
    assert kind == "research"  # grounded (Google Search tool)
    assert verify_text == verify_prompt(ENGLISH)
    assert f'"{ENGLISH}"' in verify_text
    assert len(verify_text) < 600  # still short: 4 lines (Stage 4.4 H1 added the time-word check)
    assert verify_text.startswith("Use Google Search, preferring official sources")
    assert "Check that each number describes the same thing as in the sources" in (verify_text)
    assert verify_text.splitlines()[-1] == (
        "First line: exactly one word: SUPPORTED, CONTRADICTED or UNCLEAR. Then, on a new line, "
        "one sentence why."
    )
    assert "Check every claim, including time words like originally, today, always, since." in (
        verify_text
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
        store.add(stored_fact(day, topic, text, PERSIAN_SHORT, (), "draft", "t"))
    store.add(stored_fact("2026-11-15", "other topic", "Other.", PERSIAN_SHORT, (), "draft", "t"))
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
    store.add(stored_fact(DAY.isoformat(), topic, ENGLISH, PERSIAN_RING, (), "draft", "t"))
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
    store.add(stored_fact("2026-11-01", "ring", ENGLISH, PERSIAN_RING, (), "draft", "t"))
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
        # Seen from gemini-2.5-flash: verdict and reason on one line -> still rejected.
        ("SUPPORTED. The statement accurately reflects the original cost.\nMore.", None),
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
    assert "models: research=model-a writing=- verify=-" in first  # only research was called
    assert "models: research=model-a writing=model-a verify=model-a" in second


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


# ----------------------------------------------------------------- rankings (F1)


@pytest.mark.parametrize(
    "english",
    [
        "Vienna's tram network is the sixth-largest in the world.",
        "It is the LARGEST network in Austria.",
        "The second-biggest station is Praterstern.",
        "The U4 was the first line to open in 1976.",
        "The best view of the city is from the Kahlenberg.",
        "Vienna has the largest tram network in Austria.",
    ],
)
def test_ranking_word_rejected(store: FactStore, brand: Brand, english: str) -> None:
    fake = FakeGenerate(research=[_good_research(ANSWER)], writing=[json_response(english, "x")])
    with pytest.raises(NoFactToday, match="English contains a ranking word"):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert len(fake.calls) == 2  # rejected before the verify call


def test_ranking_pattern_whole_words_only() -> None:
    pattern = ranking_pattern(load_content_settings().ranking_words)
    assert pattern is not None
    for text in ("sixth-largest", "Third Largest", "the largest", "Vienna's first tram"):
        assert pattern.search(text), text
    for text in (
        "almost",
        "firstly",
        "mostly",
        "Biggestville",
        "the 5.3 km Ring",
        "Shops open only on Sundays in summer.",  # "only" is not a ranking word
        "Most shops close on Sunday.",  # "most" / "least" are not ranking words (Stage 4.5)
        "Plan at least 30 minutes for the walk.",
    ):
        assert not pattern.search(text), text
    assert ranking_pattern(()) is None


# ------------------------------------------------------------ at most 2 numbers (G2)


def test_more_than_two_numbers_rejected(store: FactStore, brand: Brand) -> None:
    english = "Trams started in 1865. Today 29 lines serve 1,224 stops."
    fake = FakeGenerate(research=[_good_research(ANSWER)], writing=[json_response(english, "x")])
    with pytest.raises(
        NoFactToday, match=r"English has 3 numbers \['1224', '1865', '29'\] \(max 2\)"
    ):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert len(fake.calls) == 2  # rejected before the verify call


def test_two_numbers_accepted(store: FactStore, brand: Brand) -> None:
    english = "Vienna's trams started in 1865 and today run on 29 lines."
    persian = PERSIAN_SHORT.replace(_fa("1700"), _fa("1865") + " " + _fa("29"))
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(english, persian)],
    )
    fact = _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert numbers(fact.english) == {"1865", "29"}
    assert "At most 2 numbers" in fake.calls[1][2]
    assert "line names like U5 do not" in fake.calls[1][2]


@pytest.mark.parametrize(
    ("english", "counted"),
    [
        ("Residents picked the colour of the U5 line in 2014.", {"2014"}),
        ("The U4 and U6 opened between 1976 and 2014.", {"1976", "2014"}),
        ("The u4 and the S45 and N25 run at night since 1995.", {"1995"}),  # case-insensitive
        ("There are 5 lines in the network.", {"5"}),  # a plain number still counts
        ("The U7 and S100 are not real line names.", {"7", "100"}),  # outside U1-U6 / S1-S99
        ("Line U55 and BU5 are not whole line tokens.", {"55", "5"}),
    ],
)
def test_counted_numbers_skip_line_names(english: str, counted: set[str]) -> None:
    assert counted_numbers(english) == counted


def test_line_names_do_not_use_up_the_number_limit(store: FactStore, brand: Brand) -> None:
    english = "The U4 and U6 opened between 1976 and 2014."
    # The English/Persian match is unchanged: the Persian must still carry 4, 6, 1976, 2014.
    persian = PERSIAN_SHORT.replace(_fa("1700"), "U4 U6 " + _fa("1976") + " " + _fa("2014"))
    fake = FakeGenerate(
        research=[_good_research(ANSWER), _supported()],
        writing=[json_response(english, persian)],
    )
    fact = _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)
    assert fact.english == english
    assert numbers(english) == {"4", "6", "1976", "2014"}  # the match check still sees all four


def test_line_names_still_checked_in_persian(store: FactStore, brand: Brand) -> None:
    english = "Residents picked the colour of the U5 line in 2014."
    persian = PERSIAN_SHORT.replace(_fa("1700"), _fa("2014"))  # "U5" missing in the Persian
    fake = FakeGenerate(
        research=[_good_research(ANSWER)], writing=[json_response(english, persian)]
    )
    with pytest.raises(NoFactToday, match=r"Persian numbers differ from English: missing \['5'\]"):
        _maker(fake, store, brand, make_settings(flow_retries=0)).make(DAY)


# -------------------------------------------------------------- official sources (F2)


def test_is_official_matches_domain_and_subdomains() -> None:
    domains = ("wien.gv.at", "wienerlinien.at")
    assert is_official(Source("x", "https://www.wien.gv.at/a", True), domains)
    assert is_official(Source("x", "https://wien.gv.at/a", True), domains)
    assert is_official(Source("wienerlinien.at", REDIRECT + "z", False), domains)  # by title
    assert not is_official(Source("x", "https://notwien.gv.at.evil.com/a", True), domains)
    assert not is_official(Source("x", "https://en.wikipedia.org/a", True), domains)


def test_source_domain_prefers_resolved_official() -> None:
    wiki = Source("wikipedia.org", "https://en.wikipedia.org/wiki/Trams", True)
    unresolved_official = Source("wien.gv.at", REDIRECT + "u", False)
    official_verify = Source("wienerlinien.at", "https://www.wienerlinien.at/x", True)
    domains = ("wien.gv.at", "wienerlinien.at")
    # Official verify source beats a non-official research source.
    assert source_domain([wiki], [official_verify], domains) == "wienerlinien.at"
    # An unresolved official source is not shown (its real page is unknown).
    assert source_domain([unresolved_official, wiki], [], domains) == "en.wikipedia.org"
    # No official source at all: first resolved research source, as before.
    assert source_domain([unresolved_official, wiki], [wiki], ()) == "en.wikipedia.org"


def test_the_official_source_listed_first_in_the_config_is_shown() -> None:
    """The 2026-12-07 case: wien.info came before wien.gv.at in the verify sources."""
    tourism = Source("wien.info", "https://www.wien.info/en/water", True)
    city = Source("wien.gv.at", "https://www.wien.gv.at/umwelt/wasserkraftwerke", True)
    other_city = Source("wien.gv.at", "https://www.wien.gv.at/other", True)
    domains = ("wien.gv.at", "statistik.at", "wien.info")
    assert source_domain([], [tourism, city], domains) == "wien.gv.at"
    assert source_domain([tourism], [city], domains) == "wien.gv.at"  # verify may win
    assert source_domain([tourism], [], domains) == "wien.info"  # official, if nothing better
    assert source_domain([city], [other_city], domains) == "wien.gv.at"
    sub = Source("wasser.wien.gv.at", "https://wasser.wien.gv.at/x", True)
    assert source_domain([tourism, sub], [], domains) == "wasser.wien.gv.at"  # subdomains count
    unresolved_city = Source("wien.gv.at", REDIRECT + "u", False)
    assert source_domain([unresolved_city, tourism], [], domains) == "wien.info"


def test_the_config_lists_the_city_before_the_tourism_board() -> None:
    domains = load_content_settings().official_domains
    assert domains.index("wien.gv.at") < domains.index("wien.info")


def test_official_verify_source_is_shown_and_flagged(store: FactStore, brand: Brand) -> None:
    research_sources = [("wikipedia.org", REDIRECT + "w")]
    opener = redirect_opener(
        {REDIRECT + "w": "https://en.wikipedia.org/wiki/Ringstrasse", REDIRECT + "v1": VERIFY_URL}
    )
    settings = make_settings()
    fake = FakeGenerate(
        research=[response(ANSWER, research_sources), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    maker = DailyFactMaker(
        make_client(fake, settings=settings, opener=opener),
        store,
        settings,
        CATEGORIES,
        brand,
        clock=lambda: NOW,
    )
    fact = maker.make(DAY)
    assert fact.verification.official_source is True
    assert fact.screen_source == "wienerlinien.at"  # official verify source preferred


def test_unofficial_verify_is_recorded_not_rejected(store: FactStore, brand: Brand) -> None:
    unofficial = [("tramway.at", REDIRECT + "t")]
    fake = FakeGenerate(
        research=[_good_research(ANSWER), response(SUPPORTED_ANSWER, unofficial)],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    fact = _maker(fake, store, brand).make(DAY)
    assert fact.verification.official_source is False  # recorded for the human review
    assert fact.verification.verdict == "SUPPORTED"


def test_final_source_line_must_fit(
    store: FactStore, brand: Brand, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str | None] = []
    real_render = render_overlay

    def render(spec: Any, brand_: Brand) -> Any:
        calls.append(spec.source)
        if spec.source == "Source: wienerlinien.at":
            raise OverlayError("too wide")
        return real_render(spec, brand_)

    monkeypatch.setattr(daily_fact, "render_overlay", render)
    research_sources = [("wikipedia.org", REDIRECT + "w")]
    opener = redirect_opener(
        {REDIRECT + "w": "https://en.wikipedia.org/wiki/R", REDIRECT + "v1": VERIFY_URL}
    )
    settings = make_settings(flow_retries=0)
    fake = FakeGenerate(
        research=[response(ANSWER, research_sources), _supported()],
        writing=[json_response(ENGLISH, PERSIAN_RING)],
    )
    maker = DailyFactMaker(
        make_client(fake, settings=settings, opener=opener),
        store,
        settings,
        CATEGORIES,
        brand,
        clock=lambda: NOW,
    )
    with pytest.raises(NoFactToday, match="does not fit with the source line"):
        maker.make(DAY)
    assert calls == ["Source: en.wikipedia.org", "Source: wienerlinien.at"]


# ------------------------------------------------------------------- protected dates


def test_save_fact_refuses_protected_date_and_keeps_json(tmp_path: Path, store: FactStore) -> None:
    content_dir = tmp_path / "content"
    path = save_fact(_fact(), content_dir, store)
    force_status(store.db_path, _fact().date, "published")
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
        screen_source="wien.gv.at",
        verification=Verification(
            "SUPPORTED",
            SUPPORTED_ANSWER,
            (Source("wienerlinien.at", VERIFY_URL, True),),
            official_source=True,
        ),
        models={"research": "model-a", "writing": "model-a", "verify": "model-a"},
        token_usage={"total": 293, "calls": 3},
        created_at="2026-12-01T09:30:00+01:00",
    )


def test_json_output_shape(tmp_path: Path, store: FactStore) -> None:
    path = save_fact(_fact(), tmp_path / "work" / "content", store)
    assert path.name == "2026-12-02_daily_fact.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == [  # fact_file v1 (docs/contracts/fact_file.v1.schema.json)
        "schema_version",
        "date",
        "category",
        "topic",
        "english",
        "persian",
        "research_answer",
        "sources",
        "screen_source",
        "verification",
        "models",
        "token_usage",
        "created_at",
        "status",
        "approved_at",
        "rejected_at",
    ]
    assert (data["schema_version"], data["approved_at"], data["rejected_at"]) == (1, "", "")
    assert data["sources"] == [{"title": "wien.gv.at", "url": FINAL_URL, "resolved": True}]
    assert data["verification"] == {
        "verdict": "SUPPORTED",
        "answer": SUPPORTED_ANSWER,
        "sources": [{"title": "wienerlinien.at", "url": VERIFY_URL, "resolved": True}],
        "official_source": True,
    }
    assert data["screen_source"] == "wien.gv.at"
    assert data["models"]["verify"] == "model-a"
    assert data["persian"] == PERSIAN_RING
    assert data["status"] == "draft"
    row = store.recent(1)[0]
    assert (row.date, row.status, row.english) == ("2026-12-02", "draft", ENGLISH)
    assert row.sources == (SourceRef(title="wien.gv.at", url=FINAL_URL, resolved=True),)
    # The audit trail is in the database too, not only in the JSON file.
    assert row.research_answer == ANSWER
    assert row.verification is not None
    assert row.verification.model_dump(mode="json") == data["verification"]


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
        work_dir=tmp_path / "data" / "work",
        store_dir=tmp_path / "data" / "store",
        output_dir=tmp_path / "data" / "output",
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

    json_path = tmp_path / "data" / "store" / "content" / "2026-12-02_daily_fact.json"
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
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        assert [f.date for f in db.all()] == ["2026-12-02"]


def test_cli_refuses_protected_date_before_api_calls(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        db.add(stored_fact("2026-12-02", "t", ENGLISH, PERSIAN_RING))
    force_status(tmp_path / "data" / "store" / "content.db", "2026-12-02", "published")
    assert main(["--date", "2026-12-02"]) == 1
    assert "StoreError" in capsys.readouterr().err
    assert cli.calls == []  # no tokens spent


def _saved_draft(tmp_path: Path, store: FactStore) -> Path:
    return save_fact(_fact(), tmp_path / "content", store)


@pytest.mark.parametrize(
    ("decision", "status", "stamp"),
    [("approve", "approved", "approved_at"), ("reject", "rejected", "rejected_at")],
)
def test_review_sets_status_in_db_and_json(
    tmp_path: Path,
    store: FactStore,
    capsys: pytest.CaptureFixture[str],
    decision: str,
    status: str,
    stamp: str,
) -> None:
    path = _saved_draft(tmp_path, store)
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    changed = review("2026-12-02", decision, store, tmp_path / "content", lambda: NOW, ask)
    assert changed is True
    assert prompts == [f"{decision.capitalize()} the Daily Fact for 2026-12-02? [y/N]: "]
    shown = capsys.readouterr().out
    for expected in (ENGLISH, PERSIAN_RING, "Verify verdict:  SUPPORTED", "official_source: True"):
        assert expected in shown
    assert "On-screen source: wien.gv.at" in shown
    assert VERIFY_URL in shown and FINAL_URL in shown
    row = store.get("2026-12-02")
    assert row is not None and row.status == status
    assert getattr(row, stamp) == "2026-12-01T09:30:00+01:00"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == status
    assert data[stamp] == "2026-12-01T09:30:00+01:00"
    assert (store.approved("2026-12-02", tmp_path / "content") is not None) == (
        status == "approved"
    )


@pytest.mark.parametrize("reply", ["", "n", "no", "N", "maybe", "yess"])
def test_review_default_is_no_change(tmp_path: Path, store: FactStore, reply: str) -> None:
    path = _saved_draft(tmp_path, store)
    before = path.read_bytes()
    changed = review(
        "2026-12-02", "approve", store, tmp_path / "content", lambda: NOW, lambda _: reply
    )
    assert changed is False
    assert path.read_bytes() == before
    row = store.get("2026-12-02")
    assert row is not None and row.status == "draft"
    assert store.approved("2026-12-02", tmp_path / "content") is None  # later stages see nothing


def test_review_accepts_yes_variants(tmp_path: Path, store: FactStore) -> None:
    _saved_draft(tmp_path, store)
    assert review(
        "2026-12-02", "approve", store, tmp_path / "content", lambda: NOW, lambda _: " YES "
    )


def test_only_drafts_can_be_reviewed(tmp_path: Path, store: FactStore) -> None:
    _saved_draft(tmp_path, store)
    content = tmp_path / "content"
    assert review("2026-12-02", "reject", store, content, lambda: NOW, lambda _: "y")
    for decision in ("approve", "reject"):
        with pytest.raises(StoreError, match="only drafts can be reviewed"):
            review("2026-12-02", decision, store, content, lambda: NOW, lambda _: "y")
    with pytest.raises(StoreError, match="No Daily Fact for 2026-12-09"):
        review("2026-12-09", "approve", store, content, lambda: NOW, lambda _: "y")


def test_review_needs_json_and_matching_status(tmp_path: Path, store: FactStore) -> None:
    path = _saved_draft(tmp_path, store)
    content = tmp_path / "content"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["status"] = "approved"  # JSON and DB disagree: refuse
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(StoreError, match="only drafts"):
        review("2026-12-02", "approve", store, content, lambda: NOW, lambda _: "y")
    path.unlink()
    with pytest.raises(StoreError, match="No Daily Fact"):
        review("2026-12-02", "approve", store, content, lambda: NOW, lambda _: "y")


def test_review_text_flags_missing_official_source() -> None:
    record = _fact().to_dict()
    record["verification"]["official_source"] = False
    record["verification"]["sources"] = []
    text = review_text(record)
    assert "official_source: False  <- no official source in the verify call" in text
    assert "Verify sources:\n  (none)" in text


def test_cli_approve_and_reject(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    content = tmp_path / "data" / "store" / "content"
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        save_fact(_fact(), content, db)
    replies = iter(["n", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    assert main(["--approve", "2026-12-02"]) == 0  # "n": no change
    assert "No change." in capsys.readouterr().out
    assert main(["--approve", "2026-12-02"]) == 0  # "y": approved
    assert "2026-12-02: approved at" in capsys.readouterr().out
    assert main(["--reject", "2026-12-02"]) == 1  # no longer a draft
    assert "its approval is valid; it is protected" in capsys.readouterr().err
    assert cli.calls == []  # reviewing never calls Gemini
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        approved = db.approved("2026-12-02", tmp_path / "data" / "store" / "content")
    assert approved is not None and approved.approved_at
    # An approved fact is protected: making a new draft for that date is refused.
    assert main(["--date", "2026-12-02"]) == 1
    assert "protected" in capsys.readouterr().err


def test_an_invalid_fact_changes_nothing(store: FactStore, tmp_path: Path) -> None:
    """Review finding 2 (PR #9): both contracts are checked before the row is stored, so a
    fact that fails the file contract leaves the store and the content folder untouched."""
    bad = dataclasses.replace(_fact(), screen_source="")  # valid row, invalid file
    with pytest.raises(ContractError, match="screen_source"):
        save_fact(bad, tmp_path / "content", store)
    assert store.all() == []
    assert not (tmp_path / "content").exists()


def test_cli_review_refuses_an_invalid_fact_file(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The review reads the fact file through its contract: a broken file is a clear error,
    and nothing is approved."""
    content = tmp_path / "data" / "store" / "content"
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        path = save_fact(_fact(), content, db)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "schema_version": 9}), encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["--approve", "2026-12-02"]) == 1
    assert "ContractError" in capsys.readouterr().err
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        assert db.approved("2026-12-02", tmp_path / "data" / "store" / "content") is None


def test_cli_regenerates_rejected_fact_and_keeps_history(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "data" / "store" / "content.db"
    with FactStore(db_path, 0.6) as db:
        save_fact(_fact(), tmp_path / "data" / "store" / "content", db)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["--reject", "2026-12-02"]) == 0
    capsys.readouterr()
    new_english = "Trams run along the 5.3 km Ring every day."
    cli.research.extend([_good_research(ANSWER), _supported()])
    cli.writing.append(json_response(new_english, PERSIAN_RING))

    assert main(["--date", "2026-12-02"]) == 0  # a rejected fact may be remade

    with FactStore(db_path, 0.6) as db:
        current = db.get("2026-12-02")
        history = db.history("2026-12-02")
    assert current is not None
    assert (current.status, current.english, current.rejected_at) == ("draft", new_english, "")
    assert len(history) == 1
    old, replaced_at = history[0]
    assert (old.status, old.english) == ("rejected", ENGLISH)
    assert old.rejected_at  # the human decision is kept
    assert replaced_at == current.created_at
    data = json.loads(
        (tmp_path / "data" / "store" / "content" / "2026-12-02_daily_fact.json").read_text(
            encoding="utf-8"
        )
    )
    assert (data["status"], data["english"]) == ("draft", new_english)
    assert data["rejected_at"] == ""  # the new draft carries no earlier decision


def test_cli_approved_fact_refused_before_api_calls(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        save_fact(_fact(), tmp_path / "data" / "store" / "content", db)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["--approve", "2026-12-02"]) == 0
    capsys.readouterr()
    assert main(["--date", "2026-12-02"]) == 1
    assert "status 'approved' and is protected" in capsys.readouterr().err
    assert cli.calls == []  # refused before any Gemini call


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
        ["--approve", "2026-12-02", "--preview", "clip.mp4", "--at", "3"],
        ["--approve", "2026-12-02", "--reject", "2026-12-02"],
        [],
    ],
)
def test_cli_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2


def test_cli_stops_on_a_broken_plugins_yaml_before_api_calls(
    cli: FakeGenerate, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> None:
        raise PluginError("plugin 'x' (fact_sources) supports interface 0, this code needs 1")

    monkeypatch.setattr(daily_fact, "load_plugins", broken)
    assert main(["--date", "2026-12-02"]) == 1
    assert "PluginError: plugin 'x'" in capsys.readouterr().err
    assert cli.calls == []  # no tokens spent


def test_preview_refuses_an_overlay_of_another_size(
    tmp_path: Path, brand: Brand, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plugin_dummies.good import DummyOverlay  # draws 64 x 32

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    with pytest.raises(OverlayError, match=r"draws \(64, 32\)"):
        save_preview(_fact(), video, 1.0, tmp_path, brand, DummyOverlay(NoSettings()))


# runpy warns that the module is already imported: that is the situation under test.
@pytest.mark.filterwarnings("ignore:'vienna_daily.content.daily_fact' found in sys.modules")
def test_running_as_main_uses_the_imported_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m vienna_daily.content.daily_fact` loads this file as __main__, and plugins
    import vienna_daily.content.daily_fact again. The __main__ guard must call the imported
    module's main, so its exception classes (NoFactToday) are the ones main() catches."""
    import runpy

    monkeypatch.setattr(daily_fact, "main", lambda: 7)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.content.daily_fact", run_name="__main__")
    assert exit_info.value.code == 7


# ------------------------------------------------------- run manifest (Stage 5.5 item 7b)


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> _FixedDatetime:
        return cls(2026, 12, 6, 9, 0, 0, tzinfo=tz)


def _runs(tmp_path: Path) -> Path:
    return tmp_path / "data" / "store" / "runs" / "daily_fact"


def _script_good_fact(fake: FakeGenerate) -> None:
    fake.research.extend([_good_research(), _supported()])
    fake.writing.append(json_response(ENGLISH, PERSIAN_RING))


def _store_state(store: Path) -> dict[str, Any]:
    """Every file in data/store except runs/, with its bytes (content.db: its rows)."""
    state: dict[str, Any] = {}
    for path in sorted(p for p in store.rglob("*") if p.is_file()):
        relative = path.relative_to(store).as_posix()
        if relative.startswith("runs/"):
            continue
        if path.suffix == ".db":
            with sqlite3.connect(read_only_uri(path), uri=True) as conn:
                state[relative] = table_checksums(conn)
            conn.close()
        else:
            state[relative] = path.read_bytes()
    return state


def test_a_fact_run_records_a_create_only_manifest(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 0
    runs = _runs(tmp_path)
    (started,) = runs.glob("*.started.json")
    (final,) = (p for p in runs.glob("*.json") if not p.name.endswith(".started.json"))
    assert started.name.removesuffix(".started.json") == final.name.removesuffix(".json")
    assert read_manifest(started).status == "running"
    run = read_manifest(final)
    assert run.stage == "daily_fact" and run.status == "ok" and run.exit_code == 0
    assert run.command == ("vienna_daily.content.daily_fact", "--date", "2026-12-02")
    assert run.models["research"] and run.models["writing"] and run.models["verify"]
    assert run.databases == {"content.db": 2}
    fact_json = tmp_path / "data" / "store" / "content" / "2026-12-02_daily_fact.json"
    refs = {ref.role: ref for ref in run.outputs}
    assert refs["fact_json"].sha256 == sha256(fact_json)
    assert refs["content_db"].sha256 == sha256(tmp_path / "data" / "store" / "content.db")
    assert str(fact_json.resolve()) in capsys.readouterr().out


def test_the_manifest_changes_nothing_else_in_the_store(
    cli: FakeGenerate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fact JSON and content.db are written exactly as without a manifest."""
    monkeypatch.setattr(daily_fact, "datetime", _FixedDatetime)
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 0
    with_manifest = _store_state(tmp_path / "data" / "store")

    other = tmp_path / "other"
    config = Config(
        project_root=other,
        data_dir=other / "data",
        work_dir=other / "data" / "work",
        store_dir=other / "data" / "store",
        output_dir=other / "data" / "output",
        timezone="Europe/Vienna",
        secrets={ENV_NAME: FAKE_CREDENTIAL},
    )
    monkeypatch.setattr(daily_fact, "load_config", lambda: config)

    class NoRecord:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> NoRecord:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def add_output(self, ref: object) -> None:
            pass

    monkeypatch.setattr(daily_fact, "RunRecorder", NoRecord)
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 0
    assert _store_state(other / "data" / "store") == with_manifest
    assert set(with_manifest) == {"content.db", "content/2026-12-02_daily_fact.json"}


def test_the_runs_folder_is_create_only(
    cli: FakeGenerate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = _runs(tmp_path)
    runs.mkdir(parents=True)
    earlier = runs / "daily_fact_20261201T090000_aaaaaaaa.json"
    earlier.write_bytes(b'{"an": "earlier run"}\n')
    touched: list[str] = []
    for name in ("replace", "rename", "unlink"):
        original = getattr(Path, name)

        def spy(self: Path, *args: Any, _name: str = name, _original: Any = original) -> Any:
            if runs in self.resolve().parents or self.resolve() == runs:
                touched.append(f"{_name} {self.name}")
            return _original(self, *args)

        monkeypatch.setattr(Path, name, spy)
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 0
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 0  # a draft may be remade: a second run
    assert touched == []
    assert earlier.read_bytes() == b'{"an": "earlier run"}\n'
    assert len(list(runs.glob("*.started.json"))) == 2
    assert len(list(runs.iterdir())) == 5


def test_an_existing_manifest_file_is_never_overwritten(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run = RunRecorder("daily_fact", runs, tmp_path, ["x"], datetime.now, create_only=True)
    runs.mkdir()
    run.started_path.write_bytes(b"keep me")
    with pytest.raises(RunManifestError, match="already exists; it was not touched"):
        run.__enter__()
    assert run.started_path.read_bytes() == b"keep me"
    run.path.write_bytes(b"keep me too")  # the end record must not overwrite either
    with pytest.raises(RunManifestError, match="already exists; it was not touched"):
        run.__exit__(None, None, None)
    assert run.path.read_bytes() == b"keep me too"


def test_no_api_call_if_the_start_cannot_be_recorded(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _runs(tmp_path).parent.mkdir(parents=True)
    _runs(tmp_path).write_text("a file where the folder should be", encoding="utf-8")
    assert main(["--date", "2026-12-02"]) == 1
    assert "error: RunManifestError: cannot create run manifest" in capsys.readouterr().err
    assert cli.calls == []
    assert not (tmp_path / "data" / "store" / "content").exists()


def test_a_saved_fact_survives_a_manifest_that_cannot_be_finished(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = RunRecorder._create

    def full_at_the_end(self: RunRecorder, path: Path) -> None:
        if path == self.path:
            raise RunManifestError(f"cannot write run manifest {path}: disk full")
        original(self, path)

    monkeypatch.setattr(RunRecorder, "_create", full_at_the_end)
    _script_good_fact(cli)
    assert main(["--date", "2026-12-02"]) == 1
    captured = capsys.readouterr()
    fact_json = tmp_path / "data" / "store" / "content" / "2026-12-02_daily_fact.json"
    assert str(fact_json.resolve()) in captured.out  # the fact is kept and shown
    assert "only its manifest is incomplete" in captured.err
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        assert [f.date for f in db.all()] == ["2026-12-02"]
    (started,) = _runs(tmp_path).glob("*.started.json")
    assert read_manifest(started).status == "running"


def test_a_failed_fact_run_is_recorded(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.research.extend(response(ENGLISH, []) for _ in range(4))
    assert main(["--date", "2026-12-02"]) == 1
    assert "NoFactToday" in capsys.readouterr().err
    (final,) = (p for p in _runs(tmp_path).glob("*.json") if ".started" not in p.name)
    run = read_manifest(final)
    assert run.status == "failed" and run.exit_code == 1
    assert run.error is not None and run.error.startswith("NoFactToday")
    assert run.outputs == ()


def test_review_writes_no_manifest(cli: FakeGenerate, tmp_path: Path) -> None:
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        db.add(stored_fact("2026-12-02", "t", ENGLISH, PERSIAN_RING))
    main(["--reject", "2026-12-02"])
    assert not _runs(tmp_path).exists()


def test_cli_pending_lists_drafts_only(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--pending"]) == 0
    assert "Facts waiting for review: 0" in capsys.readouterr().out
    content = tmp_path / "data" / "store" / "content"
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        save_fact(_fact(), content, db)
    assert main(["--pending"]) == 0
    out = capsys.readouterr().out
    assert "Facts waiting for review: 1" in out and "  2026-12-02  " in out
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert main(["--approve", "2026-12-02"]) == 0
    capsys.readouterr()
    assert main(["--pending"]) == 0
    assert "Facts waiting for review: 0" in capsys.readouterr().out


def test_one_line_shortens_long_text() -> None:
    from vienna_daily.content.daily_fact import _one_line

    assert _one_line("a  b\nc", 10) == "a b c"
    assert _one_line("x" * 20, 10) == "xxxxxxx..."


def test_cli_pending_never_creates_content_db(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--pending"]) == 0
    assert "Facts waiting for review: 0 (no content.db yet)" in capsys.readouterr().out
    assert not (tmp_path / "data" / "store" / "content.db").exists()


def test_approve_or_reject_never_creates_an_empty_database(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review of 2026-12-08: a date with no fact must not create an empty content.db."""
    assert main(["--approve", "2026-12-02"]) == 1
    assert "No Daily Fact store at" in capsys.readouterr().err
    assert main(["--reject", "2026-12-02"]) == 1
    assert not (tmp_path / "data" / "store" / "content.db").exists()


# ------------------------------------------------------------------- own wording (--english)

OWN_ENGLISH = "Vienna's Ringstrasse is about 5.3 kilometres long."


def _draft_in_cli_store(tmp_path: Path) -> Path:
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        return save_fact(_fact(), tmp_path / "data" / "store" / "content", db)


def test_cli_own_wording_replaces_the_draft_text_after_every_gate(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft_in_cli_store(tmp_path)
    before = json.loads(path.read_text(encoding="utf-8"))
    cli.research.append(_supported())  # the fresh verification: one call, nothing else

    argv = ["--date", "2026-12-02", "--english", f"  {OWN_ENGLISH} ", "--persian", PERSIAN_RING]
    assert main(argv) == 0

    assert len(cli.calls) == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["english"], data["persian"], data["status"]) == (
        OWN_ENGLISH,
        PERSIAN_RING,
        "draft",
    )
    assert data["models"]["writing"] == "human"
    assert data["screen_source"] == "wienerlinien.at"  # chosen by the fresh verification only
    assert data["verification"]["answer"] == SUPPORTED_ANSWER
    assert (data["topic"], data["research_answer"]) == (before["topic"], before["research_answer"])
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        row = db.get("2026-12-02")
        assert db.approved("2026-12-02", tmp_path / "data" / "store" / "content") is None
    assert row is not None and (row.english, row.status) == (OWN_ENGLISH, "draft")
    assert str(path.resolve()) in capsys.readouterr().out


def _unchanged(path: Path, before: bytes, capsys: pytest.CaptureFixture[str], error: str) -> None:
    assert path.read_bytes() == before
    assert error in capsys.readouterr().err


def test_cli_own_wording_needs_an_official_source_on_screen(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft_in_cli_store(tmp_path)
    before = path.read_bytes()
    cli.research.append(
        response(SUPPORTED_ANSWER, [("tasteguide.at", REDIRECT + "t")], tokens=(40, 8))
    )
    argv = ["--date", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    _unchanged(path, before, capsys, "reached no official page")


def test_cli_own_wording_runs_the_text_rules_before_any_api_call(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft_in_cli_store(tmp_path)
    before = path.read_bytes()
    argv = ["--date", "2026-12-02", "--english", "It is 7 km long.", "--persian", PERSIAN_RING]
    assert main(argv) == 1
    _unchanged(path, before, capsys, "Persian numbers differ from English")
    assert cli.calls == []


def test_cli_own_wording_is_refused_when_verification_is_not_supported(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft_in_cli_store(tmp_path)
    before = path.read_bytes()
    cli.research.append(_supported("UNCLEAR\nThe sources give other figures."))
    argv = ["--date", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    _unchanged(path, before, capsys, "verification is not SUPPORTED")


@pytest.mark.parametrize("state", ["none", "rejected"])
def test_cli_own_wording_needs_a_draft(
    cli: FakeGenerate,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: str,
) -> None:
    if state == "rejected":
        _draft_in_cli_store(tmp_path)
        monkeypatch.setattr("builtins.input", lambda _prompt: "y")
        assert main(["--reject", "2026-12-02"]) == 0
        capsys.readouterr()
    argv = ["--date", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    assert "make one with --date first" in capsys.readouterr().err
    assert cli.calls == []
    db_path = tmp_path / "data" / "store" / "content.db"
    assert db_path.is_file() == (state == "rejected")  # never created just to refuse


@pytest.mark.parametrize("status", ["approved", "published"])
def test_cli_own_wording_never_touches_a_protected_fact(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str
) -> None:
    path = _draft_in_cli_store(tmp_path)
    db_path = tmp_path / "data" / "store" / "content.db"
    force_status(db_path, "2026-12-02", status)
    before_file, before_db = path.read_bytes(), _store_state(db_path)
    argv = ["--date", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    assert "protected" in capsys.readouterr().err
    assert cli.calls == []  # refused before any API call
    assert path.read_bytes() == before_file
    assert _store_state(db_path) == before_db


def test_cli_own_wording_unresolved_official_source_is_not_enough(
    cli: FakeGenerate, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft_in_cli_store(tmp_path)
    before = path.read_bytes()
    # titled "wien.gv.at", but its redirect never resolved: no official page was reached
    cli.research.append(
        response(SUPPORTED_ANSWER, [("wien.gv.at", REDIRECT + "unresolved")], tokens=(40, 8))
    )
    argv = ["--date", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    _unchanged(path, before, capsys, "reached no official page")


@pytest.mark.parametrize(
    ("english", "error"),
    [
        ("The Ringstrasse is about 5.3 kilometres long.", "too similar"),  # 2026-12-01's text
        ("The Ringstrasse " + "really " * 40 + "is about 5.3 kilometres long.", "chars (max"),
    ],
    ids=["repeat", "layout"],
)
def test_cli_own_wording_repeat_and_layout_gates(
    cli: FakeGenerate,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    english: str,
    error: str,
) -> None:
    path = _draft_in_cli_store(tmp_path)
    with FactStore(tmp_path / "data" / "store" / "content.db", 0.6) as db:
        db.add(stored_fact("2026-12-01", "t", ENGLISH, PERSIAN_RING))
    before = path.read_bytes()
    argv = ["--date", "2026-12-02", "--english", english, "--persian", PERSIAN_RING]
    assert main(argv) == 1
    _unchanged(path, before, capsys, error)
    assert cli.calls == []  # both gates run before the verification call


def test_own_wording_refuses_a_file_that_differs_from_the_database(
    tmp_path: Path, store: FactStore
) -> None:
    path = _saved_draft(tmp_path, store)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "english": "Edited by hand."}), encoding="utf-8")

    def never(fact: Any) -> Any:
        raise AssertionError("no gate may run")

    with pytest.raises(StoreError, match="differ"):
        own_wording("2026-12-02", OWN_ENGLISH, PERSIAN_RING, store, tmp_path / "content", never, ())


@pytest.mark.parametrize(
    "argv",
    [
        ["--date", "2026-12-02", "--english", OWN_ENGLISH],
        ["--date", "2026-12-02", "--persian", PERSIAN_RING],
        ["--approve", "2026-12-02", "--english", OWN_ENGLISH, "--persian", PERSIAN_RING],
    ],
)
def test_cli_own_wording_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_review_without_a_terminal_changes_nothing(
    tmp_path: Path, store: FactStore, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _saved_draft(tmp_path, store)
    before = path.read_bytes()

    def closed(prompt: str) -> str:
        raise EOFError

    assert not review("2026-12-02", "reject", store, tmp_path / "content", lambda: NOW, closed)
    assert path.read_bytes() == before
    assert "input is closed" in capsys.readouterr().out
    row = store.get("2026-12-02")
    assert row is not None and row.status == "draft"
