"""Daily Fact: one grounded, bilingual (English + Persian) fact about Vienna/Austria per date.

Run with the project's .venv Python:
    .venv\\Scripts\\python.exe -m vienna_daily.content.daily_fact --date YYYY-MM-DD
        [--preview <video> --at <sec>]
    .venv\\Scripts\\python.exe -m vienna_daily.content.daily_fact --approve YYYY-MM-DD
    .venv\\Scripts\\python.exe -m vienna_daily.content.daily_fact --reject YYYY-MM-DD

Flow for one date (see make()):
  1. category = date.toordinal() % number of categories; the topic rotates each time that
     category comes round. Same date -> same topic.
  2. Grounded research call (Google Search) with a SHORT question -> the research answer.
     Rejected without sources. (A long styled prompt made the model skip the search.)
  3. JSON writing call (no search) -> the Daily Fact: English rewritten from the research answer
     in a friendly style, using only claims stated there (details may be dropped, none added or
     changed; each number keeps exactly what it measures), its Persian version, and a
     confidence. Rejected unless "high", if the English has a ranking/superlative word, or
     if it has more than english_max_numbers numbers (fewer claims, fewer chances to be wrong).
  4. Length + overlay layout check; one request for a shorter version, then rejected.
  5. Repeat check against the store.                               Rejected if too similar.
  6. Verify: a separate short grounded call (a different model goes first) asks whether the
     final English is accurate, preferring official sources and checking what each number
     describes. Rejected unless it has sources and its first line is exactly SUPPORTED.
     Whether it had an official source is recorded for the human review.
  On a rejection the flow retries with the next topic of the same category. When every attempt
  is rejected, NoFactToday is raised. There is never a fallback to an unverified fact.
Output: data/store/content/<date>_daily_fact.json (with the research answer as an audit trail)
and a "draft" row in data/store/content.db. Nothing is published.
Each --date run records a run manifest in data/store/runs/daily_fact/ (core/run_manifest.py,
create-only: files there are never overwritten, renamed or deleted). If the start cannot be
recorded, the run is refused before any API call; if only the end cannot, the saved fact is
kept and printed, and the exit code is 1.

Human review: --approve / --reject show the draft and ask y/N; only drafts can be reviewed.
Later stages may use a fact only once its status is "approved" (FactStore.approved).
--date may replace a draft or a rejected fact (the rejected one is kept in facts_history);
an approved fact is never replaced.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from vienna_daily.content.gemini import (
    GeminiClient,
    GeminiError,
    GeminiResponseError,
    Source,
    Usage,
)
from vienna_daily.content.settings import (
    Category,
    ContentConfigError,
    ContentSettings,
    load_content_settings,
)
from vienna_daily.content.store import (
    STATUS_APPROVED,
    STATUS_DRAFT,
    STATUS_REJECTED,
    ApprovalError,
    FactStore,
    StoreError,
)
from vienna_daily.contracts import (
    ROW_CONTENT_FIELDS,
    ContractError,
    FactFile,
    StoredFact,
    content_sha256,
    fact_file_path,
    read_fact_file,
    validate,
    write_fact_file,
)
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.run_manifest import RunManifestError, RunRecorder, file_ref
from vienna_daily.overlay import (
    Brand,
    BrandError,
    OverlayError,
    OverlaySpec,
    load_brand,
    render_overlay,
    save_png,
)
from vienna_daily.overlay.preview import PreviewError, extract_frame
from vienna_daily.plugins.protocols import FactSourceContext, OverlayTemplate
from vienna_daily.plugins.registry import PluginError, load_plugins

TITLE = "VIENNA DAILY"
# Arabic block U+0600-U+06FF (Persian letters and digits). Built from code points so that
# formatters cannot rewrite it into right-to-left literals that display reversed.
_ARABIC_SCRIPT = re.compile(f"[{chr(0x0600)}-{chr(0x06FF)}]")
VERDICTS = ("SUPPORTED", "CONTRADICTED", "UNCLEAR")
_LINK = re.compile(r"https?://|www\.", re.IGNORECASE)
# Persian (U+06F0-U+06F9) and Arabic-Indic (U+0660-U+0669) digits -> ASCII, plus the Arabic
# decimal (U+066B) and thousands (U+066C) separators. Built from code points (see above).
_DIGITS = str.maketrans(
    {
        **{chr(0x06F0 + i): str(i) for i in range(10)},
        **{chr(0x0660 + i): str(i) for i in range(10)},
        chr(0x066B): ".",
        chr(0x066C): ",",
    }
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Transport line names are names, not claims: U-Bahn U1-U6, S-Bahn S1-S99, night buses N1-N99.
# Whole tokens, case-insensitive. Only the max-numbers COUNT skips them (see counted_numbers).
_LINE_NAME = re.compile(r"\b(?:U[1-6]|S[1-9][0-9]?|N[1-9][0-9]?)\b", re.IGNORECASE)
_REVIEW_STATUS = {"approve": STATUS_APPROVED, "reject": STATUS_REJECTED}

log = logging.getLogger("vienna_daily.content.daily_fact")


class NoFactToday(Exception):  # noqa: N818 - name given by the project plan
    """Every attempt for the date was rejected. No fact is produced (never a made-up one)."""


class GateError(StoreError):
    """A changed fact did not pass the content gates again; its approval stays invalid."""


class _Rejected(Exception):  # noqa: N818 - internal control flow, not an error
    """One attempt was rejected for a reason that a different topic might avoid."""


@dataclass(frozen=True)
class Verification:
    """Result of the separate grounded check of the final English."""

    verdict: str  # SUPPORTED (accepted facts always have this verdict)
    answer: str  # the verify call's full answer text
    sources: tuple[Source, ...]
    official_source: bool  # at least one source is on an official domain (for human review)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "official_source": self.official_source,
        }


@dataclass(frozen=True)
class DailyFact:
    date: str
    category: str
    topic: str
    english: str  # rewritten from research_answer; only claims stated there
    persian: str
    research_answer: str  # the grounded answer the fact was written from (audit trail)
    sources: tuple[Source, ...]  # research sources
    screen_source: str  # domain shown as "Source: ..." (see source_domain)
    verification: Verification
    models: dict[str, str]
    token_usage: dict[str, int]
    created_at: str
    status: str = STATUS_DRAFT

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "category": self.category,
            "topic": self.topic,
            "english": self.english,
            "persian": self.persian,
            "research_answer": self.research_answer,
            "sources": [source.to_dict() for source in self.sources],
            "screen_source": self.screen_source,
            "verification": self.verification.to_dict(),
            "models": dict(self.models),
            "token_usage": dict(self.token_usage),
            "created_at": self.created_at,
            "status": self.status,
        }

    def overlay_spec(self) -> OverlaySpec:
        return overlay_spec_of(self)


def is_official(source: Source, official_domains: Sequence[str]) -> bool:
    """True if the source's domain is an official domain or a subdomain of one."""
    return is_official_domain(source.domain, official_domains)


def is_official_domain(domain: str, official_domains: Sequence[str]) -> bool:
    """True if `domain` is an official domain or a subdomain of one."""
    return official_rank(domain, official_domains) is not None


def official_rank(domain: str, official_domains: Sequence[str]) -> int | None:
    """The position in `official_domains` of the first entry `domain` is (or is a subdomain
    of); None if it is not official. A lower rank is preferred on screen."""
    host = domain.lower()
    return next(
        (i for i, known in enumerate(official_domains)
         if host == known or host.endswith("." + known)),
        None,
    )  # fmt: skip


def source_domain(
    research: Sequence[Source],
    verify: Sequence[Source] = (),
    official_domains: Sequence[str] = (),
) -> str:
    """Domain for the on-screen "Source:".

    The resolved official source whose domain comes first in `official_domains` (the config
    lists the city's own sites before e.g. the tourism board wien.info), research before
    verify among equals; otherwise the first resolved research source; otherwise the first
    research source's title.
    """
    ranked = [
        (rank, s)
        for s in (*research, *verify)
        if s.resolved and (rank := official_rank(s.domain, official_domains)) is not None
    ]
    if ranked:
        return min(ranked, key=lambda pair: pair[0])[1].domain  # min keeps the first of equals
    resolved = next((s for s in research if s.resolved), research[0])
    return resolved.domain


def source_line(
    research: Sequence[Source],
    verify: Sequence[Source] = (),
    official_domains: Sequence[str] = (),
) -> str:
    return f"Source: {source_domain(research, verify, official_domains)}"


def numbers(text: str) -> frozenset[str]:
    """The numbers in `text`, with Persian/Arabic digits and separators made ASCII.

    "1,100" and "1100" count as the same number; "5.3" and its Persian form are equal.
    """
    ascii_text = _THOUSANDS.sub("", text.translate(_DIGITS))
    return frozenset(_NUMBER.findall(ascii_text))


def counted_numbers(text: str) -> frozenset[str]:
    """Numbers that count toward english_max_numbers: like numbers(), but line names such as
    U5, S45 or N25 are skipped. The English/Persian number match still uses numbers()."""
    return numbers(_LINE_NAME.sub(" ", text))


def ranking_pattern(words: Sequence[str]) -> re.Pattern[str] | None:
    """Whole-word, case-insensitive pattern ("largest" also matches "sixth-largest")."""
    if not words:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def pick_topic(day: date, categories: Sequence[Category], attempt: int = 0) -> tuple[str, str]:
    """(category, topic) for `day`. `attempt` moves to the next topic of the same category."""
    if not categories:
        raise ValueError("No topic categories configured")
    ordinal = day.toordinal()
    category = categories[ordinal % len(categories)]
    index = (ordinal // len(categories) + attempt) % len(category.topics)
    return category.name, category.topics[index]


# ------------------------------------------------------------------------------------ prompts


def research_prompt(topic: str, same_topic_facts: Sequence[str] = ()) -> str:
    """Short, question-like grounded prompt.

    Keep it short (Stage 4 diagnostic): with a long prompt (audience, style, length rules, a
    list of earlier facts) the model answered from memory and did not search at all. Styling
    happens in the writing step instead.
    """
    prompt = (
        f"Use Google Search. What is one specific, well-documented fact about {topic} in Vienna "
        "or Austria that someone living there would find useful or surprising? Answer in 1 or 2 "
        "plain sentences with the exact figures, dates or names. Avoid rankings."
    )
    if same_topic_facts:
        prompt += "\nPick a different fact from: " + " / ".join(same_topic_facts)
    return prompt


def verify_prompt(english: str) -> str:
    """Short grounded check of the final English (short prompts search; long ones do not)."""
    return (
        "Use Google Search, preferring official sources (e.g. Wiener Linien, Stadt Wien / "
        f'wien.gv.at, Statistik Austria). Is this statement accurate? "{english}"\n'
        "Check that each number describes the same thing as in the sources (e.g. track length "
        "vs route length).\n"
        "Check every claim, including time words like originally, today, always, since.\n"
        "First line: exactly one word: SUPPORTED, CONTRADICTED or UNCLEAR. Then, on a new line, "
        "one sentence why."
    )


def parse_verdict(answer: str) -> str | None:
    """The verdict on the answer's first non-empty line, or None if it is not exactly one.

    Case-insensitive; punctuation and markup around the word are ignored ("**Supported.**"
    counts). Anything else ("Mostly supported", "SUPPORTED, but ...") gives None.
    """
    first = next((line for line in answer.splitlines() if line.strip()), "")
    word = re.sub(r"^\W+|\W+$", "", first).upper()
    return word if word in VERDICTS else None


_ACCURACY_RULES = """Accuracy rules:
- Use ONLY claims that are stated in the researched answer. You may leave out details; you may
  not add, change, round or combine any number, date, name or claim.
- Never invent numbers, dates or names. Where the researched answer is general, stay general.
- No rankings or superlatives at all (largest, sixth-largest, oldest, first, only, most ...),
  even if the researched answer states them. Do not use ranking words even as idioms
  (e.g. 'Best part?').
- Keep exactly what each number measures, in the researched answer's words (route length vs
  track length, lines vs routes, residents vs visitors). Never change or generalise the unit.
- No sources, links, citation markers or footnotes inside the text."""

_JSON_SHAPE = '{"english": "...", "persian": "...", "confidence": "high" or "low"}'


def _fields(english_max: int, persian_max: int, max_numbers: int) -> str:
    return f"""1. "english": a friendly, natural Daily Fact, the way a local friend would tell it
   (not a tourist guide). At most 2 short sentences and at most {english_max} characters.
   At most {max_numbers} numbers in total (years count; line names like U5 do not): pick the
   most useful ones, leave the rest out.
2. "persian": a natural, non-literal Persian (Farsi) version of your English, the way a friend
   would tell it as a tip. Same meaning, no added claims. Persian script (Latin letters only for
   names). Write every number with digits: exactly the numbers in your English, no others.
   At most {persian_max} characters.
3. "confidence": "high" only if every claim in your English is stated in the researched answer;
   otherwise "low"."""


def writing_prompt(
    research_answer: str, english_max: int, persian_max: int, max_numbers: int
) -> str:
    return f"""Researched answer (from a Google Search grounded answer):
{research_answer}

Turn it into one short "Daily Fact" for a video about everyday life in Vienna.
Audience: Persian speakers living in Vienna, and an international audience.

{_fields(english_max, persian_max, max_numbers)}

{_ACCURACY_RULES}

Return only this JSON object: {_JSON_SHAPE}"""


def shorten_prompt(
    research_answer: str,
    english: str,
    persian: str,
    english_max: int,
    persian_max: int,
    max_numbers: int,
) -> str:
    return f"""Researched answer (from a Google Search grounded answer):
{research_answer}

This Daily Fact written from it is too long for the on-screen text of a short video:
English: {english}
Persian: {persian}

Write a shorter version of the SAME fact. You may only leave out words or details.

{_fields(english_max, persian_max, max_numbers)}

{_ACCURACY_RULES}

Return only this JSON object: {_JSON_SHAPE}"""


# ------------------------------------------------------------------------------------- maker


@dataclass
class _Run:
    usage: Usage = field(default_factory=Usage)
    research_model: str = ""
    writing_model: str = ""
    verify_model: str = ""
    candidate: str = ""  # English of the current attempt, once written (for rejection logs)


def _clean(text: str) -> str:
    return " ".join(text.split())


class DailyFactMaker:
    def __init__(
        self,
        client: GeminiClient,
        store: FactStore,
        settings: ContentSettings,
        categories: Sequence[Category],
        brand: Brand,
        clock: Callable[[], datetime],
    ) -> None:
        self.client = client
        self.store = store
        self.settings = settings
        self.categories = tuple(categories)
        self.brand = brand
        self.clock = clock
        self._ranking = ranking_pattern(settings.ranking_words)

    def make(self, day: date) -> DailyFact:
        """Produce the fact for `day`, or raise NoFactToday. GeminiError propagates."""
        run = _Run()
        reasons: list[str] = []
        for attempt in range(self.settings.flow_retries + 1):
            category, topic = pick_topic(day, self.categories, attempt)
            log.info("Attempt %d: %s / %s", attempt + 1, category, topic)
            # Per attempt: a rejected attempt must not report the previous attempt's values.
            run.candidate = run.research_model = run.writing_model = run.verify_model = ""
            try:
                return self._attempt(day, category, topic, run)
            except _Rejected as rejection:
                log.warning(
                    "Attempt %d rejected (%s): %s | candidate English: %s"
                    " | models: research=%s writing=%s verify=%s",
                    attempt + 1,
                    topic,
                    rejection,
                    repr(run.candidate) if run.candidate else "(none written yet)",
                    run.research_model or "-",
                    run.writing_model or "-",
                    run.verify_model or "-",
                )
                reasons.append(f"{topic}: {rejection}")
        raise NoFactToday(
            f"No fact for {day.isoformat()} after {len(reasons)} attempts: " + " | ".join(reasons)
        )

    def _write(self, prompt: str, run: _Run) -> tuple[str, str]:
        """One JSON call -> (english, persian). Rejects bad JSON shape or low confidence."""
        try:
            result = self.client.write_json(prompt)
        except GeminiResponseError as exc:
            raise _Rejected(str(exc)) from None
        run.usage += result.usage
        run.writing_model = result.model
        data = result.data
        english, persian, confidence = (data.get(k) for k in ("english", "persian", "confidence"))
        if not isinstance(english, str) or not isinstance(persian, str):
            raise _Rejected("writing answer is missing 'english' or 'persian' text")
        if confidence != "high":
            raise _Rejected(f"confidence is {confidence!r}, not 'high'")
        english, persian = _clean(english), _clean(persian)
        run.candidate = english
        self._check_text(english, persian)
        return english, persian

    def _check_text(self, english: str, persian: str) -> None:
        """The text rules every fact passes (4.2 number rules included); _Rejected if not."""
        if not english:
            raise _Rejected("writing answer has empty English")
        if self._ranking is not None and (found := self._ranking.search(english)):
            raise _Rejected(f"English contains a ranking word: {found.group(0)!r}")
        # Fewer claims per fact: each extra number is one more thing that can be wrong.
        found_numbers = counted_numbers(english)
        if len(found_numbers) > self.settings.english_max_numbers:
            raise _Rejected(
                f"English has {len(found_numbers)} numbers {sorted(found_numbers)} "
                f"(max {self.settings.english_max_numbers})"
            )
        if not _ARABIC_SCRIPT.search(persian):
            raise _Rejected("Persian text contains no Persian script")
        if _LINK.search(english) or _LINK.search(persian):
            raise _Rejected("fact text contains a link")
        # The Persian is not verified separately: at least its numbers must match the English.
        english_numbers, persian_numbers = numbers(english), numbers(persian)
        if english_numbers != persian_numbers:
            raise _Rejected(
                "Persian numbers differ from English: "
                f"missing {sorted(english_numbers - persian_numbers)}, "
                f"extra {sorted(persian_numbers - english_numbers)}"
            )

    def recheck(self, fact: FactFile) -> FactFile:
        """Run the content gates of a new fact again on a fact whose content changed after
        its approval: the text and 4.2 number rules, the repeat check, the layout fit and a
        fresh 4.1 grounded verification (SUPPORTED with sources). Returns the fact with the
        new verification and on-screen source; GateError if any gate fails (one Gemini call
        at most, no retries: a human edited this text, so it is not rewritten here)."""
        run = _Run()
        domains = self.settings.official_domains
        try:
            if _clean(fact.english) != fact.english or _clean(fact.persian) != fact.persian:
                raise _Rejected("the text has extra whitespace")
            self._check_text(fact.english, fact.persian)
            if len(fact.english) > self.settings.english_max_chars:
                raise _Rejected(
                    f"English is {len(fact.english)} chars (max {self.settings.english_max_chars})"
                )
            if self.store.is_repeat(fact.english, exclude_date=fact.date):
                raise _Rejected("too similar to a stored fact")
            verification = self._verify(fact.english, run)
            # Only the fresh verification decides the on-screen source: the file's sources
            # (and their resolved flags) may have been edited by hand.
            screen = source_domain(verification.sources, (), domains)
            if problem := self._fits(fact.english, fact.persian, f"Source: {screen}"):
                raise _Rejected(problem)
        except _Rejected as exc:
            raise GateError(
                f"The changed fact for {fact.date} did not pass the content gates again: {exc}"
            ) from None
        usage = run.usage.to_dict()
        return validate(
            FactFile,
            {
                **fact.model_dump(mode="json"),
                "verification": verification.to_dict(),
                "screen_source": screen,
                "models": {**fact.models, "verify": run.verify_model},
                "token_usage": {
                    key: fact.token_usage.get(key, 0) + usage.get(key, 0)
                    for key in {*fact.token_usage, *usage}
                },
            },
            f"re-checked fact {fact.date}",
        )

    def _fits(self, english: str, persian: str, line: str) -> str | None:
        """None if the text fits with this source line; otherwise why it does not."""
        if len(english) > self.settings.english_max_chars:
            return f"English is {len(english)} chars (max {self.settings.english_max_chars})"
        if len(persian) > self.settings.persian_max_chars:
            return f"Persian is {len(persian)} chars (max {self.settings.persian_max_chars})"
        spec = OverlaySpec(english, persian, title=TITLE, source=line)
        try:
            render_overlay(spec, self.brand)
        except OverlayError as exc:
            return f"overlay does not fit: {exc}"
        return None

    def _verify(self, english: str, run: _Run) -> Verification:
        """Separate grounded check of the final English. Only SUPPORTED with sources passes."""
        check = self.client.research(verify_prompt(english), models=self.settings.verify_models)
        run.usage += check.usage
        run.verify_model = check.model
        answer = check.text.strip()
        if not check.sources:
            raise _Rejected(
                f"verification has no sources (searches: {len(check.search_queries)})"
                f"; answer: {_clean(answer)!r}"
            )
        verdict = parse_verdict(answer)
        if verdict != "SUPPORTED":
            raise _Rejected(f"verification is not SUPPORTED ({verdict}): {_clean(answer)!r}")
        official = any(is_official(s, self.settings.official_domains) for s in check.sources)
        return Verification(
            verdict=verdict, answer=answer, sources=check.sources, official_source=official
        )

    def _attempt(self, day: date, category: str, topic: str, run: _Run) -> DailyFact:
        settings = self.settings
        domains = settings.official_domains
        earlier = self.store.for_topic(topic, settings.same_topic_facts_in_prompt, day.isoformat())
        research = self.client.research(research_prompt(topic, [f.english for f in earlier]))
        run.usage += research.usage
        run.research_model = research.model
        if not research.sources:
            raise _Rejected(
                f"grounded answer has no sources (searches: {len(research.search_queries)})"
            )
        answer = _clean(research.text)
        if not answer:
            raise _Rejected("grounded answer is empty")

        # The English is rewritten from the grounded answer (style only, no added claims).
        english, persian = self._write(
            writing_prompt(
                answer,
                settings.english_max_chars,
                settings.persian_max_chars,
                settings.english_max_numbers,
            ),
            run,
        )
        line = source_line(research.sources, (), domains)
        problem = self._fits(english, persian, line)
        if problem:
            log.info("Too long (%s); asking once for a shorter version", problem)
            english, persian = self._write(
                shorten_prompt(
                    answer,
                    english,
                    persian,
                    settings.english_max_chars,
                    settings.persian_max_chars,
                    settings.english_max_numbers,
                ),
                run,
            )
            problem = self._fits(english, persian, line)
            if problem:
                raise _Rejected(f"still too long after shortening: {problem}")

        if self.store.is_repeat(english, exclude_date=day.isoformat()):
            raise _Rejected("too similar to a stored fact")

        verification = self._verify(english, run)
        # An official verify source may now be shown instead: the layout must still fit.
        screen = source_domain(research.sources, verification.sources, domains)
        final_line = f"Source: {screen}"
        if final_line != line and (problem := self._fits(english, persian, final_line)):
            raise _Rejected(f"does not fit with the source line {final_line!r}: {problem}")
        return DailyFact(
            date=day.isoformat(),
            category=category,
            topic=topic,
            english=english,
            persian=persian,
            research_answer=answer,
            sources=research.sources,
            screen_source=screen,
            verification=verification,
            models={
                "research": run.research_model,
                "writing": run.writing_model,
                "verify": run.verify_model,
            },
            token_usage=run.usage.to_dict(),
            created_at=self.clock().isoformat(timespec="seconds"),
        )


# --------------------------------------------------------------------------------- output


def fact_path(content_dir: Path, day: str) -> Path:
    return fact_file_path(content_dir, day)


_ROW_FIELDS = (
    "date",
    "topic",
    "english",
    "persian",
    "sources",
    "status",
    "created_at",
    "research_answer",
    "verification",
)


def save_fact(fact: DailyFact, content_dir: Path, store: FactStore) -> Path:
    """save_fact_file for a fact made by DailyFactMaker."""
    return save_fact_file(
        validate(FactFile, fact.to_dict(), f"new fact {fact.date}"), content_dir, store
    )


def save_fact_file(fact_file: FactFile, content_dir: Path, store: FactStore) -> Path:
    """Store the fact as a draft row, then write <content_dir>/<date>_daily_fact.json.

    Both contracts are checked first, so an invalid fact changes nothing. Then the store goes
    first: if it refuses (the date's fact is protected), the JSON file of that fact is left
    untouched.
    """
    record = fact_file.model_dump(mode="json")
    row = validate(
        StoredFact, {key: record[key] for key in _ROW_FIELDS}, f"new fact {fact_file.date}"
    )
    store.add(row)
    path = fact_path(content_dir, fact_file.date)
    write_fact_file(path, fact_file)
    return path


HUMAN_WRITER = "human"  # models["writing"] of a draft whose wording a person gave


def own_wording(
    day: str,
    english: str,
    persian: str,
    store: FactStore,
    content_dir: Path,
    recheck: Callable[[FactFile], FactFile],
    official_domains: Sequence[str],
) -> FactFile:
    """The date's draft with the lead's own wording, through every content gate again.

    The wording replaces the English and Persian of the existing draft; its topic, research
    answer and research sources stay. The draft's earlier wording is not kept (drafts are
    replaced, as with a new --date run; only rejected facts go to facts_history).
    `recheck` (DailyFactMaker.recheck) runs the text and number rules, the repeat check, the
    layout fit and a fresh grounded verification, which alone picks the on-screen source;
    that source must be an official page the verification actually reached (a person's
    wording is shown only beside an official source). The Persian is checked for its
    numbers only: its meaning is for the human review. The result is still a draft:
    approving it is a separate human review. GateError if a gate fails; nothing is saved
    here.
    """
    stored = store.get(day)
    path = fact_path(content_dir, day)
    if stored is None or stored.status != STATUS_DRAFT or not path.is_file():
        raise StoreError(
            f"Own wording replaces the text of the draft for {day}; there is none "
            "(make one with --date first)"
        )
    fact_file = read_fact_file(path)
    record = fact_file.model_dump(mode="json")
    if fact_file.status != STATUS_DRAFT or {k: record[k] for k in ROW_CONTENT_FIELDS} != (
        stored.model_dump(mode="json", include=set(ROW_CONTENT_FIELDS))
    ):
        raise StoreError(f"content.db and {path.name} differ for {day}; nothing changed")
    edited = validate(
        FactFile,
        {
            **record,
            "english": _clean(english),
            "persian": _clean(persian),
            "models": {**fact_file.models, "writing": HUMAN_WRITER},
        },
        f"own wording for {day}",
    )
    checked = recheck(edited)  # GateError: nothing changed
    # Only a page actually reached counts: an unresolved source's "domain" is just its title.
    reached = {
        (urlparse(source.url).hostname or "").removeprefix("www.")
        for source in checked.verification.sources
        if source.resolved
    }
    official = {host for host in reached if host and is_official_domain(host, official_domains)}
    if checked.screen_source not in official:
        raise GateError(
            f"The verification of the own wording for {day} reached no official page to show "
            f"(on-screen source would be {checked.screen_source}); nothing changed"
        )
    return checked


def overlay_text(fact: DailyFact | FactFile) -> OverlayText:
    """The text an overlay template draws for `fact`: both languages, the title and the
    on-screen source line."""
    return validate(
        OverlayText,
        {
            "english": fact.english,
            "persian": fact.persian,
            "title": TITLE,
            "source": f"Source: {fact.screen_source}",
        },
        f"overlay of {fact.date}",
    )


def overlay_spec_of(fact: DailyFact | FactFile) -> OverlaySpec:
    text = overlay_text(fact)
    return OverlaySpec(
        english=text.english, persian=text.persian, title=text.title, source=text.source
    )


def approved_overlay_spec(day: str, store: FactStore, content_dir: Path) -> OverlaySpec:
    """The overlay of the APPROVED fact for `day`: the entry point for rendering a video
    (Stage 7). Refuses (StoreError) if there is no approved fact, and ApprovalError if the
    fact changed after approval. Drafts are previewed with save_preview, never rendered."""
    fact = store.approved(day, content_dir)
    if fact is None:
        raise StoreError(f"No approved Daily Fact for {day}; only approved facts are rendered")
    return overlay_spec_of(fact)


def save_preview(
    fact: DailyFact | FactFile,
    video: Path,
    at: float,
    out_dir: Path,
    brand: Brand,
    template: OverlayTemplate | None = None,
) -> Path:
    """Overlay the fact on one frame of `video` (read only) -> daily_fact_<date>.png.
    `template`: the overlay template plugin (default: the brand's own text layer)."""
    if not video.is_file():
        raise PreviewError(f"Video not found: {video}")
    if at < 0:
        raise PreviewError("--at must be 0 or more seconds")
    canvas = (brand.canvas_width, brand.canvas_height)
    if template is not None and template.canvas_size != canvas:
        raise OverlayError(
            f"Overlay template {template.name!r} draws {template.canvas_size}, "
            f"the frame is {canvas}"
        )
    frame = extract_frame(video, at, brand)
    if template is None:
        frame.alpha_composite(render_overlay(overlay_spec_of(fact), brand))
    else:
        frame.alpha_composite(template.render(overlay_text(fact)))
    return save_png(frame.convert("RGB"), out_dir / f"daily_fact_{fact.date}.png")


# --------------------------------------------------------------------------------- review


def _source_lines(sources: Any) -> list[str]:
    lines = []
    for source in sources or []:
        state = "resolved" if source.get("resolved") else "unresolved"
        lines.append(f"  - {source.get('title')}  {source.get('url')}  ({state})")
    return lines or ["  (none)"]


def review_text(record: Mapping[str, Any]) -> str:
    """What a human sees before approving or rejecting a draft."""
    verification = record.get("verification") or {}
    official = verification.get("official_source")
    return "\n".join(
        [
            f"Date:     {record.get('date')}  ({record.get('category')} / {record.get('topic')})",
            f"English:  {record.get('english')}",
            f"Persian:  {record.get('persian')}",
            f"Research answer: {_clean(str(record.get('research_answer', '')))}",
            f"Verify verdict:  {verification.get('verdict')}",
            f"Verify answer:   {_clean(str(verification.get('answer', '')))}",
            f"official_source: {official}"
            + ("" if official else "  <- no official source in the verify call"),
            f"On-screen source: {record.get('screen_source')}",
            "Research sources:",
            *_source_lines(record.get("sources")),
            "Verify sources:",
            *_source_lines(verification.get("sources")),
        ]
    )


def review(
    day: str,
    decision: str,
    store: FactStore,
    content_dir: Path,
    clock: Callable[[], datetime],
    ask: Callable[[str], str] | None = None,
    recheck: Callable[[FactFile], FactFile] | None = None,
) -> bool:
    """Human approval gate: show the fact for `day`, ask y/N, then set approved or rejected.

    Reviewable: a draft, or an approved fact whose approval is no longer valid (its content
    changed after approval, it has no content hash, or its file is not marked approved, e.g.
    after a crash between the database update and the file write). Re-approving binds a new
    approval to the content shown; rejecting frees the date for a new fact. A valid approval
    is protected. Returns True if the status changed.

    Re-approving CHANGED content (the file no longer has the approved hash, the row and file
    differ, or there is no hash) needs the content gates of a new fact first: `recheck`
    (DailyFactMaker.recheck) runs before the human is asked; a human alone is not enough.
    Unchanged content (e.g. only the file status is out of step) is re-hashed without it.
    """
    status = _REVIEW_STATUS[decision]
    path = fact_path(content_dir, day)
    stored = store.get(day)
    if stored is None or not path.is_file():
        raise StoreError(f"No Daily Fact for {day} (database row and {path.name} are needed)")
    fact_file = read_fact_file(path)  # validated; an older version is upgraded in memory
    record = fact_file.model_dump(mode="json")
    invalid = ""
    fact_content = {key: record[key] for key in ROW_CONTENT_FIELDS}
    row_content = stored.model_dump(mode="json", include=set(ROW_CONTENT_FIELDS))
    changed = False
    if stored.status == STATUS_APPROVED:
        try:
            store.approved(day, content_dir)
        except ApprovalError as exc:
            invalid = str(exc)
            changed = not (
                stored.approved_sha256 == content_sha256(fact_file) and fact_content == row_content
            )
        else:
            raise StoreError(
                f"The fact for {day} is approved and its approval is valid; it is protected"
            )
    elif stored.status != STATUS_DRAFT or fact_file.status != STATUS_DRAFT:
        raise StoreError(
            f"The fact for {day} has status '{stored.status}'; only drafts can be reviewed"
        )
    # Checked before anyone is asked. Only re-approving changed content may differ (it runs
    # the gates and replaces the row); a reject would archive text nobody saw.
    if (not changed or status != STATUS_APPROVED) and fact_content != row_content:
        raise StoreError(
            f"content.db and {path.name} differ for {day}; refusing to review (nothing changed)"
        )
    new_content = None
    if changed and status == STATUS_APPROVED:
        if recheck is None:
            raise StoreError(
                f"The fact for {day} changed since its approval: re-approving it needs the "
                "content gates again (4.1 verification, 4.2 number rules); nothing changed"
            )
        fact_file = recheck(fact_file)  # GateError: nothing changed
        record = fact_file.model_dump(mode="json")
        new_content = validate(
            StoredFact,
            {
                **fact_file.model_dump(mode="json", include=set(ROW_CONTENT_FIELDS)),
                "status": stored.status,
                "created_at": stored.created_at,
            },
            f"re-checked fact {day}",
        )
    print(review_text(record))
    if new_content is not None:
        print("Content gates passed again (new verification above).")
    if invalid:
        print(f"NOTE: this fact was approved, but the approval is no longer valid: {invalid}")
    try:
        reply = (ask or input)(f"{decision.capitalize()} the Daily Fact for {day}? [y/N]: ")
    except EOFError:  # no terminal (input closed): never a yes
        print("\nNo answer (input is closed); no change.")
        return False
    if reply.strip().lower() not in ("y", "yes"):
        print("No change.")
        return False
    at = clock().isoformat(timespec="seconds")
    # The approval is bound to the content of the file under review (docs/adr/0004).
    digest = content_sha256(fact_file) if status == STATUS_APPROVED else ""
    reviewed = validate(FactFile, {**record, "status": status, f"{status}_at": at}, str(path))
    store.set_status(day, status, at, digest, from_status=stored.status, content=new_content)
    # Database first: if this write fails, the row is approved but the file is not, so the
    # approval counts as invalid (FactStore.approved) and a new review repairs it.
    write_fact_file(path, reviewed)
    log.info("Daily Fact %s %s by human review at %s", day, status, at)
    print(f"{day}: {status} at {at}")
    return True


# ------------------------------------------------------------------------------------ CLI


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date in YYYY-MM-DD form: {value!r}") from None


def _one_line(text: str, width: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _utf8_stdout() -> None:
    """Persian text must not crash a console/pipe with a legacy code page."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            reconfigure(encoding="utf-8", errors="replace")


def check_old_location(work_dir: Path) -> None:
    """Refuse to run while precious data is still in work_dir (its place before Stage 5.5):
    a new, empty content.db in the store would otherwise hide the real one."""
    stale = [work_dir / "content.db"] if (work_dir / "content.db").exists() else []
    old_content = work_dir / "content"
    if old_content.is_dir() and any(p.is_file() for p in old_content.rglob("*")):
        stale.append(old_content)
    if stale:
        raise StoreError(
            f"Fact data found at its old place ({', '.join(map(str, stale))}); it belongs in "
            "paths.store_dir. Move it first: python -m vienna_daily.devtools.move_store --apply"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.content.daily_fact",
        description="Make the Daily Fact for one date (saved as a draft; nothing is published), "
        "or approve / reject a draft after reading it.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--date", type=_parse_date, help="make the draft for YYYY-MM-DD")
    action.add_argument("--approve", type=_parse_date, metavar="YYYY-MM-DD", help="approve")
    action.add_argument("--reject", type=_parse_date, metavar="YYYY-MM-DD", help="reject")
    action.add_argument(
        "--pending",
        action="store_true",
        help="list the drafts waiting for review (changes no data)",
    )
    parser.add_argument(
        "--english",
        help="with --date: your own English wording for that date's draft (replaces its text; "
        "every content gate and a new verification run again; it stays a draft)",
    )
    parser.add_argument("--persian", help="with --date and --english: your own Persian wording")
    parser.add_argument("--preview", type=Path, help="video file for a PNG preview (read only)")
    parser.add_argument("--at", type=float, help="preview frame time in seconds")
    args = parser.parse_args(argv)
    if (args.preview is None) != (args.at is None):
        parser.error("--preview and --at must be given together")
    if args.preview is not None and args.date is None:
        parser.error("--preview is only used with --date")
    if (args.english is None) != (args.persian is None):
        parser.error("--english and --persian must be given together")
    if args.english is not None and args.date is None:
        parser.error("--english and --persian are only used with --date")

    try:
        config = load_config()
        paths = build_paths(config)
        setup_logging(paths.log_file)
        check_old_location(paths.work_dir)
        plugins = load_plugins()  # fails fast, before any API call
        settings = load_content_settings()
        zone = ZoneInfo(config.timezone)
        content_dir = paths.store_dir / "content"
        db_path = paths.store_dir / "content.db"
        if args.pending:
            _utf8_stdout()
            if not db_path.is_file():  # never create content.db just to list it
                print("Facts waiting for review: 0 (no content.db yet)")
                return 0
            with FactStore(db_path, settings.repeat_similarity_threshold) as store:
                drafts = [row for row in store.all() if row.status == STATUS_DRAFT]
            print(f"Facts waiting for review: {len(drafts)}")
            for draft in drafts:
                print(f"  {draft.date}  {draft.topic}: {_one_line(draft.english, 90)}")
            return 0
        if args.date is None:
            if not db_path.is_file():  # never create content.db just to review a fact
                raise StoreError(
                    f"No Daily Fact store at {db_path}: no fact to review for "
                    f"{(args.approve or args.reject).isoformat()}"
                )
            with FactStore(db_path, settings.repeat_similarity_threshold) as store:
                source = plugins.fact_source(
                    FactSourceContext(config, store, lambda: datetime.now(zone))
                )
                _utf8_stdout()
                decision = "approve" if args.approve is not None else "reject"
                day = (args.approve or args.reject).isoformat()

                # The fact source re-checks changed content only (it builds no client otherwise).
                review(
                    day,
                    decision,
                    store,
                    content_dir,
                    lambda: datetime.now(zone),
                    None,
                    source.recheck,
                )
                return 0
        if args.english is not None and not db_path.is_file():  # never create it to refuse
            raise StoreError(
                f"Own wording replaces the text of the draft for {args.date.isoformat()}; "
                f"there is none (no {db_path.name} yet; make one with --date first)"
            )
        try:
            recorder = RunRecorder(
                "daily_fact",
                paths.store_dir / "runs" / "daily_fact",
                config.project_root,
                ["vienna_daily.content.daily_fact", *(sys.argv[1:] if argv is None else argv)],
                lambda: datetime.now(zone),
                databases={"content.db": db_path},
                models={
                    "research": settings.research_models,
                    "writing": settings.writing_models,
                    "verify": settings.verify_models,
                },
                create_only=True,  # data/store is precious: new files only
            )
        except OSError as exc:  # e.g. a config file that cannot be read for its hash
            raise RunManifestError(f"cannot prepare the run manifest: {exc}") from exc
        json_path: Path | None = None
        manifest_error: RunManifestError | None = None
        try:
            with recorder as run:  # refuses before any API call if it cannot record the start
                with FactStore(db_path, settings.repeat_similarity_threshold) as store:
                    source = plugins.fact_source(
                        FactSourceContext(config, store, lambda: datetime.now(zone))
                    )
                    # Refuse before any API call (no tokens spent) if the date is protected.
                    store.check_replaceable(args.date.isoformat())
                    if args.english is None:
                        fact = source.make(args.date)
                    else:  # the lead's wording for the existing draft (one verify call)
                        fact = own_wording(
                            args.date.isoformat(),
                            args.english,
                            args.persian,
                            store,
                            content_dir,
                            source.recheck,
                            settings.official_domains,
                        )
                    json_path = save_fact_file(fact, content_dir, store)
                try:  # after closing the store: content.db is complete
                    run.add_output(file_ref("fact_json", json_path))
                    run.add_output(file_ref("content_db", db_path))
                except OSError as exc:
                    raise RunManifestError(f"cannot record the outputs: {exc}") from exc
        except RunManifestError as exc:
            if json_path is None:
                raise
            manifest_error = exc  # the fact is saved; only its run manifest is incomplete
        assert json_path is not None  # set whenever the run did not raise
        print(json_path.resolve())
        if manifest_error is not None:  # shown at once, whatever the preview does
            print(f"error: RunManifestError: {manifest_error}", file=sys.stderr)
        if args.preview is not None:
            png = save_preview(
                fact,
                args.preview,
                args.at,
                paths.output_dir / "preview",
                load_brand(),
                plugins.overlay_template(),
            )
            print(png.resolve())
        if manifest_error is not None:
            return 1
    except (
        RunManifestError,
        NoFactToday,
        GeminiError,
        ConfigError,
        ContentConfigError,
        BrandError,
        OverlayError,
        PreviewError,
        StoreError,
        ContractError,
        PluginError,
    ) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Run the imported module's main, not this __main__ copy: plugins import
    # vienna_daily.content.daily_fact, and main() must catch that module's exception classes.
    from vienna_daily.content.daily_fact import main as _main

    raise SystemExit(_main())
