"""Daily Fact: one grounded, bilingual (English + Persian) fact about Vienna/Austria per date.

Run with the project's .venv Python:
    .venv\\Scripts\\python.exe -m vienna_daily.content.daily_fact --date YYYY-MM-DD
        [--preview <video> --at <sec>]

Flow for one date (see make()):
  1. category = date.toordinal() % number of categories; the topic rotates each time that
     category comes round. Same date -> same topic.
  2. Grounded research call (Google Search) with a SHORT question -> the research answer.
     Rejected without sources. (A long styled prompt made the model skip the search.)
  3. JSON writing call (no search) -> the Daily Fact: English rewritten from the research answer
     in a friendly style, using only claims stated there (details may be dropped, none added or
     changed), its Persian version, and a confidence.             Rejected unless "high".
  4. Length + overlay layout check; one request for a shorter version, then rejected.
  5. Repeat check against the store.                               Rejected if too similar.
  6. Verify: a separate short grounded call asks whether the final English is accurate,
     preferring official sources. Rejected unless it has sources and its first line is
     exactly SUPPORTED. (Grounded is not the same as verified: sources can disagree.)
  On a rejection the flow retries with the next topic of the same category. When every attempt
  is rejected, NoFactToday is raised. There is never a fallback to an unverified fact.
Output: data/work/content/<date>_daily_fact.json (with the research answer as an audit trail)
and a "draft" row in data/work/content.db. Nothing is published.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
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
    load_topics,
)
from vienna_daily.content.store import STATUS_DRAFT, FactStore, StoredFact, StoreError
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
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

log = logging.getLogger("vienna_daily.content.daily_fact")


class NoFactToday(Exception):  # noqa: N818 - name given by the project plan
    """Every attempt for the date was rejected. No fact is produced (never a made-up one)."""


class _Rejected(Exception):  # noqa: N818 - internal control flow, not an error
    """One attempt was rejected for a reason that a different topic might avoid."""


@dataclass(frozen=True)
class Verification:
    """Result of the separate grounded check of the final English."""

    verdict: str  # SUPPORTED (accepted facts always have this verdict)
    answer: str  # the verify call's full answer text
    sources: tuple[Source, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
        }


@dataclass(frozen=True)
class DailyFact:
    date: str
    category: str
    topic: str
    english: str  # rewritten from research_answer; only claims stated there
    persian: str
    research_answer: str  # the grounded answer the fact was written from (audit trail)
    sources: tuple[Source, ...]  # research sources; the first resolved one is shown on screen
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
            "verification": self.verification.to_dict(),
            "models": dict(self.models),
            "token_usage": dict(self.token_usage),
            "created_at": self.created_at,
            "status": self.status,
        }

    def overlay_spec(self) -> OverlaySpec:
        return OverlaySpec(
            english=self.english,
            persian=self.persian,
            title=TITLE,
            source=source_line(self.sources),
        )


def source_line(sources: Sequence[Source]) -> str:
    """On-screen source: the first source whose real URL is known; else the first one's title."""
    shown = next((source for source in sources if source.resolved), sources[0])
    return f"Source: {shown.domain}"


def numbers(text: str) -> frozenset[str]:
    """The numbers in `text`, with Persian/Arabic digits and separators made ASCII.

    "1,100" and "1100" count as the same number; "5.3" and its Persian form are equal.
    """
    ascii_text = _THOUSANDS.sub("", text.translate(_DIGITS))
    return frozenset(_NUMBER.findall(ascii_text))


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
        "plain sentences with the exact figures, dates or names."
    )
    if same_topic_facts:
        prompt += "\nPick a different fact from: " + " / ".join(same_topic_facts)
    return prompt


def verify_prompt(english: str) -> str:
    """Short grounded check of the final English (short prompts search; long ones do not)."""
    return (
        "Use Google Search, preferring official sources (e.g. Wiener Linien, Stadt Wien / "
        f'wien.gv.at, Statistik Austria). Is this statement accurate? "{english}"\n'
        "First line: SUPPORTED, CONTRADICTED or UNCLEAR. Then one sentence why."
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
- No superlatives or rankings (largest, oldest, first ...) unless the researched answer states
  them.
- No sources, links, citation markers or footnotes inside the text."""

_JSON_SHAPE = '{"english": "...", "persian": "...", "confidence": "high" or "low"}'


def _fields(english_max: int, persian_max: int) -> str:
    return f"""1. "english": a friendly, natural Daily Fact, the way a local friend would tell it
   (not a tourist guide). At most 2 short sentences and at most {english_max} characters.
2. "persian": a natural, non-literal Persian (Farsi) version of your English, the way a friend
   would tell it as a tip. Same meaning, no added claims. Persian script (Latin letters only for
   names). Write every number with digits: exactly the numbers in your English, no others.
   At most {persian_max} characters.
3. "confidence": "high" only if every claim in your English is stated in the researched answer;
   otherwise "low"."""


def writing_prompt(research_answer: str, english_max: int, persian_max: int) -> str:
    return f"""Researched answer (from a Google Search grounded answer):
{research_answer}

Turn it into one short "Daily Fact" for a video about everyday life in Vienna.
Audience: Persian speakers living in Vienna, and an international audience.

{_fields(english_max, persian_max)}

{_ACCURACY_RULES}

Return only this JSON object: {_JSON_SHAPE}"""


def shorten_prompt(
    research_answer: str, english: str, persian: str, english_max: int, persian_max: int
) -> str:
    return f"""Researched answer (from a Google Search grounded answer):
{research_answer}

This Daily Fact written from it is too long for the on-screen text of a short video:
English: {english}
Persian: {persian}

Write a shorter version of the SAME fact. You may only leave out words or details.

{_fields(english_max, persian_max)}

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

    def make(self, day: date) -> DailyFact:
        """Produce the fact for `day`, or raise NoFactToday. GeminiError propagates."""
        run = _Run()
        reasons: list[str] = []
        for attempt in range(self.settings.flow_retries + 1):
            category, topic = pick_topic(day, self.categories, attempt)
            log.info("Attempt %d: %s / %s", attempt + 1, category, topic)
            run.candidate = ""
            try:
                return self._attempt(day, category, topic, run)
            except _Rejected as rejection:
                log.warning(
                    "Attempt %d rejected (%s): %s | candidate English: %s",
                    attempt + 1,
                    topic,
                    rejection,
                    repr(run.candidate) if run.candidate else "(none written yet)",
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
        if not english:
            raise _Rejected("writing answer has empty English")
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
        return english, persian

    def _fits(self, english: str, persian: str, sources: Sequence[Source]) -> str | None:
        """None if the text fits; otherwise why it does not."""
        if len(english) > self.settings.english_max_chars:
            return f"English is {len(english)} chars (max {self.settings.english_max_chars})"
        if len(persian) > self.settings.persian_max_chars:
            return f"Persian is {len(persian)} chars (max {self.settings.persian_max_chars})"
        spec = OverlaySpec(english, persian, title=TITLE, source=source_line(sources))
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
        return Verification(verdict=verdict, answer=answer, sources=check.sources)

    def _attempt(self, day: date, category: str, topic: str, run: _Run) -> DailyFact:
        settings = self.settings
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
            writing_prompt(answer, settings.english_max_chars, settings.persian_max_chars), run
        )
        problem = self._fits(english, persian, research.sources)
        if problem:
            log.info("Too long (%s); asking once for a shorter version", problem)
            english, persian = self._write(
                shorten_prompt(
                    answer, english, persian, settings.english_max_chars, settings.persian_max_chars
                ),
                run,
            )
            problem = self._fits(english, persian, research.sources)
            if problem:
                raise _Rejected(f"still too long after shortening: {problem}")

        if self.store.is_repeat(english, exclude_date=day.isoformat()):
            raise _Rejected("too similar to a stored fact")

        verification = self._verify(english, run)
        return DailyFact(
            date=day.isoformat(),
            category=category,
            topic=topic,
            english=english,
            persian=persian,
            research_answer=answer,
            sources=research.sources,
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


def save_fact(fact: DailyFact, content_dir: Path, store: FactStore) -> Path:
    """Store the fact as a draft row, then write <content_dir>/<date>_daily_fact.json.

    The store goes first: if it refuses (the date's fact is protected), the JSON file of that
    fact is left untouched.
    """
    store.add(
        StoredFact(
            date=fact.date,
            topic=fact.topic,
            english=fact.english,
            persian=fact.persian,
            sources=tuple(source.to_dict() for source in fact.sources),
            status=fact.status,
            created_at=fact.created_at,
            research_answer=fact.research_answer,
            verification=fact.verification.to_dict(),
        )
    )
    content_dir.mkdir(parents=True, exist_ok=True)
    path = content_dir / f"{fact.date}_daily_fact.json"
    path.write_text(
        json.dumps(fact.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def save_preview(fact: DailyFact, video: Path, at: float, out_dir: Path, brand: Brand) -> Path:
    """Overlay the fact on one frame of `video` (read only) -> daily_fact_<date>.png."""
    if not video.is_file():
        raise PreviewError(f"Video not found: {video}")
    if at < 0:
        raise PreviewError("--at must be 0 or more seconds")
    frame = extract_frame(video, at, brand)
    frame.alpha_composite(render_overlay(fact.overlay_spec(), brand))
    return save_png(frame.convert("RGB"), out_dir / f"daily_fact_{fact.date}.png")


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date in YYYY-MM-DD form: {value!r}") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.content.daily_fact",
        description="Make the Daily Fact for one date (saved as a draft; nothing is published).",
    )
    parser.add_argument("--date", type=_parse_date, required=True, help="YYYY-MM-DD")
    parser.add_argument("--preview", type=Path, help="video file for a PNG preview (read only)")
    parser.add_argument("--at", type=float, help="preview frame time in seconds")
    args = parser.parse_args(argv)
    if (args.preview is None) != (args.at is None):
        parser.error("--preview and --at must be given together")

    try:
        config = load_config()
        paths = build_paths(config)
        setup_logging(paths.log_file)
        settings = load_content_settings()
        brand = load_brand()
        zone = ZoneInfo(config.timezone)
        with FactStore(
            paths.work_dir / "content.db", settings.repeat_similarity_threshold
        ) as store:
            # Refuse before any API call (no tokens spent) if this date's fact is protected.
            store.check_replaceable(args.date.isoformat())
            maker = DailyFactMaker(
                GeminiClient.from_config(config, settings),
                store,
                settings,
                load_topics(),
                brand,
                clock=lambda: datetime.now(zone),
            )
            fact = maker.make(args.date)
            json_path = save_fact(fact, paths.work_dir / "content", store)
        print(json_path.resolve())
        if args.preview is not None:
            png = save_preview(fact, args.preview, args.at, paths.output_dir / "preview", brand)
            print(png.resolve())
    except (
        NoFactToday,
        GeminiError,
        ConfigError,
        ContentConfigError,
        BrandError,
        OverlayError,
        PreviewError,
        StoreError,
    ) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
