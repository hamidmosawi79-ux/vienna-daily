"""Shared fakes for the content tests. Gemini is fully mocked: nothing here uses the network."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from typing import Any

import yaml
from google.genai import errors, types

from vienna_daily.content.gemini import GeminiClient
from vienna_daily.content.settings import ContentSettings, RetryPolicy
from vienna_daily.contracts import StoredFact

# Not a real key: a recognisable marker so tests can check it never leaks.
FAKE_CREDENTIAL = "FAKE-CREDENTIAL-FOR-TESTS-0001"

# Persian text comes from the overlay samples (data, not Python literals): Persian letters and
# digits look like Latin ones to ruff (RUF001), and ruff format turns \u escapes back into them.
_SAMPLES = yaml.safe_load(
    (Path(__file__).parent / "overlay_samples.yaml").read_text(encoding="utf-8")
)
PERSIAN_SHORT: str = _SAMPLES["short"]["persian"]
PERSIAN_RING: str = _SAMPLES["title_source"]["persian"]

REDIRECT = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"


def make_settings(**overrides: Any) -> ContentSettings:
    values: dict[str, Any] = {
        "research_models": ("model-a", "model-b"),
        "writing_models": ("model-a", "model-b"),
        "verify_models": ("model-a", "model-b"),
        "temperature": 0.4,
        "retry": RetryPolicy(per_model=3, backoff_start=5.0),
        "request_timeout": 60.0,
        "url_resolve_timeout": 5.0,
        "english_max_chars": 180,
        "persian_max_chars": 200,
        "english_max_numbers": 2,
        "repeat_similarity_threshold": 0.6,
        "same_topic_facts_in_prompt": 3,
        "flow_retries": 3,
        "ranking_words": ("largest", "biggest", "oldest", "best", "first"),
        "official_domains": ("wien.gv.at", "wienerlinien.at", "statistik.at"),  # config order
    }
    values.update(overrides)
    return ContentSettings(**values)


def response(
    text: str | None,
    sources: list[tuple[str, str]] | None = None,
    tokens: tuple[int, int] = (10, 5),
    queries: list[str] | None = None,
) -> types.GenerateContentResponse:
    """A real SDK response object: text, optional grounding (chunks as (title, uri) and search
    queries; same shape as a real grounded answer), usage."""
    grounding = None
    if sources is not None or queries is not None:
        grounding = types.GroundingMetadata(
            web_search_queries=queries,
            grounding_chunks=[
                types.GroundingChunk(web=types.GroundingChunkWeb(title=title, uri=uri))
                for title, uri in sources or []
            ],
        )
    parts = [types.Part(text=text)] if text is not None else []
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts), grounding_metadata=grounding
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=tokens[0],
            candidates_token_count=tokens[1],
            total_token_count=sum(tokens),
        ),
    )


def json_response(english: str, persian: str, confidence: str = "high") -> Any:
    payload = {"english": english, "persian": persian, "confidence": confidence}
    return response(json.dumps(payload, ensure_ascii=False))


def api_error(code: int, message: str = "failed", status: str = "ERROR") -> errors.APIError:
    body = {"error": {"code": code, "message": message, "status": status}}
    if code >= 500:
        return errors.ServerError(code, body)
    return errors.ClientError(code, body)


Step = types.GenerateContentResponse | BaseException


@dataclass
class FakeGenerate:
    """Scripted generate_content: separate queues for grounded (research) and JSON calls."""

    research: list[Step] = field(default_factory=list)
    writing: list[Step] = field(default_factory=list)
    calls: list[tuple[str, str, str]] = field(default_factory=list)  # (kind, model, prompt)

    def __call__(
        self, *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        kind = "research" if config.tools else "writing"
        self.calls.append((kind, model, contents))
        queue = self.research if kind == "research" else self.writing
        if not queue:
            raise AssertionError(f"Unexpected {kind} call to {model}")
        step = queue.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class FakeHTTPResponse:
    def __init__(self, url: str) -> None:
        self._url = url

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def geturl(self) -> str:
        return self._url


def redirect_opener(mapping: dict[str, str]) -> Callable[..., FakeHTTPResponse]:
    """Opener that 'follows' redirect URL -> final URL; unknown URLs fail like no network."""

    def opener(request: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
        url = request.full_url
        if url not in mapping:
            raise urllib.error.URLError("no network in tests")
        return FakeHTTPResponse(mapping[url])

    return opener


def http_error(url: str, code: int = 405) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "refused", Message(), None)


def make_client(
    fake: FakeGenerate,
    settings: ContentSettings | None = None,
    sleeps: list[float] | None = None,
    opener: Callable[..., Any] | None = None,
) -> GeminiClient:
    recorded = sleeps if sleeps is not None else []
    return GeminiClient(
        FAKE_CREDENTIAL,
        settings or make_settings(),
        generate=fake,
        sleep=recorded.append,
        opener=opener or redirect_opener({}),
    )


def force_status(db_path: Path, day: str, status: str) -> None:
    """Test only: put a stored fact into a status that only later stages or old code set."""
    import sqlite3

    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute("UPDATE facts SET status = ? WHERE date = ?", (status, day))
    conn.close()


def stored_fact(
    date: str,
    topic: str,
    english: str,
    persian: str,
    sources: tuple[dict[str, Any], ...] = (),
    status: str = "draft",
    created_at: str = "t",
    **extra: Any,
) -> StoredFact:
    """A StoredFact from plain values (validated like a database row)."""
    return StoredFact.model_validate(
        {
            "date": date,
            "topic": topic,
            "english": english,
            "persian": persian,
            "sources": sources,
            "status": status,
            "created_at": created_at,
            **extra,
        }
    )
