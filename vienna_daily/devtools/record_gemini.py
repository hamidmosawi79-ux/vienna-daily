"""Record real Gemini responses as test fixtures (tests/fixtures/gemini/*.json).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.record_gemini

Makes two LIVE calls with GEMINI_API_KEY from .env (a few thousand tokens):
- research.json: a grounded research call (Google Search tool), plus where each grounding
  redirect link led (so tests replay the source-link check without the network);
- write_json.json: a JSON-only writing call.

Each file holds the prompt, the model, the time, and the SDK response as JSON. Left out: HTTP
headers, the SDK call history, and each part's `thought_signature` (an opaque blob of the
model's reasoning state that the client never reads; it looks like a secret to scanners).
The key never appears in a file: every file is checked for it before it is written.
Existing fixtures are never overwritten: delete one first to record it again. Unit tests
replay these files (tests/gemini_recorded.py); they never call the API.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from vienna_daily.content.gemini import ENV_NAME, GeminiClient, GeminiError, http_options
from vienna_daily.content.settings import (
    ContentConfigError,
    ContentSettings,
    load_content_settings,
)
from vienna_daily.core import ConfigError, load_config
from vienna_daily.core.config import PROJECT_ROOT

FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "gemini"
RESEARCH_PROMPT = "How long is the Ringstrasse in Vienna? Answer in one sentence."
WRITE_PROMPT = (
    "Return only a JSON object with two keys: 'english' (one short sentence about the "
    "Vienna Ringstrasse) and 'persian' (the same sentence in Persian)."
)
_LEFT_OUT = {"sdk_http_response", "automatic_function_calling_history"}

Generate = Callable[..., types.GenerateContentResponse]


class RecordError(Exception):
    """Recording failed; no fixture was written."""


def drop_thought_signatures(data: dict[str, Any]) -> dict[str, Any]:
    """`data` (a response as JSON) without any part's `thought_signature`."""
    for candidate in data.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            part.pop("thought_signature", None)
    return data


def response_json(response: types.GenerateContentResponse) -> dict[str, Any]:
    data: dict[str, Any] = response.model_dump(mode="json", exclude_none=True, exclude=_LEFT_OUT)
    return drop_thought_signatures(data)


def grounding_uris(response: types.GenerateContentResponse) -> list[str]:
    """The grounding redirect links of the first candidate, once each, in order (the same
    order GeminiClient turns them into sources)."""
    candidate = response.candidates[0] if response.candidates else None
    metadata = candidate.grounding_metadata if candidate else None
    chunks = (metadata.grounding_chunks or []) if metadata else []
    return list(dict.fromkeys(c.web.uri for c in chunks if c.web is not None and c.web.uri))


def _write_all(files: dict[Path, dict[str, Any]], key: str) -> None:
    """Check every file for the key first, then write them all (never overwriting): a key
    found in one response means no fixture is written at all."""
    texts = {
        path: json.dumps(data, ensure_ascii=False, indent=2) + "\n" for path, data in files.items()
    }
    for path, text in texts.items():
        if key and key in text:
            raise RecordError(f"{path.name}: the API key appeared in the response; nothing written")
    for path, text in texts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as file:  # never overwrite
            file.write(text)


def record(
    client: GeminiClient,
    captured: list[types.GenerateContentResponse],
    out_dir: Path,
    key: str,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[Path]:
    """Run both calls through `client` (whose generate function appends each response to
    `captured`) and write the two fixtures. Returns the written paths."""
    targets = [out_dir / "research.json", out_dir / "write_json.json"]
    existing = [path.name for path in targets if path.exists()]
    if existing:
        raise RecordError(f"{', '.join(existing)} already exist(s): delete to record again")
    research = client.research(RESEARCH_PROMPT)
    research_response = captured[-1]
    uris = grounding_uris(research_response)
    if len(uris) != len(research.sources):
        raise RecordError("grounding links and sources do not line up; nothing written")
    resolved = {
        uri: (source.url if source.resolved else None)
        for uri, source in zip(uris, research.sources, strict=True)
    }
    written = client.write_json(WRITE_PROMPT)
    stamp = clock().isoformat(timespec="seconds")
    records = [
        {
            "recorded_at": stamp,
            "call": "research",
            "prompt": RESEARCH_PROMPT,
            "model": research.model,
            "resolved": resolved,
            "response": response_json(research_response),
        },
        {
            "recorded_at": stamp,
            "call": "write_json",
            "prompt": WRITE_PROMPT,
            "model": written.model,
            "response": response_json(captured[-1]),
        },
    ]
    _write_all(dict(zip(targets, records, strict=True)), key)
    return targets


def live_client(
    key: str, settings: ContentSettings
) -> tuple[GeminiClient, list[types.GenerateContentResponse]]:
    """A real client whose every response is also kept in the returned list."""
    sdk = genai.Client(api_key=key, http_options=http_options(settings))
    captured: list[types.GenerateContentResponse] = []

    def generate(**kwargs: Any) -> types.GenerateContentResponse:
        response = sdk.models.generate_content(**kwargs)
        captured.append(response)
        return response

    # `generate` keeps `sdk` referenced, so its HTTP connection stays open.
    return GeminiClient(key, settings, generate=generate), captured


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.record_gemini",
        description="Record real Gemini responses as test fixtures (two live API calls).",
    )
    parser.add_argument("--out", type=Path, default=FIXTURES, help="default: %(default)s")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        key = config.secret(ENV_NAME)
        client, captured = live_client(key, load_content_settings())
        paths = record(client, captured, args.out, key)
    except (ConfigError, ContentConfigError, GeminiError, RecordError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
