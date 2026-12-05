"""Replay recorded Gemini responses (tests/fixtures/gemini, written by
`python -m vienna_daily.devtools.record_gemini`). Nothing here uses the network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from content_fakes import FAKE_CREDENTIAL, make_settings, redirect_opener
from google.genai import types

from vienna_daily.content.gemini import GeminiClient
from vienna_daily.content.settings import ContentSettings

FIXTURES = Path(__file__).parent / "fixtures" / "gemini"


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return data


def recorded_response(record: dict[str, Any]) -> types.GenerateContentResponse:
    return types.GenerateContentResponse.model_validate(record["response"])


def replay_client(
    record: dict[str, Any], settings: ContentSettings | None = None
) -> tuple[GeminiClient, list[str]]:
    """A client whose every call returns the recorded response, and whose source-link check
    follows the recorded redirects. Returns the client and the list of models it was asked."""
    response = recorded_response(record)
    asked: list[str] = []

    def generate(
        *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        asked.append(model)
        return response

    resolved = {link: final for link, final in record.get("resolved", {}).items() if final}
    client = GeminiClient(
        FAKE_CREDENTIAL,
        settings or make_settings(research_models=(record["model"],)),
        generate=generate,
        opener=redirect_opener(resolved),
    )
    return client, asked
