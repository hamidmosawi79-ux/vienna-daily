"""devtools.record_gemini, with fake Gemini calls (the real recorder makes live calls)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from content_fakes import (
    FAKE_CREDENTIAL,
    REDIRECT,
    make_settings,
    redirect_opener,
    response,
)
from google.genai import types

from vienna_daily.content.gemini import GeminiClient
from vienna_daily.devtools import record_gemini
from vienna_daily.devtools.record_gemini import RecordError, grounding_uris, record

LINK_A, LINK_B = REDIRECT + "a", REDIRECT + "b"


def fake_client(
    responses: list[types.GenerateContentResponse],
) -> tuple[GeminiClient, list[types.GenerateContentResponse]]:
    captured: list[types.GenerateContentResponse] = []

    def generate(**_: Any) -> types.GenerateContentResponse:
        captured.append(responses.pop(0))
        return captured[-1]

    client = GeminiClient(
        FAKE_CREDENTIAL,
        make_settings(),
        generate=generate,
        opener=redirect_opener({LINK_A: "https://www.wien.gv.at/ring"}),  # LINK_B: unresolved
    )
    return client, captured


def grounded() -> types.GenerateContentResponse:
    return response(
        "The Ringstrasse is about 5.3 km long.",
        [("wien.gv.at", LINK_A), ("example.org", LINK_B), ("wien.gv.at", LINK_A)],
        queries=["Ringstrasse length"],
    )


def clock() -> datetime:
    return datetime(2026, 12, 5, 21, 0, tzinfo=UTC)


def test_record_writes_both_fixtures(tmp_path: Path) -> None:
    client, captured = fake_client([grounded(), response('{"english": "x", "persian": "y"}')])
    paths = record(client, captured, tmp_path, FAKE_CREDENTIAL, clock)
    assert [p.name for p in paths] == ["research.json", "write_json.json"]
    research = json.loads(paths[0].read_text(encoding="utf-8"))
    assert research["call"] == "research" and research["model"] == "model-a"
    assert research["recorded_at"] == "2026-12-05T21:00:00+00:00"
    # Each redirect link once, with where it led (None: could not be resolved).
    assert research["resolved"] == {LINK_A: "https://www.wien.gv.at/ring", LINK_B: None}
    replayed = types.GenerateContentResponse.model_validate(research["response"])
    assert replayed.text == "The Ringstrasse is about 5.3 km long."
    writing = json.loads(paths[1].read_text(encoding="utf-8"))
    assert (
        writing["call"] == "write_json"
        and "english" in writing["response"]["candidates"][0]["content"]["parts"][0]["text"]
    )
    for path in paths:
        assert FAKE_CREDENTIAL not in path.read_text(encoding="utf-8")


def test_thought_signatures_are_left_out(tmp_path: Path) -> None:
    grounding = response("x", [("wien.gv.at", LINK_A)]).candidates
    assert grounding is not None
    signed = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="5.3 km.", thought_signature=b"opaque-model-state")],
                ),
                grounding_metadata=grounding[0].grounding_metadata,
            )
        ]
    )
    client, captured = fake_client([signed, response('{"a": 1}')])
    paths = record(client, captured, tmp_path, FAKE_CREDENTIAL, clock)
    assert "thought_signature" not in paths[0].read_text(encoding="utf-8")


def test_existing_fixtures_are_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "research.json").write_text("{}", encoding="utf-8")
    client, captured = fake_client([])
    with pytest.raises(RecordError, match="already exist"):
        record(client, captured, tmp_path, FAKE_CREDENTIAL, clock)
    assert (tmp_path / "research.json").read_text(encoding="utf-8") == "{}"  # and no API call


def test_a_response_containing_the_key_is_not_written(tmp_path: Path) -> None:
    leaky = response(f'{{"english": "{FAKE_CREDENTIAL}"}}')
    client, captured = fake_client([grounded(), leaky])
    with pytest.raises(RecordError, match="API key appeared"):
        record(client, captured, tmp_path, FAKE_CREDENTIAL, clock)
    assert list(tmp_path.iterdir()) == []  # not even the clean research.json


def test_grounding_uris_without_grounding() -> None:
    assert grounding_uris(response("no search")) == []
    assert grounding_uris(types.GenerateContentResponse(candidates=[])) == []


def test_mismatched_sources_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record_gemini, "grounding_uris", lambda _: [LINK_A])
    client, captured = fake_client([grounded()])
    with pytest.raises(RecordError, match="do not line up"):
        record(client, captured, tmp_path, FAKE_CREDENTIAL, clock)


def test_live_client_keeps_every_response(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    class FakeModels:
        def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
            sent.append(kwargs)
            return response('{"a": 1}')

    class FakeSdk:
        def __init__(self, **_: Any) -> None:
            self.models = FakeModels()

    monkeypatch.setattr("vienna_daily.devtools.record_gemini.genai.Client", FakeSdk)
    client, captured = record_gemini.live_client(FAKE_CREDENTIAL, make_settings())
    assert client.write_json("prompt").data == {"a": 1}
    assert len(captured) == 1 and sent[0]["contents"] == "prompt"


def test_main_reports_errors_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(record_gemini, "load_config", lambda: _config({}))
    assert record_gemini.main(["--out", str(tmp_path)]) == 1
    assert "not set in .env" in capsys.readouterr().err

    monkeypatch.setattr(record_gemini, "load_config", lambda: _config({"GEMINI_API_KEY": "k"}))
    monkeypatch.setattr(record_gemini, "live_client", lambda key, settings: (None, []))
    monkeypatch.setattr(
        record_gemini, "record", lambda client, captured, out, key: [out / "research.json"]
    )
    assert record_gemini.main(["--out", str(tmp_path)]) == 0
    assert "written:" in capsys.readouterr().out


def _config(secrets: dict[str, str]) -> Any:
    from vienna_daily.core import Config

    return Config(
        project_root=Path(),
        data_dir=Path(),
        work_dir=Path(),
        store_dir=Path(),
        output_dir=Path(),
        timezone="Europe/Vienna",
        secrets=secrets,
    )
