"""GeminiClient on real recorded responses (tests/fixtures/gemini). No network: the responses
and the source-link redirects are replayed. Re-record with
`python -m vienna_daily.devtools.record_gemini` (after deleting the old files)."""

from __future__ import annotations

from gemini_recorded import FIXTURES, load, recorded_response, replay_client
from google.genai import types

from vienna_daily.content.gemini import REDIRECT_HOST, Usage
from vienna_daily.devtools.record_gemini import RESEARCH_PROMPT, WRITE_PROMPT, grounding_uris


def test_the_fixtures_are_real_recordings() -> None:
    for name, prompt in (("research", RESEARCH_PROMPT), ("write_json", WRITE_PROMPT)):
        record = load(name)
        assert record["prompt"] == prompt and record["model"] and record["recorded_at"]
        assert recorded_response(record).usage_metadata is not None, name
    assert sorted(p.name for p in FIXTURES.glob("*.json")) == ["research.json", "write_json.json"]


def test_research_on_a_recorded_grounded_answer() -> None:
    record = load("research")
    client, asked = replay_client(record)
    result = client.research(record["prompt"])
    response = recorded_response(record)
    assert asked == [record["model"]] and result.model == record["model"]
    assert result.text == (response.text or "").strip() and result.text
    # One source per distinct grounding link, resolved exactly as recorded.
    links = grounding_uris(response)
    assert result.sources and len(result.sources) == len(links)
    for link, source in zip(links, result.sources, strict=True):
        final = record["resolved"][link]
        assert (source.resolved, source.url) == ((True, final) if final else (False, link))
        if source.resolved:
            assert REDIRECT_HOST not in source.url
    assert result.search_queries  # the model searched
    assert result.usage == Usage.of(response) and result.usage.total_tokens > 0


def test_write_json_on_a_recorded_answer() -> None:
    record = load("write_json")
    client, _ = replay_client(record)
    result = client.write_json(record["prompt"])
    assert set(result.data) >= {"english", "persian"}
    assert all(isinstance(result.data[key], str) and result.data[key] for key in result.data)
    assert result.usage.calls == 1


def test_a_recorded_response_round_trips_through_the_sdk_model() -> None:
    """The SDK can still read the recorded JSON (it would fail after a breaking SDK change)."""
    for name in ("research", "write_json"):
        response = recorded_response(load(name))
        again = types.GenerateContentResponse.model_validate(
            response.model_dump(mode="json", exclude_none=True)
        )
        assert again.text == response.text
