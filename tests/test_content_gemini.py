"""Tests for vienna_daily.content.gemini. The SDK call and HTTP are fully mocked."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from content_fakes import (
    FAKE_CREDENTIAL,
    REDIRECT,
    FakeGenerate,
    FakeHTTPResponse,
    api_error,
    http_error,
    make_client,
    make_settings,
    redirect_opener,
    response,
)
from google.genai import types

from vienna_daily.content.gemini import (
    ENV_NAME,
    GeminiAuthError,
    GeminiClient,
    GeminiError,
    GeminiResponseError,
    Source,
    Usage,
    http_options,
    resolve_url,
)
from vienna_daily.core.config import Config

# ------------------------------------------------------------------------- URL resolution


def test_resolve_url_follows_redirect() -> None:
    opener = redirect_opener({REDIRECT + "a": "https://www.wien.gv.at/ring"})
    assert resolve_url(REDIRECT + "a", 5.0, opener) == "https://www.wien.gv.at/ring"


def test_resolve_url_keeps_final_url_when_final_page_refuses() -> None:
    def opener(request: urllib.request.Request, timeout: float) -> Any:
        raise http_error("https://en.wikipedia.org/wiki/Ringstra%C3%9Fe", 403)

    assert resolve_url(REDIRECT + "b", 5.0, opener) == (
        "https://en.wikipedia.org/wiki/Ringstra%C3%9Fe"
    )


def test_resolve_url_falls_back_to_get() -> None:
    methods: list[str] = []

    def opener(request: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
        methods.append(request.get_method())
        assert timeout == 2.0
        if request.get_method() == "HEAD":
            raise http_error(request.full_url, 405)  # redirect host refuses HEAD
        return FakeHTTPResponse("https://www.wien.info/en")

    assert resolve_url(REDIRECT + "c", 2.0, opener) == "https://www.wien.info/en"
    assert methods == ["HEAD", "GET"]


@pytest.mark.parametrize(
    "opener_result",
    [
        urllib.error.URLError("offline"),
        TimeoutError("slow"),
        "https://vertexaisearch.cloud.google.com/still-here",  # never left the redirect host
        "file:///etc/passwd",  # not http(s)
        "same",  # no redirect happened
    ],
)
def test_resolve_url_failures(opener_result: Any) -> None:
    def opener(request: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
        if isinstance(opener_result, BaseException):
            raise opener_result
        if opener_result == "same":
            return FakeHTTPResponse(request.full_url)
        return FakeHTTPResponse(opener_result)

    assert resolve_url(REDIRECT + "d", 5.0, opener) is None


def test_resolve_url_only_fetches_http() -> None:
    def opener(request: urllib.request.Request, timeout: float) -> FakeHTTPResponse:
        raise AssertionError("must not be called")

    assert resolve_url("file:///C:/secret.txt", 5.0, opener) is None


def test_source_domain() -> None:
    assert Source("wien.gv.at", "https://www.wien.gv.at/x", True).domain == "wien.gv.at"
    assert Source("wikipedia.org", "https://en.wikipedia.org/x", True).domain == "en.wikipedia.org"
    assert Source("wien.info", REDIRECT + "x", False).domain == "wien.info"


# ------------------------------------------------------------------------------- research


def test_research_returns_text_and_resolved_sources() -> None:
    fake = FakeGenerate(
        research=[
            response(
                "  The Ringstrasse is about 5.3 km long. ",
                [
                    ("wikipedia.org", REDIRECT + "1"),
                    ("wien.info", REDIRECT + "2"),
                    ("wikipedia.org", REDIRECT + "1"),  # duplicate chunk
                    ("", REDIRECT + "3"),  # no title: falls back to the host
                ],
                tokens=(100, 20),
            )
        ]
    )
    opener = redirect_opener({REDIRECT + "1": "https://en.wikipedia.org/wiki/Ringstra%C3%9Fe"})
    result = make_client(fake, opener=opener).research("prompt")
    assert result.text == "The Ringstrasse is about 5.3 km long."
    assert result.model == "model-a"
    assert result.sources == (
        Source("wikipedia.org", "https://en.wikipedia.org/wiki/Ringstra%C3%9Fe", True),
        Source("wien.info", REDIRECT + "2", False),
        Source("vertexaisearch.cloud.google.com", REDIRECT + "3", False),
    )
    assert result.usage == Usage(100, 20, 0, 0, 120, 1)
    kind, model, prompt = fake.calls[0]
    assert (kind, model, prompt) == ("research", "model-a", "prompt")


def test_research_without_grounding_has_no_sources() -> None:
    fake = FakeGenerate(research=[response("A fact.", None)])
    result = make_client(fake).research("p")
    assert result.sources == ()
    assert result.search_queries == ()


def test_research_logs_counts_only(caplog: pytest.LogCaptureFixture) -> None:
    prompt = "PROMPT-TEXT-MUST-NOT-BE-LOGGED"
    fake = FakeGenerate(
        research=[
            response(
                "ANSWER-TEXT-MUST-NOT-BE-LOGGED",
                [("a.at", REDIRECT + "1"), ("b.at", REDIRECT + "2")],
                queries=["length of Ringstrasse Vienna"],
            )
        ]
    )
    logger = logging.getLogger("vienna_daily.content.gemini")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    logger.addHandler(caplog.handler)
    try:
        result = make_client(fake).research(prompt)
    finally:
        logger.removeHandler(caplog.handler)
    assert result.search_queries == ("length of Ringstrasse Vienna",)
    # A set: caplog's handler sits on the root logger as well as on this one.
    debug = {r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG}
    assert debug == {"research with model-a: 1 search queries, 2 chunks"}
    for secret_ish in (prompt, "ANSWER-TEXT-MUST-NOT-BE-LOGGED", FAKE_CREDENTIAL):
        assert secret_ish not in caplog.text


def test_research_sends_search_tool_and_temperature() -> None:
    seen: list[types.GenerateContentConfig] = []

    def generate(
        *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        seen.append(config)
        return response("x", [])

    client = GeminiClient(FAKE_CREDENTIAL, make_settings(), generate=generate)
    client.research("p")
    assert seen[0].temperature == 0.4
    assert seen[0].tools is not None
    tool = seen[0].tools[0]
    assert isinstance(tool, types.Tool)
    assert tool.google_search is not None


def test_thinking_level_is_set_per_model() -> None:
    seen: list[tuple[str, types.GenerateContentConfig]] = []

    def generate(
        *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        seen.append((model, config))
        if model == "model-a":
            raise api_error(404, "gone", "NOT_FOUND")  # fall back to model-b
        return response("x", [])

    settings = make_settings(thinking_levels={"model-a": "low"})
    GeminiClient(FAKE_CREDENTIAL, settings, generate=generate).research("p")
    (model_a, config_a), (model_b, config_b) = seen
    assert (model_a, model_b) == ("model-a", "model-b")
    assert config_a.thinking_config is not None
    assert config_a.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert config_a.tools  # the rest of the config is kept
    assert config_b.thinking_config is None  # not listed: model default


# ----------------------------------------------------------------------------- write_json


def test_write_json_parses_object() -> None:
    fake = FakeGenerate(writing=[response('```json\n{"a": 1}\n```')])
    result = make_client(fake).write_json("p")
    assert result.data == {"a": 1}
    assert result.model == "model-a"
    assert fake.calls[0][0] == "writing"


@pytest.mark.parametrize(
    ("text", "message"), [("not json", "valid JSON"), ("[1]", "not an object")]
)
def test_write_json_bad_answer(text: str, message: str) -> None:
    fake = FakeGenerate(writing=[response(text)])
    with pytest.raises(GeminiResponseError, match=message):
        make_client(fake).write_json("p")


def test_write_json_empty_answer() -> None:
    fake = FakeGenerate(writing=[response(None)])
    with pytest.raises(GeminiResponseError):
        make_client(fake).write_json("p")


def test_usage_without_metadata() -> None:
    assert Usage.of(types.GenerateContentResponse()) == Usage(calls=1)
    total = Usage(1, 2, 3, 4, 10, 1) + Usage(1, 1, 1, 1, 4, 1)
    assert total.to_dict() == {
        "prompt": 2,
        "output": 3,
        "thinking": 4,
        "tool_prompt": 5,
        "total": 14,
        "calls": 2,
    }


# -------------------------------------------------------------------- retries and fallback


def test_429_retries_with_backoff_then_falls_back() -> None:
    fake = FakeGenerate(
        writing=[
            api_error(429, "quota", "RESOURCE_EXHAUSTED"),
            api_error(429, "quota", "RESOURCE_EXHAUSTED"),
            api_error(429, "quota", "RESOURCE_EXHAUSTED"),
            api_error(429, "quota", "RESOURCE_EXHAUSTED"),
            response('{"ok": true}'),
        ]
    )
    sleeps: list[float] = []
    result = make_client(fake, sleeps=sleeps).write_json("p")
    assert result.model == "model-b"
    assert result.data == {"ok": True}
    assert sleeps == [5.0, 10.0, 20.0]  # 3 retries on model-a, then model-b at once
    assert [model for _, model, _ in fake.calls] == ["model-a"] * 4 + ["model-b"]


def test_5xx_and_timeout_are_retried() -> None:
    fake = FakeGenerate(
        writing=[api_error(503, "busy", "UNAVAILABLE"), TimeoutError("slow"), response("{}")]
    )
    sleeps: list[float] = []
    assert make_client(fake, sleeps=sleeps).write_json("p").model == "model-a"
    assert sleeps == [5.0, 10.0]


def test_sdk_timeout_class_is_retried() -> None:
    class ReadTimeout(Exception):  # noqa: N818 - mimics httpx2.ReadTimeout (not a TimeoutError)
        pass

    fake = FakeGenerate(writing=[ReadTimeout("read timed out"), response("{}")])
    sleeps: list[float] = []
    make_client(fake, sleeps=sleeps).write_json("p")
    assert sleeps == [5.0]


def test_other_client_error_falls_back_without_retry() -> None:
    fake = FakeGenerate(writing=[api_error(404, "model gone", "NOT_FOUND"), response("{}")])
    sleeps: list[float] = []
    assert make_client(fake, sleeps=sleeps).write_json("p").model == "model-b"
    assert sleeps == []


@pytest.mark.parametrize("code", [401, 403])
def test_auth_error_stops_at_once(code: int) -> None:
    fake = FakeGenerate(writing=[api_error(code, "API key not valid", "PERMISSION_DENIED")])
    with pytest.raises(GeminiAuthError, match="key rejected"):
        make_client(fake).write_json("p")
    assert len(fake.calls) == 1


def test_all_models_fail() -> None:
    fake = FakeGenerate(research=[api_error(404, "gone", "NOT_FOUND")] * 2)
    with pytest.raises(GeminiError, match="research failed on every model") as caught:
        make_client(fake).research("p")
    assert "model-a: 404 NOT_FOUND: gone" in str(caught.value)
    assert "model-b: 404 NOT_FOUND: gone" in str(caught.value)


def test_unexpected_error_stops() -> None:
    fake = FakeGenerate(research=[RuntimeError("bug in a callback")])
    with pytest.raises(GeminiError, match="RuntimeError: bug in a callback"):
        make_client(fake).research("p")
    assert len(fake.calls) == 1


def test_connection_error_retried_once_then_next_model() -> None:
    fake = FakeGenerate(
        writing=[
            ConnectionResetError("connection reset by peer"),
            ConnectionResetError("connection reset by peer"),  # 2nd on model-a: give up
            response('{"ok": true}'),
        ]
    )
    sleeps: list[float] = []
    result = make_client(fake, sleeps=sleeps).write_json("p")
    assert result.model == "model-b"
    assert sleeps == [5.0]  # one retry, same backoff as the other retries
    assert [model for _, model, _ in fake.calls] == ["model-a", "model-a", "model-b"]


def test_sdk_connect_error_retried_once() -> None:
    class ConnectError(Exception):  # stands in for httpx2.ConnectError (not a ConnectionError)
        pass

    fake = FakeGenerate(research=[ConnectError("connection refused"), response("x", [])])
    sleeps: list[float] = []
    assert make_client(fake, sleeps=sleeps).research("p").model == "model-a"
    assert sleeps == [5.0]


def test_connection_errors_on_every_model_fail() -> None:
    fake = FakeGenerate(research=[ConnectionError("down") for _ in range(4)])
    sleeps: list[float] = []
    with pytest.raises(GeminiError, match="research failed on every model") as caught:
        make_client(fake, sleeps=sleeps).research("p")
    assert "model-a: ConnectionError: down" in str(caught.value)
    assert "model-b: ConnectionError: down" in str(caught.value)
    assert sleeps == [5.0, 5.0]  # one retry per model
    assert len(fake.calls) == 4


# ---------------------------------------------------------------------------- key safety


def test_key_never_in_errors_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    leaky = f"bad request for key={FAKE_CREDENTIAL}"
    fake = FakeGenerate(
        writing=[*[api_error(429, leaky) for _ in range(4)], api_error(400, leaky)],
        research=[RuntimeError(leaky)],
    )
    client = make_client(fake, settings=make_settings())
    # Attach directly: setup_logging() elsewhere may stop propagation to the root logger.
    logger = logging.getLogger("vienna_daily.content.gemini")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    logger.addHandler(caplog.handler)
    try:
        with pytest.raises(GeminiError) as caught:
            client.write_json("p")
        with pytest.raises(GeminiError) as caught_research:
            client.research("p")
        auth = FakeGenerate(writing=[api_error(401, leaky)])
        with pytest.raises(GeminiAuthError) as caught_auth:
            make_client(auth).write_json("p")
    finally:
        logger.removeHandler(caplog.handler)

    for error in (caught.value, caught_research.value, caught_auth.value):
        assert FAKE_CREDENTIAL not in str(error)
        assert "[REDACTED]" in str(error)
        # Not chained: the original SDK exception (with the raw text) is not attached.
        assert error.__cause__ is None
        assert error.__context__ is None
    assert caplog.records
    assert FAKE_CREDENTIAL not in caplog.text
    assert FAKE_CREDENTIAL not in repr(client)


def test_from_config_reads_secret_and_builds_sdk_client() -> None:
    config = Config(
        project_root=Path(),
        data_dir=Path(),
        work_dir=Path(),
        store_dir=Path(),
        output_dir=Path(),
        timezone="Europe/Vienna",
        secrets={ENV_NAME: FAKE_CREDENTIAL},
    )
    client = GeminiClient.from_config(config, make_settings())  # no network until a call
    assert FAKE_CREDENTIAL not in repr(client)
    # G1: google-genai 3.6 defaults the Gemini API to v1, where gemini-2.5-flash refuses
    # the Google Search tool; the client pins v1beta.
    assert client._sdk is not None
    assert client._sdk._api_client._http_options.api_version == "v1beta"
    # Regression: the SDK client must stay referenced, or its HTTP connection gets closed
    # ("Cannot send a request, as the client has been closed").
    assert client._sdk is not None
    assert client._generate == client._sdk.models.generate_content


def test_http_options_pin_v1beta_and_timeout() -> None:
    options = http_options(make_settings(request_timeout=12.5))
    assert options.api_version == "v1beta"
    assert options.timeout == 12500  # milliseconds


def test_http_options_take_the_api_version_from_the_settings() -> None:
    assert http_options(make_settings(api_version="v1")).api_version == "v1"


def test_empty_key_rejected() -> None:
    with pytest.raises(GeminiError, match="empty"):
        GeminiClient("", make_settings(), generate=FakeGenerate())
