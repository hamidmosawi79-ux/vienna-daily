"""Thin typed wrapper over the official google-genai SDK.

- research(prompt): grounded call (Google Search tool) -> text + resolved sources.
- write_json(prompt): JSON-only call, no tools -> parsed JSON object.

Each call tries the configured models in order. A model is retried with exponential backoff
for 429, 5xx and timeouts, and once for a refused/reset connection; other API errors move on
to the next model; 401/403 stop at once (a key problem is the same for every model).
The API key never appears in an error message or log line: every message is redacted, and
SDK exceptions are not chained.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

from google import genai
from google.genai import errors, types

from vienna_daily.content.settings import ContentSettings
from vienna_daily.core.config import Config

ENV_NAME = "GEMINI_API_KEY"  # name of the .env entry (the value is only ever read from .env)
REDIRECT_HOST = "vertexaisearch.cloud.google.com"  # host of grounding redirect URLs
API_VERSION = "v1beta"  # see http_options()
_USER_AGENT = "vienna-daily/0.1 (source link check)"
_AUTH_CODES = (401, 403)
_RETRY_CODES = (429,)
_CONNECTION_RETRIES = 1  # per model, for connection refused/reset
_CONNECTION_ERROR_NAMES = frozenset({"ConnectError", "ReadError", "WriteError"})

log = logging.getLogger("vienna_daily.content.gemini")


class GeminiError(Exception):
    """A Gemini call failed on every configured model. The message never contains the key."""


class GeminiAuthError(GeminiError):
    """The key was rejected (401/403). Retrying or switching models cannot help."""


class GeminiResponseError(GeminiError):
    """The model answered, but not in the requested form (e.g. invalid JSON)."""


class GenerateFn(Protocol):
    def __call__(
        self, *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse: ...


Opener = Callable[..., Any]  # urllib.request.urlopen-compatible


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    resolved: bool  # False: `url` is still the grounding redirect link

    @property
    def domain(self) -> str:
        """Domain for display: the resolved URL's host (without www.), else the title."""
        if self.resolved:
            host = urlparse(self.url).hostname or ""
            if host:
                return host.removeprefix("www.")
        return self.title

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "url": self.url, "resolved": self.resolved}


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    tool_prompt_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.output_tokens + other.output_tokens,
            self.thinking_tokens + other.thinking_tokens,
            self.tool_prompt_tokens + other.tool_prompt_tokens,
            self.total_tokens + other.total_tokens,
            self.calls + other.calls,
        )

    @classmethod
    def of(cls, response: types.GenerateContentResponse) -> Usage:
        meta = response.usage_metadata
        if meta is None:
            return cls(calls=1)
        return cls(
            prompt_tokens=meta.prompt_token_count or 0,
            output_tokens=meta.candidates_token_count or 0,
            thinking_tokens=meta.thoughts_token_count or 0,
            tool_prompt_tokens=meta.tool_use_prompt_token_count or 0,
            total_tokens=meta.total_token_count or 0,
            calls=1,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt": self.prompt_tokens,
            "output": self.output_tokens,
            "thinking": self.thinking_tokens,
            "tool_prompt": self.tool_prompt_tokens,
            "total": self.total_tokens,
            "calls": self.calls,
        }


@dataclass(frozen=True)
class ResearchResult:
    text: str
    sources: tuple[Source, ...]
    model: str
    usage: Usage
    search_queries: tuple[str, ...] = ()  # what the model searched for (empty: no search)


@dataclass(frozen=True)
class JsonResult:
    data: dict[str, Any]
    model: str
    usage: Usage


def _is_timeout(exc: BaseException) -> bool:
    # The SDK's HTTP layer (httpx2) raises its own *Timeout* exception types, which do not
    # derive from TimeoutError. Matching the class names avoids importing that transitive
    # dependency directly.
    return isinstance(exc, TimeoutError) or any(
        "Timeout" in cls.__name__ for cls in type(exc).__mro__
    )


def _is_connection_error(exc: BaseException) -> bool:
    # Builtin ConnectionError covers refused/reset/aborted connections. The SDK's HTTP layer
    # (httpx2) raises ConnectError / ReadError / WriteError instead (matched by name, as above).
    return isinstance(exc, ConnectionError) or any(
        cls.__name__ in _CONNECTION_ERROR_NAMES for cls in type(exc).__mro__
    )


def _final_url(request: urllib.request.Request, timeout: float, opener: Opener) -> str | None:
    try:
        with opener(request, timeout=timeout) as response:
            return str(response.geturl())
    except urllib.error.HTTPError as exc:
        # The redirect was followed but the final page refused this method (e.g. 403/405 on
        # HEAD). Its address is still the one we want.
        return str(exc.geturl()) if exc.geturl() else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def resolve_url(url: str, timeout: float, opener: Opener | None = None) -> str | None:
    """Follow redirects from `url` (HEAD, then GET). Return the final URL, or None on failure.

    Only http(s) URLs are fetched. None is returned when no redirect away from the grounding
    redirect host happened, so a returned URL is always a real destination.
    """
    if urlparse(url).scheme not in ("http", "https"):
        return None
    opener = opener or urllib.request.urlopen
    for method in ("HEAD", "GET"):
        request = urllib.request.Request(url, method=method, headers={"User-Agent": _USER_AGENT})
        final = _final_url(request, timeout, opener)
        if (
            final
            and final != url
            and urlparse(final).scheme in ("http", "https")
            and urlparse(final).hostname not in (None, REDIRECT_HOST)
        ):
            return final
    return None


def http_options(settings: ContentSettings) -> types.HttpOptions:
    """SDK HTTP options. The API version is pinned to v1beta: google-genai 3.6 defaults the
    Gemini API to v1 (GOOGLE_AI_API_DEFAULT_VERSION), where gemini-2.5-flash refuses the
    Google Search tool ("Search as tool is not enabled for api version v1")."""
    return types.HttpOptions(
        api_version=API_VERSION, timeout=round(settings.request_timeout * 1000)
    )


def _grounding(response: types.GenerateContentResponse) -> types.GroundingMetadata | None:
    """Grounding metadata of the first candidate (None when the model did not search)."""
    candidate = response.candidates[0] if response.candidates else None
    return candidate.grounding_metadata if candidate else None


def _strip_fences(text: str) -> str:
    """Remove a ```json ... ``` wrapper if the model added one."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        body = stripped[3:-3]
        return body.removeprefix("json").strip()
    return stripped


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        settings: ContentSettings,
        generate: GenerateFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        opener: Opener | None = None,
    ) -> None:
        if not api_key:
            raise GeminiError(f"{ENV_NAME} is empty")
        self._key = api_key
        self.settings = settings
        self._sleep = sleep
        self._opener = opener
        self._sdk: genai.Client | None = None
        if generate is None:
            # Keep the SDK client referenced: when it is garbage-collected it closes its HTTP
            # connection, and the bound generate_content alone does not keep it alive.
            self._sdk = genai.Client(api_key=api_key, http_options=http_options(settings))
            generate = self._sdk.models.generate_content
        self._generate: GenerateFn = generate

    def __repr__(self) -> str:  # never show the key
        return f"GeminiClient(models={self.settings.research_models!r})"

    @classmethod
    def from_config(cls, config: Config, settings: ContentSettings) -> GeminiClient:
        return cls(config.secret(ENV_NAME), settings)

    def redact(self, text: object) -> str:
        return str(text).replace(self._key, "[REDACTED]")

    def _describe(self, exc: BaseException) -> str:
        if isinstance(exc, errors.APIError):
            return self.redact(f"{exc.code} {exc.status}: {exc.message}")
        return self.redact(f"{type(exc).__name__}: {exc}")

    def _for_model(
        self, config: types.GenerateContentConfig, model: str
    ) -> types.GenerateContentConfig:
        """`config` plus this model's configured thinking level (unchanged if none is set)."""
        level = self.settings.thinking_levels.get(model)
        if level is None:
            return config
        thinking = types.ThinkingConfig(thinking_level=types.ThinkingLevel(level.upper()))
        return config.model_copy(update={"thinking_config": thinking})

    def _call(
        self, models: Sequence[str], prompt: str, config: types.GenerateContentConfig, what: str
    ) -> tuple[types.GenerateContentResponse, str]:
        failures: list[str] = []
        retries = self.settings.retry.per_model
        for model in models:
            model_config = self._for_model(config, model)
            connection_retries = 0
            for attempt in range(retries + 1):
                try:
                    return self._generate(model=model, contents=prompt, config=model_config), model
                except Exception as exc:  # classified below; never chained (key safety)
                    error: BaseException = exc
                message = self._describe(error)
                if isinstance(error, errors.APIError):
                    if error.code in _AUTH_CODES:
                        raise GeminiAuthError(f"{what}: key rejected ({message})")
                    retryable = error.code in _RETRY_CODES or error.code >= 500
                elif _is_timeout(error):
                    retryable = True
                elif _is_connection_error(error):
                    # Connection refused/reset: one retry per model, then the next model.
                    retryable = connection_retries < _CONNECTION_RETRIES
                    connection_retries += 1
                else:  # unexpected error: not a model or network problem, stop here
                    raise GeminiError(f"{what} with {model} failed: {message}")
                if retryable and attempt < retries:
                    delay = self.settings.retry.delay(attempt)
                    log.warning(
                        "%s: %s failed (%s); retry %d/%d in %.0f s",
                        what,
                        model,
                        message,
                        attempt + 1,
                        retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                log.warning("%s: giving up on %s (%s)", what, model, message)
                failures.append(f"{model}: {message}")
                break
        raise GeminiError(f"{what} failed on every model: " + "; ".join(failures))

    def research(self, prompt: str, models: Sequence[str] | None = None) -> ResearchResult:
        """Grounded call with the Google Search tool. Sources come from grounding metadata.

        `models` overrides the configured research models (e.g. the verify models).
        """
        config = types.GenerateContentConfig(
            temperature=self.settings.temperature,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )
        chosen = models if models is not None else self.settings.research_models
        response, model = self._call(chosen, prompt, config, "research")
        metadata = _grounding(response)
        queries = tuple(metadata.web_search_queries or []) if metadata else ()
        chunks = len(metadata.grounding_chunks or []) if metadata else 0
        # Counts only: never the prompt, the answer or the key.
        log.debug("research with %s: %d search queries, %d chunks", model, len(queries), chunks)
        return ResearchResult(
            text=(response.text or "").strip(),
            sources=self._sources(metadata),
            model=model,
            usage=Usage.of(response),
            search_queries=queries,
        )

    def write_json(self, prompt: str) -> JsonResult:
        """JSON-only call (no tools). Raises GeminiResponseError if the answer is not an object."""
        config = types.GenerateContentConfig(
            temperature=self.settings.temperature,
            response_mime_type="application/json",
        )
        response, model = self._call(self.settings.writing_models, prompt, config, "writing")
        try:
            data = json.loads(_strip_fences(response.text or ""))
        except json.JSONDecodeError as exc:
            raise GeminiResponseError(f"{model} did not return valid JSON: {exc.msg}") from None
        if not isinstance(data, dict):
            raise GeminiResponseError(f"{model} returned JSON that is not an object")
        return JsonResult(data=data, model=model, usage=Usage.of(response))

    def _sources(self, metadata: types.GroundingMetadata | None) -> tuple[Source, ...]:
        sources: list[Source] = []
        seen: set[str] = set()
        for chunk in (metadata.grounding_chunks or []) if metadata else []:
            web = chunk.web
            if web is None or not web.uri or web.uri in seen:
                continue
            seen.add(web.uri)
            title = (web.title or "").strip() or (urlparse(web.uri).hostname or web.uri)
            final = resolve_url(web.uri, self.settings.url_resolve_timeout, self._opener)
            if final is None:
                log.info("Source %r: redirect could not be resolved; kept unresolved", title)
                sources.append(Source(title=title, url=web.uri, resolved=False))
            else:
                sources.append(Source(title=title, url=final, resolved=True))
        return tuple(sources)
