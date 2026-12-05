"""Load and validate config/content.yaml and config/topics.yaml into typed, read-only objects."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade

DEFAULT_CONTENT = PROJECT_ROOT / "config" / "content.yaml"
DEFAULT_TOPICS = PROJECT_ROOT / "config" / "topics.yaml"
THINKING_LEVELS = ("minimal", "low", "medium", "high")
_API_VERSION = re.compile(r"^v[0-9]+((alpha|beta)[0-9]*)?$")  # v1, v1beta, v1alpha2 ...


class ContentConfigError(Exception):
    """Raised when content.yaml or topics.yaml is missing, malformed or invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    per_model: int  # extra attempts per model after the first (429 / 5xx / timeouts only)
    backoff_start: float  # seconds before retry 1; doubles for each further retry

    def delay(self, retry_index: int) -> float:
        """Wait before retry number `retry_index` (0-based): start, 2 x start, 4 x start ..."""
        return float(self.backoff_start * 2**retry_index)


@dataclass(frozen=True)
class ContentSettings:
    research_models: tuple[str, ...]
    writing_models: tuple[str, ...]
    verify_models: tuple[str, ...]
    temperature: float
    retry: RetryPolicy
    request_timeout: float  # seconds
    url_resolve_timeout: float  # seconds
    english_max_chars: int
    persian_max_chars: int
    english_max_numbers: int  # distinct numbers allowed in the English
    repeat_similarity_threshold: float
    same_topic_facts_in_prompt: int
    flow_retries: int
    # Gemini thinking effort per model name (e.g. {"gemini-3.5-flash": "low"}). Models that
    # are not listed keep their default thinking.
    thinking_levels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    # Lower-case words that reject an English candidate (whole words, case-insensitive).
    ranking_words: tuple[str, ...] = ()
    # Lower-case domains of official sources (subdomains count).
    official_domains: tuple[str, ...] = ()
    # Gemini API version for the SDK (content.yaml `api_version`).
    api_version: str = "v1beta"


@dataclass(frozen=True)
class Category:
    name: str
    topics: tuple[str, ...]


CONTENT_KEYS = (
    "api_version",
    "models",
    "temperature",
    "thinking_levels",
    "retries",
    "timeouts",
    "english_max_chars",
    "persian_max_chars",
    "english_max_numbers",
    "repeat_similarity_threshold",
    "same_topic_facts_in_prompt",
    "flow_retries",
    "ranking_words",
    "official_domains",
)
SECTION_KEYS = {
    "models": ("research", "writing", "verify"),
    "retries": ("per_model", "backoff_start_seconds"),
    "timeouts": ("request_seconds", "url_resolve_seconds"),
}


def _get(node: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in node or node[key] is None:
        raise ContentConfigError(f"Missing required content setting '{where}{key}'")
    return node[key]


def _section(node: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = _get(node, key, "")
    if not isinstance(value, Mapping):
        raise ContentConfigError(f"Content setting '{key}' must be a mapping")
    check_keys(value, SECTION_KEYS[key], f"{key}.", ContentConfigError, "content")
    return value


def _int(node: Mapping[str, Any], key: str, where: str, minimum: int) -> int:
    value = _get(node, key, where)
    # bool is a subclass of int; reject it explicitly so `true` is never read as 1.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContentConfigError(
            f"Content setting '{where}{key}' must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _number(node: Mapping[str, Any], key: str, where: str, low: float, high: float) -> float:
    value = _get(node, key, where)
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise ContentConfigError(
            f"Content setting '{where}{key}' must be a number between {low} and {high}, "
            f"got {value!r}"
        )
    return float(value)


def _positive(node: Mapping[str, Any], key: str, where: str) -> float:
    value = _get(node, key, where)
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ContentConfigError(
            f"Content setting '{where}{key}' must be a positive number, got {value!r}"
        )
    return float(value)


def _models(node: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = _get(node, key, "models.")
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(m, str) and m.strip() for m in value)
    ):
        raise ContentConfigError(
            f"Content setting 'models.{key}' must be a non-empty list of model names"
        )
    if len(set(value)) != len(value):
        raise ContentConfigError(f"Content setting 'models.{key}' lists a model twice")
    return tuple(m.strip() for m in value)


def _thinking_levels(data: Mapping[str, Any]) -> Mapping[str, str]:
    value = _get(data, "thinking_levels", "")
    if not isinstance(value, Mapping) or not all(
        isinstance(model, str) and model.strip() for model in value
    ):
        raise ContentConfigError(
            "Content setting 'thinking_levels' must map model names to a thinking level"
        )
    for model, level in value.items():
        if level not in THINKING_LEVELS:
            raise ContentConfigError(
                f"Content setting 'thinking_levels.{model}' must be one of "
                f"{', '.join(THINKING_LEVELS)}, got {level!r}"
            )
    return MappingProxyType({model.strip(): level for model, level in value.items()})


def _words(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """A non-empty list of single lower-cased words or domains, without spaces or duplicates."""
    value = _get(data, key, "")
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(v, str) and v.strip() and " " not in v.strip() for v in value)
    ):
        raise ContentConfigError(
            f"Content setting '{key}' must be a non-empty list of single words or domains"
        )
    cleaned = tuple(v.strip().lower() for v in value)
    if len(set(cleaned)) != len(cleaned):
        raise ContentConfigError(f"Content setting '{key}' lists an entry twice")
    return cleaned


def _api_version(data: Mapping[str, Any]) -> str:
    value = _get(data, "api_version", "")
    if not isinstance(value, str) or not _API_VERSION.fullmatch(value):
        raise ContentConfigError(
            f"Content setting 'api_version' must look like v1 or v1beta, got {value!r}"
        )
    return value


def parse_content_settings(data: Mapping[str, Any]) -> ContentSettings:
    data = upgrade("content", data, ContentConfigError)
    check_keys(data, CONTENT_KEYS, "", ContentConfigError, "content")
    models = _section(data, "models")
    retries = _section(data, "retries")
    timeouts = _section(data, "timeouts")
    return ContentSettings(
        research_models=_models(models, "research"),
        writing_models=_models(models, "writing"),
        verify_models=_models(models, "verify"),
        temperature=_number(data, "temperature", "", 0.0, 2.0),
        retry=RetryPolicy(
            per_model=_int(retries, "per_model", "retries.", 0),
            backoff_start=_positive(retries, "backoff_start_seconds", "retries."),
        ),
        request_timeout=_positive(timeouts, "request_seconds", "timeouts."),
        url_resolve_timeout=_positive(timeouts, "url_resolve_seconds", "timeouts."),
        english_max_chars=_int(data, "english_max_chars", "", 1),
        persian_max_chars=_int(data, "persian_max_chars", "", 1),
        english_max_numbers=_int(data, "english_max_numbers", "", 0),
        repeat_similarity_threshold=_number(data, "repeat_similarity_threshold", "", 0.0, 1.0),
        same_topic_facts_in_prompt=_int(data, "same_topic_facts_in_prompt", "", 0),
        flow_retries=_int(data, "flow_retries", "", 0),
        thinking_levels=_thinking_levels(data),
        ranking_words=_words(data, "ranking_words"),
        official_domains=_words(data, "official_domains"),
        api_version=_api_version(data),
    )


def load_content_settings(path: Path | str | None = None) -> ContentSettings:
    """Read and validate content.yaml."""
    path = Path(path) if path else DEFAULT_CONTENT
    return parse_content_settings(read_yaml(path, "Content settings", ContentConfigError))


def parse_topics(data: Mapping[str, Any]) -> tuple[Category, ...]:
    data = upgrade("topics", data, ContentConfigError)
    if not data:
        raise ContentConfigError("Topics must contain at least one category")
    categories = []
    for name, topics in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ContentConfigError(f"Topic category name must be text, got {name!r}")
        if (
            not isinstance(topics, list)
            or not topics
            or not all(isinstance(t, str) and t.strip() for t in topics)
        ):
            raise ContentConfigError(
                f"Topic category '{name}' must be a non-empty list of topic texts"
            )
        cleaned = tuple(t.strip() for t in topics)
        if len(set(cleaned)) != len(cleaned):
            raise ContentConfigError(f"Topic category '{name}' lists a topic twice")
        categories.append(Category(name=name.strip(), topics=cleaned))
    return tuple(categories)


def load_topics(path: Path | str | None = None) -> tuple[Category, ...]:
    """Read and validate topics.yaml: category name -> list of topics (order is kept)."""
    path = Path(path) if path else DEFAULT_TOPICS
    return parse_topics(read_yaml(path, "Topics", ContentConfigError))
