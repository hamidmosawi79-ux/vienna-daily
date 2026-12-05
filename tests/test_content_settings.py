"""Tests for vienna_daily.content.settings (content.yaml + topics.yaml loaders)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.content.settings import (
    DEFAULT_CONTENT,
    ContentConfigError,
    RetryPolicy,
    load_content_settings,
    load_topics,
    parse_content_settings,
    parse_topics,
)

EXPECTED_CATEGORIES = [
    "transport",
    "food & cafés",
    "history & buildings",
    "nature & parks",
    "culture & music",
    "everyday rules & tips",
    "sport & leisure",
    "surprising numbers",
]


def _raw() -> dict[str, Any]:
    data = yaml.safe_load(DEFAULT_CONTENT.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_project_content_settings() -> None:
    settings = load_content_settings()
    assert settings.research_models == ("gemini-3.5-flash", "gemini-2.5-flash")
    assert settings.writing_models == ("gemini-3.5-flash", "gemini-2.5-flash")
    assert settings.temperature == 0.4
    assert settings.retry == RetryPolicy(per_model=3, backoff_start=5.0)
    assert settings.english_max_chars == 180
    assert settings.persian_max_chars == 200
    assert settings.repeat_similarity_threshold == 0.6
    assert settings.flow_retries == 3
    assert dict(settings.thinking_levels) == {"gemini-3.5-flash": "low"}
    assert settings.verify_models == ("gemini-2.5-flash", "gemini-3.5-flash")
    assert settings.verify_models[0] not in settings.writing_models[:1]  # independent
    assert {"largest", "biggest", "first", "best"} <= set(settings.ranking_words)
    assert not {"most", "least"} & set(settings.ranking_words)  # normal tips use them
    assert "only" not in settings.ranking_words  # "only on Sundays" is a normal tip
    assert settings.english_max_numbers == 2
    assert {"wienerlinien.at", "wien.gv.at", "statistik.at", "wien.info"} <= set(
        settings.official_domains
    )


def test_project_topics_are_8_by_5() -> None:
    categories = load_topics()
    assert [c.name for c in categories] == EXPECTED_CATEGORIES
    assert all(len(c.topics) == 5 for c in categories)


def test_backoff_doubles() -> None:
    policy = RetryPolicy(per_model=3, backoff_start=5.0)
    assert [policy.delay(i) for i in range(3)] == [5.0, 10.0, 20.0]


def _set(data: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(data)
    node = data
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    if value is _DELETE:
        del node[last]
    else:
        node[last] = value
    return data


_DELETE = object()


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("models", ["x"], "must be a mapping"),
        ("models.research", [], "non-empty list"),
        ("models.research", "gemini", "non-empty list"),
        ("models.writing", ["a", " "], "non-empty list"),
        ("models.writing", ["a", "a"], "twice"),
        ("temperature", 3, "between 0.0 and 2.0"),
        ("temperature", True, "between"),
        ("retries.per_model", -1, "integer >= 0"),
        ("retries.per_model", 1.5, "integer"),
        ("retries.backoff_start_seconds", 0, "positive"),
        ("timeouts.request_seconds", "fast", "positive"),
        ("english_max_chars", 0, "integer >= 1"),
        ("english_max_numbers", -1, "integer >= 0"),
        ("repeat_similarity_threshold", 1.5, "between 0.0 and 1.0"),
        ("flow_retries", _DELETE, "Missing required content setting 'flow_retries'"),
        ("timeouts.url_resolve_seconds", _DELETE, "timeouts.url_resolve_seconds"),
        ("thinking_levels", ["low"], "must map model names"),
        ("thinking_levels", {" ": "low"}, "must map model names"),
        ("thinking_levels", {"gemini-x": "max"}, "must be one of minimal, low"),
        ("thinking_levels", _DELETE, "'thinking_levels'"),
        ("ranking_words", [], "non-empty list of single words"),
        ("ranking_words", ["two words"], "non-empty list of single words"),
        ("ranking_words", ["Largest", "largest"], "lists an entry twice"),
        ("official_domains", "wien.gv.at", "non-empty list"),
        ("official_domains", _DELETE, "'official_domains'"),
        ("api_version", "1beta", "must look like v1 or v1beta"),
        ("api_version", "v1 beta", "must look like v1 or v1beta"),
        ("api_version", 1, "must look like v1 or v1beta"),
        ("api_version", _DELETE, "'api_version'"),
    ],
)
def test_invalid_content_settings(dotted: str, value: Any, message: str) -> None:
    with pytest.raises(ContentConfigError, match=message):
        parse_content_settings(_set(_raw(), dotted, value))


def test_the_api_version_comes_from_content_yaml() -> None:
    assert parse_content_settings(_raw()).api_version == "v1beta"
    assert parse_content_settings(_set(_raw(), "api_version", "v1alpha2")).api_version == (
        "v1alpha2"
    )


def test_a_version_1_content_yaml_reads_as_v1beta() -> None:
    """content.yaml version 1 had no api_version: the code always used v1beta."""
    data = {**_raw(), "config_version": 1}
    del data["api_version"]
    assert parse_content_settings(data).api_version == "v1beta"
    with pytest.raises(ContentConfigError, match="'api_version'"):  # v2 must set it
        parse_content_settings({**data, "config_version": 2})


def test_empty_thinking_levels_allowed() -> None:
    settings = parse_content_settings(_set(_raw(), "thinking_levels", {}))
    assert dict(settings.thinking_levels) == {}


def test_content_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ContentConfigError, match="not found"):
        load_content_settings(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [unclosed\n", encoding="utf-8")
    with pytest.raises(ContentConfigError, match="Invalid YAML"):
        load_content_settings(bad)
    bad.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ContentConfigError, match="mapping at the top level"):
        load_content_settings(bad)


def test_topics_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "topics.yaml"
    path.write_text("a:\n  - one\n  - ' two '\nb:\n  - three\n", encoding="utf-8")
    categories = load_topics(path)
    assert [(c.name, c.topics) for c in categories] == [("a", ("one", "two")), ("b", ("three",))]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "at least one category"),
        ({"a": []}, "non-empty list"),
        ({"a": "topic"}, "non-empty list"),
        ({"a": ["x", ""]}, "non-empty list"),
        ({"a": ["x", "x"]}, "twice"),
        ({1: ["x"]}, "must be text"),
    ],
)
def test_invalid_topics(data: dict[Any, Any], message: str) -> None:
    with pytest.raises(ContentConfigError, match=message):
        parse_topics(data)
