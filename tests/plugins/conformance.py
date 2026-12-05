"""Shared helpers of the per-kind conformance tests: every plugin in the project's
config/plugins.yaml (enabled or not) plus the test dummy, built the way core builds it."""

from __future__ import annotations

import importlib
from typing import Any

import yaml

from vienna_daily.plugins.registry import DEFAULT_PLUGINS


def registered(section: str, dummy: str) -> list[tuple[str, str, dict[str, Any]]]:
    """(name, "module:Class", settings) of every entry in `section`, then the dummy."""
    data = yaml.safe_load(DEFAULT_PLUGINS.read_text(encoding="utf-8"))
    entries = [
        (name, entry["module"], dict(entry.get("settings") or {}))
        for name, entry in (data.get(section) or {}).items()
    ]
    return [*entries, ("dummy", dummy, {})]


def load_class(target: str) -> Any:
    module, _, attribute = target.partition(":")
    return getattr(importlib.import_module(module), attribute)
