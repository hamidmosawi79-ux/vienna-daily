"""Conformance of every fact source plugin (docs/adr/0005). A new plugin listed in
config/plugins.yaml is tested here automatically; no new test needs writing."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from conformance import load_class, registered

from vienna_daily.content.gemini import GeminiClient
from vienna_daily.content.store import FactStore
from vienna_daily.contracts import FactFile
from vienna_daily.core import Config
from vienna_daily.plugins.protocols import FACT_SOURCE_INTERFACE, FactSource, FactSourceContext

PLUGINS = registered("fact_sources", "plugin_dummies.good:DummyFactSource")


@pytest.fixture
def context(tmp_path: Path) -> Iterator[FactSourceContext]:
    config = Config(
        project_root=tmp_path,
        data_dir=tmp_path,
        work_dir=tmp_path,
        store_dir=tmp_path,
        output_dir=tmp_path,
        timezone="Europe/Vienna",
    )
    with FactStore(tmp_path / "content.db", 0.6) as store:
        yield FactSourceContext(config, store, lambda: datetime(2026, 12, 5, 12))


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
def test_the_class_declares_its_interface(name: str, target: str, settings: dict[str, Any]) -> None:
    cls = load_class(target)
    assert cls.name == name
    assert cls.interface_version == FACT_SOURCE_INTERFACE
    cls.settings_model.model_validate(settings)  # the configured settings are valid
    assert callable(cls.make) and callable(cls.recheck)


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
def test_core_can_build_it_without_side_effects(
    name: str, target: str, settings: dict[str, Any], context: FactSourceContext
) -> None:
    """Building a fact source must not call an API or touch files: core builds one for every
    review, also when nothing new is made."""
    cls = load_class(target)
    plugin = cls(cls.settings_model.model_validate(settings), context)
    assert isinstance(plugin, FactSource)
    assert sorted(p.name for p in context.config.project_root.iterdir()) == ["content.db"]


def test_the_dummy_makes_a_valid_fact(context: FactSourceContext) -> None:
    cls = load_class("plugin_dummies.good:DummyFactSource")
    plugin = cls(cls.settings_model.model_validate({}), context)
    fact = plugin.make(date(2026, 12, 5))
    assert isinstance(fact, FactFile) and fact.date == "2026-12-05"
    assert plugin.recheck(fact) == fact


def test_gemini_daily_builds_its_maker_once_and_delegates(
    context: FactSourceContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The built-in plugin only adapts DailyFactMaker: make and recheck go straight to it."""
    from vienna_daily.plugins.fact_source import gemini_daily

    built: list[object] = []

    class FakeMaker:
        def __init__(self, *args: object, **kwargs: object) -> None:
            built.append(self)

        def recheck(self, fact: FactFile) -> FactFile:
            return fact.model_copy(update={"topic": "rechecked"})

    monkeypatch.setattr(gemini_daily, "DailyFactMaker", FakeMaker)
    monkeypatch.setattr(GeminiClient, "from_config", lambda *a: None)
    cls = gemini_daily.GeminiDailyFactSource
    plugin = cls(cls.settings_model.model_validate({}), context)
    assert built == []  # nothing built until it is needed
    dummy = load_class("plugin_dummies.good:DummyFactSource")
    fact = dummy(dummy.settings_model.model_validate({}), context).make(date(2026, 12, 5))
    assert plugin.recheck(fact).topic == "rechecked"
    assert plugin.recheck(fact).topic == "rechecked"
    assert len(built) == 1
