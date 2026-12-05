"""vienna_daily.plugins.registry: loading config/plugins.yaml, failing fast (docs/adr/0005)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.content.store import FactStore
from vienna_daily.contracts import FactFile
from vienna_daily.core import Config
from vienna_daily.plugins.protocols import FactSourceContext
from vienna_daily.plugins.registry import (
    DEFAULT_PLUGINS,
    PluginError,
    Registry,
    load_plugins,
    parse_plugins,
)

DUMMIES = ("vienna_daily.plugins.", "plugin_dummies.")
GOOD = "plugin_dummies.good"


def entry(target: str, enabled: bool | None = True, **settings: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"module": target, "settings": settings}
    if enabled is not None:
        data["enabled"] = enabled
    return data


def plugins(**sections: Any) -> dict[str, Any]:
    """A valid plugins.yaml (an enabled dummy of each kind, both active) with `sections`
    merged in: a mapping adds to the default one, anything else replaces it."""
    data: dict[str, Any] = {
        "config_version": 1,
        "active": {"fact_source": "dummy", "overlay_template": "dummy"},
        "fact_sources": {"dummy": entry(f"{GOOD}:DummyFactSource")},
        "overlay_templates": {"dummy": entry(f"{GOOD}:DummyOverlay")},
    }
    for key, value in sections.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) and key in data else value
    return data


@pytest.fixture
def store(tmp_path: Path) -> Iterator[FactStore]:
    with FactStore(tmp_path / "content.db", 0.6) as fact_store:
        yield fact_store


def context(tmp_path: Path, store: FactStore) -> FactSourceContext:
    config = Config(
        project_root=tmp_path,
        data_dir=tmp_path,
        work_dir=tmp_path,
        store_dir=tmp_path,
        output_dir=tmp_path,
        timezone="Europe/Vienna",
    )
    return FactSourceContext(config, store, clock=lambda: datetime(2026, 12, 5, 12))


def test_the_project_plugins_yaml_loads() -> None:
    registry = load_plugins()
    assert registry.enabled("fact_sources") == ("gemini_daily",)
    assert registry.enabled("overlay_templates") == ("default",)
    assert dict(registry.active) == {"fact_source": "gemini_daily", "overlay_template": "default"}
    assert registry.overlay_template().canvas_size == (1080, 1920)


def test_a_dummy_registers_through_a_test_plugins_yaml(tmp_path: Path, store: FactStore) -> None:
    """A new plugin = a new module + a config entry; no core code changes."""
    path = tmp_path / "plugins.yaml"
    path.write_text(
        yaml.safe_dump(
            plugins(
                active={"fact_source": "dummy", "overlay_template": "dummy"},
                fact_sources={"dummy": entry(f"{GOOD}:DummyFactSource", topic="trams")},
                overlay_templates={"dummy": entry(f"{GOOD}:DummyOverlay")},
            )
        ),
        encoding="utf-8",
    )
    registry = load_plugins(path, allowed=DUMMIES)
    fact = registry.fact_source(context(tmp_path, store)).make(date(2026, 12, 5))
    assert isinstance(fact, FactFile) and fact.topic == "trams"
    assert registry.overlay_template().render is not None


def test_disabled_and_missing_enabled_entries_are_never_imported(
    tmp_path: Path, store: FactStore
) -> None:
    registry = parse_plugins(
        plugins(
            fact_sources={
                "off": entry("vienna_daily.plugins.nowhere:Missing", enabled=False),
                "unset": entry("vienna_daily.plugins.nowhere:Missing", enabled=None),
            }
        ),
        allowed=DUMMIES,
    )
    assert registry.enabled("fact_sources") == ("dummy",)
    assert "vienna_daily.plugins.nowhere" not in sys.modules
    with pytest.raises(PluginError, match="No enabled fact_sources plugin named 'off'"):
        registry.fact_source(context(tmp_path, store), "off")


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("os.path:join", "is not under"),
        ("vienna_daily.plugins.nowhere:X", "cannot be imported"),
        ("plugin_dummies.good:Nope", "has no 'Nope'"),
        ("plugin_dummies.bad:NOT_A_CLASS", "is not a class"),
        ("plugin_dummies.good:DummyOverlay", "the class's name is 'dummy', not 'x'"),
        ("plugin_dummies.bad:OldInterface", "supports interface 0, this code needs 1: update"),
        ("plugin_dummies.bad:NoModel", "settings_model must be a pydantic model"),
        ("plugin_dummies.bad:MissingRecheck", "missing recheck"),
        ("no colon", "'package.module:Class'"),
    ],
)
def test_bad_plugins_are_refused_at_load(target: str, message: str) -> None:
    name = target.partition(":")[2].lower() if target.startswith("plugin_dummies.bad") else "x"
    name = {"oldinterface": "old", "nomodel": "nomodel", "missingrecheck": "missing"}.get(name, "x")
    with pytest.raises(PluginError, match=message):
        parse_plugins(plugins(fact_sources={name: entry(target)}), allowed=DUMMIES)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        (
            {"fact_sources": {"dummy": entry(f"{GOOD}:DummyFactSource", colour="red")}},
            "invalid settings",
        ),
        (
            {"fact_sources": {"dummy": {**entry(f"{GOOD}:DummyFactSource"), "typo": 1}}},
            "'fact_sources.dummy.typo'",
        ),
        (
            {"fact_sources": {"dummy": {**entry(f"{GOOD}:DummyFactSource"), "enabled": "yes"}}},
            "true or false",
        ),
        (
            {"fact_sources": {"dummy": {**entry(f"{GOOD}:DummyFactSource"), "settings": [1]}}},
            "'settings' must be a mapping",
        ),
        ({"fact_sources": {"Bad-Name": entry(f"{GOOD}:DummyFactSource")}}, "lower-case"),
        ({"fact_sources": {"dummy": "text"}}, "must be a mapping"),
        ({"fact_sources": ["dummy"]}, "must map plugin names"),
        ({"publishers": {}}, "Unknown plugin setting 'publishers'"),
        ({"active": {"fact_source": "nope"}}, "not an enabled fact_sources plugin"),
        ({"active": {"renderer": "x"}}, "'active.renderer'"),
        ({"active": ["dummy"]}, "'active' must map"),
    ],
)
def test_bad_plugins_yaml_is_refused(section: dict[str, Any], message: str) -> None:
    with pytest.raises(PluginError, match=message):
        parse_plugins(plugins(**section), allowed=DUMMIES)


def test_a_newer_plugins_yaml_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PluginError, match="config_version 2"):
        parse_plugins({"config_version": 2})
    path = tmp_path / "plugins.yaml"
    path.write_text("[not, a, mapping]", encoding="utf-8")
    with pytest.raises(PluginError, match="mapping at the top level"):
        load_plugins(path)


def test_a_plugin_instance_must_satisfy_its_protocol(tmp_path: Path, store: FactStore) -> None:
    registry = parse_plugins(
        plugins(fact_sources={"liar": entry("plugin_dummies.bad:NotAFactSource")}), allowed=DUMMIES
    )
    with pytest.raises(PluginError, match="is not a FactSource"):
        registry.fact_source(context(tmp_path, store), "liar")


def test_an_overlay_instance_must_satisfy_its_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = parse_plugins(
        plugins(overlay_templates={"dummy": entry(f"{GOOD}:DummyOverlay")}), allowed=DUMMIES
    )
    monkeypatch.setattr("plugin_dummies.good.DummyOverlay.render", None)
    with pytest.raises(PluginError, match="is not an OverlayTemplate"):
        registry.overlay_template("dummy")


def test_registry_type() -> None:
    assert isinstance(load_plugins(DEFAULT_PLUGINS), Registry)


def test_every_kind_needs_an_active_plugin() -> None:
    """Checked at load, not when the kind is first used (that may be after API calls)."""
    data = plugins()
    del data["active"]["overlay_template"]
    with pytest.raises(PluginError, match="names no plugin for overlay_template"):
        parse_plugins(data, allowed=DUMMIES)


def test_any_error_while_a_plugin_module_loads_is_a_plugin_error() -> None:
    with pytest.raises(PluginError, match="cannot be imported: ValueError: broken at import"):
        parse_plugins(
            plugins(fact_sources={"x": entry("plugin_dummies.raises:X")}), allowed=DUMMIES
        )
