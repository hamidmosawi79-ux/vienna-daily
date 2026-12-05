"""Conformance of every publisher plugin (docs/adr/0005). A new publisher listed in
config/plugins.yaml is tested here automatically; no new test needs writing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conformance import load_class, registered

from vienna_daily.plugins.protocols import PUBLISHER_INTERFACE, Publisher
from vienna_daily.plugins.registry import CREDENTIAL_WORDS

PLUGINS = registered("publishers", "plugin_dummies.good:DummyPublisher")


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
def test_the_class_declares_its_interface(name: str, target: str, settings: dict[str, Any]) -> None:
    cls = load_class(target)
    assert cls.name == name
    assert cls.interface_version == PUBLISHER_INTERFACE
    cls.settings_model.model_validate(settings)
    assert isinstance(cls.credential_names, tuple)
    assert all(isinstance(n, str) and n.isupper() for n in cls.credential_names)
    # Credentials are declared by name only; none may be a setting.
    assert not [f for f in cls.settings_model.model_fields if CREDENTIAL_WORDS.search(f)]


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
def test_core_can_build_it_without_side_effects(
    name: str,
    target: str,
    settings: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cls = load_class(target)
    plugin = cls(cls.settings_model.model_validate(settings))
    assert isinstance(plugin, Publisher)
    assert list(tmp_path.iterdir()) == []
