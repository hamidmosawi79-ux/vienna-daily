"""Conformance of every overlay template plugin (docs/adr/0005). A new plugin listed in
config/plugins.yaml is tested here automatically; no new test needs writing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from conformance import load_class, registered

from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.plugins.protocols import OVERLAY_TEMPLATE_INTERFACE, OverlayTemplate

PLUGINS = registered("overlay_templates", "plugin_dummies.good:DummyOverlay")
_SAMPLES = yaml.safe_load(
    (Path(__file__).parent.parent / "overlay_samples.yaml").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
def test_the_class_declares_its_interface(name: str, target: str, settings: dict[str, Any]) -> None:
    cls = load_class(target)
    assert cls.name == name
    assert cls.interface_version == OVERLAY_TEMPLATE_INTERFACE
    cls.settings_model.model_validate(settings)


@pytest.mark.parametrize(("name", "target", "settings"), PLUGINS, ids=[p[0] for p in PLUGINS])
@pytest.mark.parametrize("sample", sorted(_SAMPLES))
def test_it_draws_a_transparent_layer_of_its_canvas_size(
    name: str, target: str, settings: dict[str, Any], sample: str
) -> None:
    cls = load_class(target)
    plugin = cls(cls.settings_model.model_validate(settings))
    assert isinstance(plugin, OverlayTemplate)
    text = OverlayText.model_validate(_SAMPLES[sample])
    image = plugin.render(text)
    assert image.mode == "RGBA" and image.size == plugin.canvas_size
