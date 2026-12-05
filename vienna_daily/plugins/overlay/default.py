"""The built-in overlay template: the brand's text layer (vienna_daily.overlay.render, styled
by config/brand.yaml). This module only adapts it to the plugin interface."""

from __future__ import annotations

from typing import ClassVar

from PIL import Image
from pydantic import BaseModel

from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.overlay.brand import load_brand
from vienna_daily.overlay.render import OverlaySpec, render_overlay
from vienna_daily.plugins.protocols import OVERLAY_TEMPLATE_INTERFACE, NoSettings


class DefaultOverlay:
    name: ClassVar[str] = "default"
    interface_version: ClassVar[int] = OVERLAY_TEMPLATE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = NoSettings

    def __init__(self, settings: BaseModel) -> None:
        self._brand = load_brand()

    @property
    def canvas_size(self) -> tuple[int, int]:
        return self._brand.canvas_width, self._brand.canvas_height

    def render(self, text: OverlayText) -> Image.Image:
        spec = OverlaySpec(
            english=text.english, persian=text.persian, title=text.title, source=text.source
        )
        return render_overlay(spec, self._brand)
