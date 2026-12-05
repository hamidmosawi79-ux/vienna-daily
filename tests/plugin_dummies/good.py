"""A working dummy of each plugin kind."""

from __future__ import annotations

from datetime import date
from typing import ClassVar

from PIL import Image
from pydantic import BaseModel, ConfigDict

from vienna_daily.contracts import FactFile, validate
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.plugins.protocols import (
    FACT_SOURCE_INTERFACE,
    OVERLAY_TEMPLATE_INTERFACE,
    FactSourceContext,
)


class DummySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    topic: str = "dummy topic"


class DummyFactSource:
    name: ClassVar[str] = "dummy"
    interface_version: ClassVar[int] = FACT_SOURCE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = DummySettings

    def __init__(self, settings: BaseModel, context: FactSourceContext) -> None:
        assert isinstance(settings, DummySettings)
        self.settings = settings
        self.context = context

    def make(self, day: date) -> FactFile:
        now = self.context.clock().isoformat(timespec="seconds")
        return validate(
            FactFile,
            {
                "date": day.isoformat(),
                "category": "dummy",
                "topic": self.settings.topic,
                "english": "Vienna has a dummy fact.",
                "persian": "dummy",
                "research_answer": "dummy",
                "sources": [
                    {"title": "wien.gv.at", "url": "https://www.wien.gv.at/", "resolved": True}
                ],
                "screen_source": "wien.gv.at",
                "verification": {
                    "verdict": "SUPPORTED",
                    "answer": "SUPPORTED",
                    "sources": [],
                    "official_source": False,
                },
                "models": {},
                "token_usage": {},
                "created_at": now,
                "status": "draft",
            },
            "dummy fact",
        )

    def recheck(self, fact: FactFile) -> FactFile:
        return fact


class DummyOverlay:
    name: ClassVar[str] = "dummy"
    interface_version: ClassVar[int] = OVERLAY_TEMPLATE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = DummySettings

    def __init__(self, settings: BaseModel) -> None:
        self.settings = settings

    @property
    def canvas_size(self) -> tuple[int, int]:
        return (64, 32)

    def render(self, text: OverlayText) -> Image.Image:
        return Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))
