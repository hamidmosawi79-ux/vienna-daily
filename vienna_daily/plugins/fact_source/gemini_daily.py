"""The built-in fact source: the grounded, verified bilingual Daily Fact made with Gemini
(vienna_daily.content.daily_fact.DailyFactMaker). This module only adapts it to the plugin
interface; the flow, its gates and its settings (config/content.yaml) stay where they are."""

from __future__ import annotations

from datetime import date
from typing import ClassVar

from pydantic import BaseModel

from vienna_daily.content.daily_fact import DailyFactMaker
from vienna_daily.content.gemini import GeminiClient
from vienna_daily.content.settings import load_content_settings, load_topics
from vienna_daily.contracts import FactFile, validate
from vienna_daily.overlay.brand import load_brand
from vienna_daily.plugins.protocols import FACT_SOURCE_INTERFACE, FactSourceContext, NoSettings


class GeminiDailyFactSource:
    name: ClassVar[str] = "gemini_daily"
    interface_version: ClassVar[int] = FACT_SOURCE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = NoSettings

    def __init__(self, settings: BaseModel, context: FactSourceContext) -> None:
        self._context = context
        self._maker: DailyFactMaker | None = None

    def _get_maker(self) -> DailyFactMaker:
        """Built on first use, so a review that needs no new content makes no Gemini client."""
        if self._maker is None:
            content = load_content_settings()
            self._maker = DailyFactMaker(
                GeminiClient.from_config(self._context.config, content),
                self._context.store,
                content,
                load_topics(),
                load_brand(),
                clock=self._context.clock,
            )
        return self._maker

    def make(self, day: date) -> FactFile:
        fact = self._get_maker().make(day)
        return validate(FactFile, fact.to_dict(), f"new fact {fact.date}")

    def recheck(self, fact: FactFile) -> FactFile:
        return self._get_maker().recheck(fact)
