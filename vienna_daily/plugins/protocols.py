"""The Protocol of each plugin kind, its interface version, and what core hands a plugin.

Every plugin class has three class attributes:
- `name`: the key it is registered under in config/plugins.yaml;
- `interface_version`: the version of its kind's Protocol it was written for;
- `settings_model`: a pydantic model of its own settings (the entry's `settings` mapping).

Core builds a plugin as `cls(settings, context)`: `settings` is a validated `settings_model`
instance; `context` is what core gives that kind (config, clock, store). Methods take and
return contract models (ADR 0004). A breaking change to a Protocol bumps its interface version,
and every plugin of that kind is updated in the same PR.

Renderer and Publisher follow with their contracts (render profiles, publish jobs) in item 2b.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from PIL import Image
from pydantic import BaseModel

from vienna_daily.contracts.fact import FactFile
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.core.config import Config

if TYPE_CHECKING:  # content imports the plugins: only the type, to avoid an import cycle
    from vienna_daily.content.store import FactStore

FACT_SOURCE_INTERFACE = 1
OVERLAY_TEMPLATE_INTERFACE = 1


class NoSettings(BaseModel):
    """Settings model of a plugin that has none: only an empty mapping validates."""

    model_config = {"extra": "forbid", "frozen": True}


@dataclass(frozen=True)
class FactSourceContext:
    """What core gives a fact source: the loaded config (secrets only through it), the open
    fact store (repeat checks, earlier facts), and the clock (timestamps)."""

    config: Config
    store: FactStore
    clock: Callable[[], datetime]


@runtime_checkable
class FactSource(Protocol):
    """Makes the Daily Fact draft for one date, and re-checks a changed fact before it is
    approved again (docs/adr/0004)."""

    name: ClassVar[str]
    interface_version: ClassVar[int]
    settings_model: ClassVar[type[BaseModel]]

    def make(self, day: date) -> FactFile: ...

    def recheck(self, fact: FactFile) -> FactFile: ...


@runtime_checkable
class OverlayTemplate(Protocol):
    """Draws the fact's text layer: a transparent RGBA image of `canvas_size`."""

    name: ClassVar[str]
    interface_version: ClassVar[int]
    settings_model: ClassVar[type[BaseModel]]

    @property
    def canvas_size(self) -> tuple[int, int]: ...

    def render(self, text: OverlayText) -> Image.Image: ...
