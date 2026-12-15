"""The Protocol of each plugin kind, its interface version, and what core hands a plugin.

Every plugin class has three class attributes:
- `name`: the key it is registered under in config/plugins.yaml;
- `interface_version`: the version of its kind's Protocol it was written for;
- `settings_model`: a pydantic model of its own settings (the entry's `settings` mapping).

Core builds a plugin as `cls(settings)` or `cls(settings, context)` (fact sources):
`settings` is a validated `settings_model` instance; `context` is what core gives that kind.
Building a plugin must have no side effects (no API call, no file written). Methods take and
return contract models (ADR 0004). A breaking change to a Protocol bumps its interface version,
and every plugin of that kind is updated in the same PR.

Plugin settings never hold credentials (the registry refuses credential-like names): a
publisher names the credentials it needs in `credential_names`, and core reads them from .env
or the Windows Credential Manager (core/credentials.py) only for a real publish.

The Renderer Protocol comes with Stage 7, when there is rendering to plug in; the render
profiles it will follow are config/render.yaml (vienna_daily/edit/profiles.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from PIL import Image
from pydantic import BaseModel

from vienna_daily.contracts.fact import FactFile
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.config import Config
from vienna_daily.core.credentials import Credentials

if TYPE_CHECKING:  # content imports the plugins: only the type, to avoid an import cycle
    from vienna_daily.content.store import FactStore

FACT_SOURCE_INTERFACE = 1
OVERLAY_TEMPLATE_INTERFACE = 1
PUBLISHER_INTERFACE = 1


class UploadMayExistError(Exception):
    """Raised by a publisher when it failed AFTER the platform may have taken the whole video
    (e.g. the link dropped on the last chunk). Core records the attempt as needs_review, not
    failed, so nothing is uploaded again until a person checks the platform."""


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


@runtime_checkable
class Publisher(Protocol):
    """Uploads one rendered video to one platform through its official API. Core calls it only
    for a real publish (dry_run false AND the real_publish flag on), never twice for the
    same duplicate key once it succeeded, and passes exactly the credentials it declared."""

    name: ClassVar[str]
    interface_version: ClassVar[int]
    settings_model: ClassVar[type[BaseModel]]
    credential_names: ClassVar[tuple[str, ...]]  # e.g. ("YOUTUBE_REFRESH_TOKEN",)

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt: ...
