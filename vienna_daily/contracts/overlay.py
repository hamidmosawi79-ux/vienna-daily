"""Contract of the text an overlay template draws (docs/adr/0004, 0005).

OverlayText crosses the plugin boundary: core builds it from a fact, and every overlay
template plugin takes it. It lives in memory only, so it carries no schema_version in the
data; its JSON Schema snapshot still guards its shape.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from vienna_daily.contracts.base import Contract


class OverlayText(Contract):
    CONTRACT: ClassVar[str] = "overlay_text"
    VERSION: ClassVar[int] = 1

    english: str = Field(min_length=1)
    persian: str = Field(min_length=1)
    title: str | None = None
    source: str | None = None  # the full line, e.g. "Source: wien.gv.at"
