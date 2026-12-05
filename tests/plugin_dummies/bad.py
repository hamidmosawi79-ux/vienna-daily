"""Plugins the loader must refuse."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel

from vienna_daily.plugins.protocols import NoSettings


class OldInterface:
    name: ClassVar[str] = "old"
    interface_version: ClassVar[int] = 0
    settings_model: ClassVar[type[BaseModel]] = NoSettings


class MissingRecheck:
    name: ClassVar[str] = "missing"
    interface_version: ClassVar[int] = 1
    settings_model: ClassVar[type[BaseModel]] = NoSettings

    def make(self) -> None: ...


class NoModel:
    name: ClassVar[str] = "nomodel"
    interface_version: ClassVar[int] = 1
    settings_model: ClassVar[object] = dict


class NotAFactSource:
    """Passes the class checks, but an instance lacks `recheck` (it is removed per instance)."""

    name: ClassVar[str] = "liar"
    interface_version: ClassVar[int] = 1
    settings_model: ClassVar[type[BaseModel]] = NoSettings

    def __init__(self, settings: BaseModel, context: object) -> None:
        pass

    def make(self) -> None: ...

    recheck = None


NOT_A_CLASS = "just a string"
