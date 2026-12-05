"""Load config/plugins.yaml into a Registry, once at start-up, failing fast (docs/adr/0005).

    registry = load_plugins()
    source = registry.fact_source(FactSourceContext(config, store, clock))

For every ENABLED entry the loader checks, before anything runs:
- the module is under an allowed package (vienna_daily.plugins.) and imports;
- the named attribute is a class with `name` equal to its key, `interface_version` and
  `settings_model`, and every member of its kind's Protocol;
- the interface version is the one this code needs;
- the entry's `settings` validate against the plugin's `settings_model`;
- no setting (in plugins.yaml or in the settings model) looks like a credential: credentials
  come only from .env or the Windows Credential Manager (core/credentials.py).
Disabled entries are checked for shape only and never imported. New entries default to
`enabled: false`. `active` names the plugin the pipeline uses for each kind that has one
(fact source, overlay template); it must be enabled. Publishers are chosen per job by name.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ValidationError

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade
from vienna_daily.plugins.protocols import (
    FACT_SOURCE_INTERFACE,
    OVERLAY_TEMPLATE_INTERFACE,
    PUBLISHER_INTERFACE,
    FactSource,
    FactSourceContext,
    OverlayTemplate,
    Publisher,
)

DEFAULT_PLUGINS = PROJECT_ROOT / "config" / "plugins.yaml"
ALLOWED_PACKAGES = ("vienna_daily.plugins.",)
ENTRY_KEYS = ("module", "enabled", "settings")
# Setting names that suggest a credential; such settings are refused (see the docstring).
# A heuristic on names only: a credential under a harmless name is not detected, so the rule
# is also stated in docs/EXTENDING.md and checked in review.
CREDENTIAL_WORDS = re.compile(
    r"token|secret|passw|api_?key|access_?key|credential|private_?key|bearer|cookie|"
    r"(^|_)auth(_|$)",
    re.IGNORECASE,
)
_TARGET = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


class PluginError(Exception):
    """plugins.yaml or a plugin it names is invalid; nothing ran."""


@dataclass(frozen=True)
class Kind:
    section: str  # key in plugins.yaml, e.g. "fact_sources"
    active_key: str | None  # key under `active`, e.g. "fact_source"; None: chosen per job
    interface: int
    members: tuple[str, ...]  # what a plugin class must have besides the three class attributes


KINDS: Mapping[str, Kind] = MappingProxyType(
    {
        "fact_sources": Kind(
            "fact_sources", "fact_source", FACT_SOURCE_INTERFACE, ("make", "recheck")
        ),
        "overlay_templates": Kind(
            "overlay_templates",
            "overlay_template",
            OVERLAY_TEMPLATE_INTERFACE,
            ("canvas_size", "render"),
        ),
        "publishers": Kind(
            "publishers", None, PUBLISHER_INTERFACE, ("credential_names", "publish")
        ),
    }
)


@dataclass(frozen=True)
class Entry:
    kind: str
    name: str
    module: str  # "package.module:Attribute"
    enabled: bool
    cls: Callable[..., Any] | None = None  # loaded plugin class (enabled entries only)
    settings: BaseModel | None = None  # validated settings (enabled entries only)


@dataclass(frozen=True)
class Registry:
    entries: Mapping[str, Mapping[str, Entry]]  # kind -> name -> entry
    active: Mapping[str, str] = field(default_factory=dict)  # active_key -> plugin name

    def enabled(self, kind: str) -> tuple[str, ...]:
        return tuple(name for name, entry in self.entries[kind].items() if entry.enabled)

    def _entry(self, kind: str, name: str | None) -> tuple[Entry, Callable[..., Any]]:
        active_key = KINDS[kind].active_key
        chosen = name or (self.active.get(active_key) if active_key else None)
        entry = self.entries[kind].get(chosen or "")
        if entry is None or not entry.enabled or entry.cls is None:
            raise PluginError(f"No enabled {kind} plugin named {chosen!r} in plugins.yaml")
        return entry, entry.cls

    def fact_source(self, context: FactSourceContext, name: str | None = None) -> FactSource:
        entry, cls = self._entry("fact_sources", name)
        plugin = cls(entry.settings, context)
        if not (isinstance(plugin, FactSource) and _complete(plugin, "fact_sources")):
            raise PluginError(f"fact_sources plugin {entry.name!r} is not a FactSource")
        return plugin

    def overlay_template(self, name: str | None = None) -> OverlayTemplate:
        entry, cls = self._entry("overlay_templates", name)
        plugin = cls(entry.settings)
        if not (isinstance(plugin, OverlayTemplate) and _complete(plugin, "overlay_templates")):
            raise PluginError(f"overlay_templates plugin {entry.name!r} is not an OverlayTemplate")
        return plugin

    def publisher(self, name: str) -> Publisher:
        entry, cls = self._entry("publishers", name)
        plugin = cls(entry.settings)
        if not (isinstance(plugin, Publisher) and _complete(plugin, "publishers")):
            raise PluginError(f"publishers plugin {entry.name!r} is not a Publisher")
        names = plugin.credential_names
        if not (isinstance(names, tuple) and all(isinstance(n, str) and n for n in names)):
            raise PluginError(f"publishers plugin {entry.name!r}: credential_names must be names")
        return plugin


def _complete(plugin: object, kind: str) -> bool:
    """Every member of the kind's interface is present on the instance and not None
    (isinstance on a Protocol with a property only checks that the names exist)."""
    return all(getattr(plugin, member, None) is not None for member in KINDS[kind].members)


def _import(target: str, allowed: Sequence[str], where: str) -> Any:
    module_name, _, attribute = target.partition(":")
    if not any(module_name.startswith(prefix) for prefix in allowed):
        raise PluginError(f"{where}: module {module_name!r} is not under {', '.join(allowed)}")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # any failure while the module loads (ImportError, SyntaxError...)
        raise PluginError(
            f"{where}: module {module_name!r} cannot be imported: {type(exc).__name__}: {exc}"
        ) from None
    try:
        return getattr(module, attribute)
    except AttributeError:
        raise PluginError(f"{where}: {module_name!r} has no {attribute!r}") from None


def _check_class(obj: Any, name: str, kind: Kind, where: str) -> tuple[type, type[BaseModel]]:
    if not inspect.isclass(obj):
        raise PluginError(f"{where}: {obj!r} is not a class")
    if getattr(obj, "name", None) != name:
        raise PluginError(
            f"{where}: the class's name is {getattr(obj, 'name', None)!r}, not {name!r}"
        )
    version = getattr(obj, "interface_version", None)
    if version != kind.interface:
        raise PluginError(
            f"plugin {name!r} ({kind.section}) supports interface {version}, this code needs "
            f"{kind.interface}: update the plugin"
        )
    model = getattr(obj, "settings_model", None)
    if not (inspect.isclass(model) and issubclass(model, BaseModel)):
        raise PluginError(f"{where}: settings_model must be a pydantic model class")
    missing = [member for member in kind.members if not hasattr(obj, member)]
    if missing:
        raise PluginError(f"{where}: missing {', '.join(missing)} ({kind.section} interface)")
    _no_credentials(model.model_fields, f"{where}: settings_model field")
    return obj, model


def _no_credentials(names: Any, where: str) -> None:
    """Refuse setting names that look like credentials (nested mappings too)."""
    items = names.items() if isinstance(names, Mapping) else ((n, None) for n in names)
    for key, value in items:
        if isinstance(key, str) and CREDENTIAL_WORDS.search(key):
            raise PluginError(
                f"{where} {key!r} looks like a credential. Credentials never go in YAML or "
                "settings: put them in .env or the Windows Credential Manager"
            )
        if isinstance(value, Mapping):
            _no_credentials(value, where)


def _entry(kind: Kind, name: Any, raw: Any, allowed: Sequence[str]) -> Entry:
    where = f"plugins.yaml {kind.section}.{name}"
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise PluginError(f"{where}: a plugin name is lower-case letters, digits and _")
    if not isinstance(raw, Mapping):
        raise PluginError(f"{where}: must be a mapping")
    check_keys(raw, ENTRY_KEYS, f"{kind.section}.{name}.", PluginError, "plugin")
    target = raw.get("module")
    if not isinstance(target, str) or not _TARGET.fullmatch(target):
        raise PluginError(f"{where}: 'module' must be 'package.module:Class', got {target!r}")
    enabled = raw.get("enabled", False)  # new plugins are off until switched on
    if not isinstance(enabled, bool):
        raise PluginError(f"{where}: 'enabled' must be true or false, got {enabled!r}")
    settings = raw.get("settings") or {}
    if not isinstance(settings, Mapping):
        raise PluginError(f"{where}: 'settings' must be a mapping")
    _no_credentials(settings, f"{where}: setting")  # disabled entries too
    if not enabled:
        return Entry(kind.section, name, target, False)
    cls, model = _check_class(_import(target, allowed, where), name, kind, where)
    try:
        validated = model.model_validate(dict(settings))
    except ValidationError as exc:
        raise PluginError(f"{where}: invalid settings: {exc}") from None
    return Entry(kind.section, name, target, True, cls, validated)


def parse_plugins(
    data: Mapping[str, Any], allowed: Sequence[str] = ALLOWED_PACKAGES, where: str = ""
) -> Registry:
    data = upgrade("plugins", data, PluginError, where)
    active_keys = {kind.active_key: kind for kind in KINDS.values() if kind.active_key}
    check_keys(data, ("active", *KINDS), "", PluginError, "plugin")
    entries: dict[str, Mapping[str, Entry]] = {}
    for section, kind in KINDS.items():
        raw = data.get(section) or {}
        if not isinstance(raw, Mapping):
            raise PluginError(f"plugins.yaml '{section}' must map plugin names to entries")
        entries[section] = MappingProxyType(
            {name: _entry(kind, name, entry, allowed) for name, entry in raw.items()}
        )
    active = data.get("active") or {}
    if not isinstance(active, Mapping):
        raise PluginError("plugins.yaml 'active' must map a kind to a plugin name")
    check_keys(active, tuple(active_keys), "active.", PluginError, "plugin")
    unset = [key for key in active_keys if key not in active]
    if unset:  # checked now, not when the kind is first used (after API calls)
        raise PluginError(f"plugins.yaml 'active' names no plugin for {', '.join(unset)}")
    for key, name in active.items():
        kind = active_keys[key]
        entry = entries[kind.section].get(name) if isinstance(name, str) else None
        if entry is None or not entry.enabled:
            raise PluginError(
                f"plugins.yaml active.{key}: {name!r} is not an enabled {kind.section} plugin"
            )
    return Registry(MappingProxyType(entries), MappingProxyType(dict(active)))


def load_plugins(
    path: Path | str | None = None, allowed: Sequence[str] = ALLOWED_PACKAGES
) -> Registry:
    """Read, check and load config/plugins.yaml (see the module docstring)."""
    path = Path(path) if path else DEFAULT_PLUGINS
    return parse_plugins(read_yaml(path, "Plugins", PluginError), allowed, path.name)
