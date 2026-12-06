"""Versions, allowed keys and migrations for every config file (config/*.yaml).

Every file carries `config_version`. A file without it is version 0 (written before Stage 5.5).
Older versions are migrated in memory, step by step, with a warning that names the file; a
version newer than this code knows is an error. Unknown keys are an error everywhere, so a
typo never silently falls back to a default.

To change a file's layout: bump its `current` version below, add a migration from the old
version, update config/<file>.yaml, and add a test that migrates the old layout.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any

import yaml

VERSION_KEY = "config_version"
log = logging.getLogger("vienna_daily.core.config_schema")

Migration = Callable[[dict[str, Any]], dict[str, Any]]


def _unchanged(data: dict[str, Any]) -> dict[str, Any]:
    return data


def _settings_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 1: paths.raw_dir removed (never used); work_dir, store_dir and output_dir set
    explicitly. Precious data (content.db, content/) lives in store_dir, not work_dir."""
    paths = data.get("paths")
    if not isinstance(paths, Mapping):
        return data  # the parser reports the problem
    paths = dict(paths)
    paths.pop("raw_dir", None)
    data_dir = paths.get("data_dir")
    if isinstance(data_dir, str) and data_dir:
        for key, name in (("work_dir", "work"), ("store_dir", "store"), ("output_dir", "output")):
            paths.setdefault(key, str(PurePath(data_dir) / name))
    return {**data, "paths": paths}


def _content_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2: the Gemini API version is a setting (`api_version`), no longer hard-coded.
    Version 1 always used v1beta."""
    return {**data, "api_version": data.get("api_version", "v1beta")}


@dataclass(frozen=True)
class Schema:
    file: str  # e.g. "settings.yaml"
    current: int
    # migrations[n] turns a version-n mapping into a version-(n + 1) mapping.
    migrations: Mapping[int, Migration] = field(default_factory=dict)


SCHEMAS: Mapping[str, Schema] = {
    "settings": Schema("settings.yaml", 1, {0: _settings_0_to_1}),
    "ingest": Schema("ingest.yaml", 1, {0: _unchanged}),
    "content": Schema("content.yaml", 2, {0: _unchanged, 1: _content_1_to_2}),
    "topics": Schema("topics.yaml", 1, {0: _unchanged}),
    "brand": Schema("brand.yaml", 1, {0: _unchanged}),
    "plugins": Schema("plugins.yaml", 1, {0: _unchanged}),
    "render": Schema("render.yaml", 1, {0: _unchanged}),
    "flags": Schema("flags.yaml", 1, {0: _unchanged}),
}


def upgrade(
    kind: str, data: Mapping[str, Any], error: type[Exception], where: str = ""
) -> dict[str, Any]:
    """Check `config_version`, migrate older versions to the current one, and return the
    mapping WITHOUT the version key (parsers never see it)."""
    schema = SCHEMAS[kind]
    name = where or schema.file
    result = dict(data)
    version = result.pop(VERSION_KEY, 0)
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise error(f"'{VERSION_KEY}' in {name} must be a whole number >= 0, got {version!r}")
    if version > schema.current:
        raise error(
            f"{name} is config_version {version}, but this code reads up to version "
            f"{schema.current} (update the code, or use an older config)"
        )
    if version < schema.current:
        log.warning(
            "%s is config_version %d; read as version %d (update the file to stop this warning)",
            name,
            version,
            schema.current,
        )
    while version < schema.current:
        result = schema.migrations[version](result)
        version += 1
    return result


def check_keys(
    node: Mapping[str, Any],
    allowed: Collection[str],
    where: str,
    error: type[Exception],
    what: str,
) -> None:
    """Fail on any key not in `allowed` (`where` is the dotted prefix, e.g. 'proxy.')."""
    unknown = sorted(str(key) for key in node if key not in allowed)
    if unknown:
        names = ", ".join(f"'{where}{key}'" for key in unknown)
        raise error(f"Unknown {what} setting {names} (allowed here: {', '.join(sorted(allowed))})")


def read_yaml(
    path: Path, what: str, error: type[Exception], loader: type[yaml.SafeLoader] = yaml.SafeLoader
) -> Mapping[str, Any]:
    """Read a YAML config file (a mapping at the top level). `what` names the file in errors,
    e.g. "Ingest settings". The parser then calls upgrade() on the result. `loader`: a
    stricter SafeLoader for files that need one (core/flags.py)."""
    if not path.is_file():
        raise error(f"{what} file not found: {path}")
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)  # a SafeLoader
    except yaml.YAMLError as exc:
        raise error(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise error(f"{path} must contain a mapping at the top level")
    return data
