"""Load config/settings.yaml and .env into one typed, read-only Config object."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.yaml"


class ConfigError(Exception):
    """Raised when settings are missing, malformed or invalid."""


def _empty_secrets() -> Mapping[str, str]:
    return MappingProxyType({})


@dataclass(frozen=True)
class Config:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    timezone: str
    dry_run: bool = True
    # Secrets from .env: read-only, and excluded from repr so they never reach logs or tracebacks.
    secrets: Mapping[str, str] = field(default_factory=_empty_secrets, repr=False)

    def secret(self, name: str) -> str:
        """Return a required secret, or fail with a clear error naming only the key."""
        value = self.secrets.get(name)
        if not value:
            raise ConfigError(f"Required secret '{name}' is not set in .env")
        return value


def _require(settings: Mapping[str, Any], dotted_key: str) -> Any:
    node: Any = settings
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node or node[part] in (None, ""):
            raise ConfigError(f"Missing required setting '{dotted_key}' in settings.yaml")
        node = node[part]
    return node


def _resolve_path(project_root: Path, value: Any) -> Path:
    """Absolute paths are kept as-is; relative paths are resolved against the project root."""
    path = Path(str(value))
    return path if path.is_absolute() else (project_root / path).resolve()


def _validate_timezone(value: Any) -> str:
    name = str(value)
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError(f"Invalid timezone {name!r} in settings.yaml") from exc
    return name


def _load_secrets(env_path: Path) -> Mapping[str, str]:
    """Read .env without touching os.environ. A missing .env means no secrets."""
    if not env_path.is_file():
        return _empty_secrets()
    values = {key: value for key, value in dotenv_values(env_path).items() if value is not None}
    return MappingProxyType(values)


def load_config(
    settings_path: Path | str | None = None,
    env_path: Path | str | None = None,
) -> Config:
    """Read settings.yaml (required) and .env (optional) and return a Config."""
    settings_path = Path(settings_path) if settings_path else DEFAULT_SETTINGS
    env_path = Path(env_path) if env_path else settings_path.parent.parent / ".env"

    if not settings_path.is_file():
        raise ConfigError(f"Settings file not found: {settings_path}")
    try:
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {settings_path}: {exc}") from exc
    if not isinstance(settings, Mapping):
        raise ConfigError(f"{settings_path} must contain a mapping at the top level")

    project_root = settings_path.parent.parent.resolve()
    data_dir = _resolve_path(project_root, _require(settings, "paths.data_dir"))
    raw_dir = _resolve_path(project_root, _require(settings, "paths.raw_dir"))
    timezone = _validate_timezone(_require(settings, "timezone"))

    dry_run = settings.get("dry_run", True)
    if dry_run is None:
        dry_run = True
    if not isinstance(dry_run, bool):
        raise ConfigError(f"'dry_run' must be true or false, got {dry_run!r}")

    return Config(
        project_root=project_root,
        data_dir=data_dir,
        raw_dir=raw_dir,
        timezone=timezone,
        dry_run=dry_run,
        secrets=_load_secrets(env_path),
    )
