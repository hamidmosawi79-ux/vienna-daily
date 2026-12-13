"""Load config/settings.yaml and .env into one typed, read-only Config object.

settings.yaml is versioned (`config_version`) and strict: unknown keys are an error. See
vienna_daily/core/config_schema.py for versions and migrations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import dotenv_values

from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade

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
    work_dir: Path  # rebuildable outputs only (clips.db, proxies): safe to delete and rebuild
    store_dir: Path  # precious data that cannot be rebuilt (content.db, approved facts)
    output_dir: Path  # finished outputs (previews, videos)
    timezone: str
    dry_run: bool = True
    # Backups before database migrations and data moves; always outside the project.
    # None (only in hand-made configs, e.g. tests): migrating an existing database is refused.
    backup_dir: Path | None = None
    # Secrets from .env: read-only, and excluded from repr so they never reach logs or tracebacks.
    secrets: Mapping[str, str] = field(default_factory=_empty_secrets, repr=False)

    def secret(self, name: str) -> str:
        """Return a required secret, or fail with a clear error naming only the key."""
        value = self.secrets.get(name)
        if not value:
            raise ConfigError(f"Required secret '{name}' is not set in .env")
        return value


TOP_KEYS = ("paths", "dry_run", "timezone")
PATH_KEYS = ("data_dir", "work_dir", "store_dir", "output_dir")
OPTIONAL_PATH_KEYS = ("backup_dir",)  # default: <project>-backups next to the project


SEPARATE_KEYS = ("work_dir", "store_dir", "output_dir")


def _check_separate(folders: Mapping[str, Path]) -> None:
    """work_dir (rebuildable), store_dir (precious) and output_dir never share or nest in
    each other. Compared by their real location: `..`, symlinks and junctions are resolved."""
    real = {key: folders[key].resolve() for key in SEPARATE_KEYS}
    for index, first in enumerate(SEPARATE_KEYS):
        for second in SEPARATE_KEYS[index + 1 :]:
            a, b = real[first], real[second]
            if a == b or a in b.parents or b in a.parents:
                raise ConfigError(
                    f"'paths.{first}' ({a}) and 'paths.{second}' ({b}) must be separate folders "
                    "(neither inside the other): the store holds data that cannot be rebuilt"
                )


def _backup_dir(project_root: Path, value: Any) -> Path:
    """paths.backup_dir, or <project>-backups next to the project. Must be outside the
    project: a backup inside it would be deleted or moved together with it."""
    if value is None:
        folder = project_root.parent / f"{project_root.name}-backups"
    elif not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"Setting 'paths.backup_dir' in settings.yaml must be a path, got {value!r}"
        )
    else:
        folder = _resolve_path(project_root, value)
    # Checked for the default too: a link at the default place could point into the project.
    real, root = folder.resolve(), project_root.resolve()
    if real == root or root in real.parents:
        raise ConfigError(f"'paths.backup_dir' ({folder}) must be outside the project ({root})")
    return folder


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
    *,
    include_secrets: bool = True,
) -> Config:
    """Read settings.yaml (required) and optionally read .env secrets into Config."""
    settings_path = Path(settings_path) if settings_path else DEFAULT_SETTINGS
    env_path = Path(env_path) if env_path else settings_path.parent.parent / ".env"

    settings = upgrade(
        "settings",
        read_yaml(settings_path, "Settings", ConfigError),
        ConfigError,
        str(settings_path),
    )
    check_keys(settings, TOP_KEYS, "", ConfigError, "settings.yaml")
    paths = _require(settings, "paths")
    if not isinstance(paths, Mapping):
        raise ConfigError("Setting 'paths' in settings.yaml must be a mapping")
    check_keys(paths, PATH_KEYS + OPTIONAL_PATH_KEYS, "paths.", ConfigError, "settings.yaml")

    project_root = settings_path.parent.parent.resolve()
    folders = {}
    for key in PATH_KEYS:
        value = _require(settings, f"paths.{key}")
        if not isinstance(value, str):
            raise ConfigError(
                f"Setting 'paths.{key}' in settings.yaml must be a path, got {value!r}"
            )
        folders[key] = _resolve_path(project_root, value)
    _check_separate(folders)
    backup_dir = _backup_dir(project_root, paths.get("backup_dir"))
    timezone = _validate_timezone(_require(settings, "timezone"))

    dry_run = settings.get("dry_run", True)
    if dry_run is None:
        dry_run = True
    if not isinstance(dry_run, bool):
        raise ConfigError(f"'dry_run' must be true or false, got {dry_run!r}")

    return Config(
        project_root=project_root,
        data_dir=folders["data_dir"],
        work_dir=folders["work_dir"],
        store_dir=folders["store_dir"],
        output_dir=folders["output_dir"],
        timezone=timezone,
        dry_run=dry_run,
        backup_dir=backup_dir,
        secrets=_load_secrets(env_path) if include_secrets else _empty_secrets(),
    )
