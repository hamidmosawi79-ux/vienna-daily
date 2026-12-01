import logging
from collections.abc import MutableMapping
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import cast

import pytest

from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.config import DEFAULT_SETTINGS
from vienna_daily.core.logging_setup import LOG_BACKUP_COUNT, LOG_MAX_BYTES


def write_settings(root: Path, body: str) -> Path:
    (root / "config").mkdir(parents=True, exist_ok=True)
    settings = root / "config" / "settings.yaml"
    settings.write_text(body, encoding="utf-8")
    return settings


def raw_line(root: Path) -> str:
    return f"  raw_dir: '{(root / 'raw_footage').as_posix()}'\n"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A temporary project: relative data_dir, absolute raw_dir."""
    write_settings(
        tmp_path,
        f"paths:\n  data_dir: data\n{raw_line(tmp_path)}timezone: Europe/Vienna\n",
    )
    return tmp_path


def settings_of(project: Path) -> Path:
    return project / "config" / "settings.yaml"


def append_setting(project: Path, line: str) -> Path:
    settings = settings_of(project)
    settings.write_text(settings.read_text(encoding="utf-8") + line, encoding="utf-8")
    return settings


# --- config ---------------------------------------------------------------


def test_repo_settings_load() -> None:
    config = load_config(DEFAULT_SETTINGS)
    assert config.timezone == "Europe/Vienna"
    assert config.dry_run is True
    assert config.data_dir.is_relative_to(config.project_root)
    assert config.raw_dir.is_absolute()


def test_config_loads(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.timezone == "Europe/Vienna"
    assert config.project_root == project.resolve()


def test_relative_path_resolves_against_project_root(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.data_dir == project.resolve() / "data"


def test_absolute_path_kept_as_is(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.raw_dir == project / "raw_footage"
    assert config.raw_dir.is_absolute()


def test_dry_run_defaults_to_true(project: Path) -> None:
    assert load_config(settings_of(project)).dry_run is True


def test_empty_dry_run_defaults_to_true(project: Path) -> None:
    assert load_config(append_setting(project, "dry_run:\n")).dry_run is True


def test_dry_run_can_be_disabled_explicitly(project: Path) -> None:
    assert load_config(append_setting(project, "dry_run: false\n")).dry_run is False


def test_invalid_dry_run_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="dry_run"):
        load_config(append_setting(project, "dry_run: 'no'\n"))


@pytest.mark.parametrize("name", ["Europe/Vienna", "UTC", "America/New_York"])
def test_valid_timezone_accepted(tmp_path: Path, name: str) -> None:
    body = f"paths:\n  data_dir: data\n{raw_line(tmp_path)}timezone: {name}\n"
    assert load_config(write_settings(tmp_path, body)).timezone == name


@pytest.mark.parametrize("name", ["Europe/Atlantis", "Not a zone", "../etc/passwd"])
def test_invalid_timezone_rejected(tmp_path: Path, name: str) -> None:
    body = f"paths:\n  data_dir: data\n{raw_line(tmp_path)}timezone: '{name}'\n"
    with pytest.raises(ConfigError, match=rf"Invalid timezone '{name}'"):
        load_config(write_settings(tmp_path, body))


@pytest.mark.parametrize(
    ("body", "missing_key"),
    [
        ("paths:\n  raw_dir: /r\ntimezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths:\n  data_dir: ''\n  raw_dir: /r\ntimezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths: just-a-string\ntimezone: Europe/Vienna\n", "paths.data_dir"),
        ("timezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths:\n  data_dir: data\ntimezone: Europe/Vienna\n", "paths.raw_dir"),
        ("paths:\n  data_dir: data\n  raw_dir: /r\n", "timezone"),
    ],
)
def test_missing_required_key_fails_clearly(tmp_path: Path, body: str, missing_key: str) -> None:
    with pytest.raises(ConfigError, match=rf"Missing required setting '{missing_key}'"):
        load_config(write_settings(tmp_path, body))


def test_missing_settings_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Settings file not found"):
        load_config(tmp_path / "config" / "settings.yaml")


def test_invalid_yaml_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(write_settings(tmp_path, "paths: [unclosed\n"))


def test_non_mapping_yaml_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping at the top level"):
        load_config(write_settings(tmp_path, "- a\n- b\n"))


# --- secrets --------------------------------------------------------------


def test_env_secrets_loaded_but_hidden(project: Path) -> None:
    (project / ".env").write_text("SOME_TOKEN=supersecret\nNO_VALUE\n", encoding="utf-8")
    config = load_config(settings_of(project))
    assert config.secret("SOME_TOKEN") == "supersecret"
    assert "NO_VALUE" not in config.secrets
    assert "supersecret" not in repr(config)
    with pytest.raises(ConfigError, match="MISSING_KEY"):
        config.secret("MISSING_KEY")


def test_no_env_file_means_no_secrets(project: Path) -> None:
    assert dict(load_config(settings_of(project)).secrets) == {}


@pytest.mark.parametrize("with_env", [True, False])
def test_secrets_are_read_only(project: Path, with_env: bool) -> None:
    if with_env:
        (project / ".env").write_text("SOME_TOKEN=supersecret\n", encoding="utf-8")
    config = load_config(settings_of(project))
    # Cast only to express the write attempt to mypy; at runtime it must still fail.
    writable = cast("MutableMapping[str, str]", config.secrets)
    with pytest.raises(TypeError):
        writable["SOME_TOKEN"] = "changed"
    assert "changed" not in config.secrets.values()


# --- paths ----------------------------------------------------------------


def test_data_folders_created(project: Path) -> None:
    paths = build_paths(load_config(settings_of(project)))
    for folder in (paths.raw_dir, paths.work_dir, paths.output_dir, paths.logs_dir):
        assert folder.is_dir()
    assert paths.raw_dir == project / "raw_footage"
    assert paths.work_dir == project.resolve() / "data" / "work"
    assert paths.output_dir == project.resolve() / "data" / "output"
    assert paths.log_file == project.resolve() / "logs" / "vienna_daily.log"


def test_build_paths_without_create_touches_nothing(project: Path) -> None:
    paths = build_paths(load_config(settings_of(project)), create=False)
    assert not paths.data_dir.exists()
    assert not paths.raw_dir.exists()
    assert not paths.logs_dir.exists()


# --- logging --------------------------------------------------------------


def close_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_log_line_written(project: Path) -> None:
    paths = build_paths(load_config(settings_of(project)))
    logger = setup_logging(paths.log_file)
    logger.info("hello from test")
    close_handlers(logger)
    assert "hello from test" in paths.log_file.read_text(encoding="utf-8")
    assert logger.level == logging.INFO


def test_file_handler_rotates(tmp_path: Path) -> None:
    logger = setup_logging(tmp_path / "logs" / "vienna_daily.log")
    rotating = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
    close_handlers(logger)
    assert len(rotating) == 1
    assert rotating[0].maxBytes == LOG_MAX_BYTES == 5 * 1024 * 1024
    assert rotating[0].backupCount == LOG_BACKUP_COUNT == 5


def test_setup_logging_twice_does_not_duplicate_handlers(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "vienna_daily.log"
    setup_logging(log_file)
    logger = setup_logging(log_file)
    logger.info("once")
    close_handlers(logger)
    assert log_file.read_text(encoding="utf-8").count("once") == 1
