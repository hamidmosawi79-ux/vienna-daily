import logging
from pathlib import Path

import pytest

from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.config import DEFAULT_SETTINGS


def write_settings(root: Path, body: str) -> Path:
    (root / "config").mkdir(parents=True, exist_ok=True)
    settings = root / "config" / "settings.yaml"
    settings.write_text(body, encoding="utf-8")
    return settings


@pytest.fixture
def project(tmp_path: Path) -> Path:
    data_dir = (tmp_path / "data").as_posix()
    write_settings(tmp_path, f"paths:\n  data_dir: '{data_dir}'\ntimezone: Europe/Vienna\n")
    return tmp_path


def append_setting(project: Path, line: str) -> Path:
    settings = project / "config" / "settings.yaml"
    settings.write_text(settings.read_text(encoding="utf-8") + line, encoding="utf-8")
    return settings


# --- config ---------------------------------------------------------------


def test_repo_settings_load() -> None:
    config = load_config(DEFAULT_SETTINGS)
    assert config.timezone == "Europe/Vienna"
    assert config.dry_run is True
    assert config.data_dir == Path(r"E:\ViennaDaily\data")


def test_config_loads(project: Path) -> None:
    config = load_config(project / "config" / "settings.yaml")
    assert config.timezone == "Europe/Vienna"
    assert config.data_dir == project / "data"
    assert config.project_root == project.resolve()


def test_dry_run_defaults_to_true(project: Path) -> None:
    config = load_config(project / "config" / "settings.yaml")
    assert config.dry_run is True


def test_empty_dry_run_defaults_to_true(project: Path) -> None:
    config = load_config(append_setting(project, "dry_run:\n"))
    assert config.dry_run is True


def test_dry_run_can_be_disabled_explicitly(project: Path) -> None:
    config = load_config(append_setting(project, "dry_run: false\n"))
    assert config.dry_run is False


def test_invalid_dry_run_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="dry_run"):
        load_config(append_setting(project, "dry_run: 'no'\n"))


@pytest.mark.parametrize(
    ("body", "missing_key"),
    [
        ("timezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths:\n  data_dir: ''\ntimezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths: just-a-string\ntimezone: Europe/Vienna\n", "paths.data_dir"),
        ("paths:\n  data_dir: /tmp/data\n", "timezone"),
    ],
)
def test_missing_required_key_fails_clearly(tmp_path: Path, body: str, missing_key: str) -> None:
    settings = write_settings(tmp_path, body)
    with pytest.raises(ConfigError, match=rf"Missing required setting '{missing_key}'"):
        load_config(settings)


def test_missing_settings_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Settings file not found"):
        load_config(tmp_path / "config" / "settings.yaml")


def test_invalid_yaml_fails_clearly(tmp_path: Path) -> None:
    settings = write_settings(tmp_path, "paths: [unclosed\n")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(settings)


def test_non_mapping_yaml_fails_clearly(tmp_path: Path) -> None:
    settings = write_settings(tmp_path, "- a\n- b\n")
    with pytest.raises(ConfigError, match="mapping at the top level"):
        load_config(settings)


def test_env_secrets_loaded_but_hidden(project: Path) -> None:
    (project / ".env").write_text("SOME_TOKEN=supersecret\nNO_VALUE\n", encoding="utf-8")
    config = load_config(project / "config" / "settings.yaml")
    assert config.secret("SOME_TOKEN") == "supersecret"
    assert "NO_VALUE" not in config.secrets
    assert "supersecret" not in repr(config)
    with pytest.raises(ConfigError, match="MISSING_KEY"):
        config.secret("MISSING_KEY")


def test_no_env_file_means_no_secrets(project: Path) -> None:
    config = load_config(project / "config" / "settings.yaml")
    assert dict(config.secrets) == {}


# --- paths ----------------------------------------------------------------


def test_data_folders_created(project: Path) -> None:
    paths = build_paths(load_config(project / "config" / "settings.yaml"))
    for folder in (paths.raw_dir, paths.work_dir, paths.output_dir, paths.logs_dir):
        assert folder.is_dir()
    assert paths.log_file == project.resolve() / "logs" / "vienna_daily.log"


def test_build_paths_without_create_touches_nothing(project: Path) -> None:
    paths = build_paths(load_config(project / "config" / "settings.yaml"), create=False)
    assert paths.raw_dir == project / "data" / "raw"
    assert not paths.data_dir.exists()
    assert not paths.logs_dir.exists()


# --- logging --------------------------------------------------------------


def close_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_log_line_written(project: Path) -> None:
    paths = build_paths(load_config(project / "config" / "settings.yaml"))
    logger = setup_logging(paths.log_file)
    logger.info("hello from test")
    close_handlers(logger)
    assert "hello from test" in paths.log_file.read_text(encoding="utf-8")
    assert logger.level == logging.INFO


def test_setup_logging_twice_does_not_duplicate_handlers(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "vienna_daily.log"
    setup_logging(log_file)
    logger = setup_logging(log_file)
    logger.info("once")
    close_handlers(logger)
    assert log_file.read_text(encoding="utf-8").count("once") == 1
