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


def test_repo_settings_load():
    config = load_config(DEFAULT_SETTINGS)
    assert config.timezone == "Europe/Vienna"
    assert config.dry_run is True
    assert config.data_dir == Path(r"E:\ViennaDaily\data")


def test_config_loads(project: Path):
    config = load_config(project / "config" / "settings.yaml")
    assert config.timezone == "Europe/Vienna"
    assert config.data_dir == project / "data"
    assert config.project_root == project.resolve()


def test_dry_run_defaults_to_true(project: Path):
    config = load_config(project / "config" / "settings.yaml")
    assert config.dry_run is True


def test_missing_required_key_fails_clearly(tmp_path: Path):
    settings = write_settings(tmp_path, "timezone: Europe/Vienna\n")
    with pytest.raises(ConfigError, match="paths.data_dir"):
        load_config(settings)


def test_invalid_dry_run_rejected(project: Path):
    settings = project / "config" / "settings.yaml"
    settings.write_text(settings.read_text() + "dry_run: 'no'\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="dry_run"):
        load_config(settings)


def test_env_secrets_loaded_but_hidden(project: Path):
    (project / ".env").write_text("SOME_TOKEN=supersecret\n", encoding="utf-8")
    config = load_config(project / "config" / "settings.yaml")
    assert config.secret("SOME_TOKEN") == "supersecret"
    assert "supersecret" not in repr(config)
    with pytest.raises(ConfigError, match="MISSING_KEY"):
        config.secret("MISSING_KEY")


def test_data_folders_created(project: Path):
    paths = build_paths(load_config(project / "config" / "settings.yaml"))
    for folder in (paths.raw_dir, paths.work_dir, paths.output_dir, paths.logs_dir):
        assert folder.is_dir()
    assert paths.log_file == project.resolve() / "logs" / "vienna_daily.log"


def test_log_line_written(project: Path):
    paths = build_paths(load_config(project / "config" / "settings.yaml"))
    logger = setup_logging(paths.log_file)
    logger.info("hello from test")
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    assert "hello from test" in paths.log_file.read_text(encoding="utf-8")
    assert logger.level == logging.INFO
