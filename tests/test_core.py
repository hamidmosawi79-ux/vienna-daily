import logging
import subprocess
import sys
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


def folder_lines(root: Path) -> str:
    """work_dir relative; store_dir absolute (absolute paths are kept as-is)."""
    return (
        "  work_dir: data/work\n"
        f"  store_dir: '{(root / 'precious').as_posix()}'\n"
        "  output_dir: data/output\n"
    )


def settings_body(root: Path, timezone: str = "Europe/Vienna") -> str:
    return (
        f"config_version: 1\npaths:\n  data_dir: data\n{folder_lines(root)}timezone: {timezone}\n"
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A temporary project: relative data_dir and work_dir, absolute store_dir."""
    write_settings(tmp_path, settings_body(tmp_path))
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
    assert config.work_dir == config.project_root / "data" / "work"
    assert config.store_dir == config.project_root / "data" / "store"


def test_config_loads(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.timezone == "Europe/Vienna"
    assert config.project_root == project.resolve()


def test_config_can_skip_reading_env_secrets(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(_path: Path) -> dict[str, str]:
        raise AssertionError("this stage must not read .env")

    monkeypatch.setattr("vienna_daily.core.config.dotenv_values", forbidden)
    config = load_config(settings_of(project), include_secrets=False)
    assert dict(config.secrets) == {}


def test_relative_path_resolves_against_project_root(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.data_dir == project.resolve() / "data"


def test_absolute_path_kept_as_is(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.store_dir == project / "precious"
    assert config.store_dir.is_absolute()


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
    assert load_config(write_settings(tmp_path, settings_body(tmp_path, name))).timezone == name


@pytest.mark.parametrize("name", ["Europe/Atlantis", "Not a zone", "../etc/passwd"])
def test_invalid_timezone_rejected(tmp_path: Path, name: str) -> None:
    body = settings_body(tmp_path, f"'{name}'")
    with pytest.raises(ConfigError, match=rf"Invalid timezone '{name}'"):
        load_config(write_settings(tmp_path, body))


V1 = "config_version: 1\n"
ALL_PATHS = "paths:\n  data_dir: d\n  work_dir: w\n  store_dir: s\n  output_dir: o\n"


@pytest.mark.parametrize(
    ("body", "missing_key"),
    [
        (V1 + "paths:\n  work_dir: w\ntimezone: UTC\n", "paths.data_dir"),
        (V1 + "paths:\n  data_dir: ''\ntimezone: UTC\n", "paths.data_dir"),
        (V1 + "timezone: UTC\n", "paths"),
        (V1 + "paths:\n  data_dir: d\ntimezone: UTC\n", "paths.work_dir"),
        (V1 + "paths:\n  data_dir: d\n  work_dir: w\ntimezone: UTC\n", "paths.store_dir"),
        (V1 + ALL_PATHS, "timezone"),
    ],
)
def test_missing_required_key_fails_clearly(tmp_path: Path, body: str, missing_key: str) -> None:
    with pytest.raises(ConfigError, match=rf"Missing required setting '{missing_key}'"):
        load_config(write_settings(tmp_path, body))


@pytest.mark.parametrize("version", ["", V1])
def test_paths_must_be_a_mapping(tmp_path: Path, version: str) -> None:
    body = version + "paths: just-a-string\ntimezone: UTC\n"
    with pytest.raises(ConfigError, match=r"'paths' in settings.yaml must be a mapping"):
        load_config(write_settings(tmp_path, body))


def test_unknown_top_level_key_is_an_error(project: Path) -> None:
    with pytest.raises(ConfigError, match=r"Unknown settings.yaml setting 'colour'"):
        load_config(append_setting(project, "colour: red\n"))


def test_raw_dir_is_now_an_unknown_key(project: Path) -> None:
    """Stage 5.5 item 3: the unused raw_dir is gone from version 1."""
    settings = settings_of(project)
    text = settings.read_text(encoding="utf-8")
    settings.write_text(text.replace("  data_dir: data\n", "  data_dir: data\n  raw_dir: /r\n"))
    with pytest.raises(ConfigError, match=r"Unknown settings.yaml setting 'paths.raw_dir'"):
        load_config(settings)


def paths_body(work: str, store: str, output: str = "data/output") -> str:
    return (
        f"{V1}paths:\n  data_dir: data\n  work_dir: '{work}'\n  store_dir: '{store}'\n"
        f"  output_dir: '{output}'\ntimezone: UTC\n"
    )


@pytest.mark.parametrize(
    ("work", "store", "output"),
    [
        ("data/w", "data/w", "data/output"),
        ("data", "data/store", "data/output"),
        ("data/work/store", "data/work", "data/output"),
        # Qodo #8: output_dir must not share or nest in the store or work either.
        ("data/work", "data/store", "data/store"),
        ("data/work", "data/store", "data/store/preview"),
        ("data/work", "data/store", "data/work/out"),
    ],
)
def test_work_store_and_output_must_be_separate(
    tmp_path: Path, work: str, store: str, output: str
) -> None:
    with pytest.raises(ConfigError, match="must be separate folders"):
        load_config(write_settings(tmp_path, paths_body(work, store, output)))


def test_separation_compares_real_locations(tmp_path: Path) -> None:
    """Qodo #3: an absolute path with '..' (or a link) that reaches the store is refused."""
    alias = (tmp_path / "data" / "other" / ".." / "store").as_posix()
    with pytest.raises(ConfigError, match="must be separate folders"):
        load_config(write_settings(tmp_path, paths_body(alias, "data/store")))


def test_separation_sees_through_a_junction(tmp_path: Path) -> None:
    """Qodo #3: work_dir as a link (junction on Windows) to the store is refused."""
    store = tmp_path / "data" / "store"
    store.mkdir(parents=True)
    link = tmp_path / "data" / "work"
    try:
        link.symlink_to(store, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(store)], capture_output=True, check=False
        )
        if made.returncode:
            pytest.skip("cannot make a junction here")
    with pytest.raises(ConfigError, match="must be separate folders"):
        load_config(write_settings(tmp_path, paths_body("data/work", "data/store")))


@pytest.mark.parametrize("value", ["123", "true", "[a, b]", "{a: b}"])
def test_path_settings_must_be_text(tmp_path: Path, value: str) -> None:
    """Qodo #5: a number or list is not silently turned into a folder name."""
    body = (
        f"{V1}paths:\n  data_dir: data\n  work_dir: data/work\n  store_dir: {value}\n"
        "  output_dir: data/output\ntimezone: UTC\n"
    )
    with pytest.raises(ConfigError, match=r"'paths\.store_dir' in settings\.yaml must be a path"):
        load_config(write_settings(tmp_path, body))


def test_backup_dir_defaults_next_to_the_project(project: Path) -> None:
    config = load_config(settings_of(project))
    assert config.backup_dir == project.resolve().parent / f"{project.name}-backups"


def test_backup_dir_can_be_set(project: Path, tmp_path: Path) -> None:
    settings = settings_of(project)
    text = settings.read_text(encoding="utf-8")
    elsewhere = (tmp_path.parent / "elsewhere-backups").as_posix()
    settings.write_text(text.replace("paths:\n", f"paths:\n  backup_dir: '{elsewhere}'\n"))
    assert load_config(settings).backup_dir == Path(elsewhere)


@pytest.mark.parametrize(
    ("value", "message"), [("data/bk", "outside the project"), ("5", "must be a path")]
)
def test_backup_dir_must_be_outside_the_project(project: Path, value: str, message: str) -> None:
    settings = settings_of(project)
    text = settings.read_text(encoding="utf-8")
    settings.write_text(text.replace("paths:\n", f"paths:\n  backup_dir: {value}\n"))
    with pytest.raises(ConfigError, match=message):
        load_config(settings)


def test_version_0_settings_are_migrated(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A pre-5.5 settings.yaml (no config_version, with raw_dir) still loads: raw_dir is
    dropped and work, store and output are placed under data_dir."""
    body = "paths:\n  data_dir: data\n  raw_dir: 'E:/raw'\ntimezone: Europe/Vienna\n"
    with caplog.at_level(logging.WARNING):
        config = load_config(write_settings(tmp_path, body))
    root = tmp_path.resolve()
    assert (config.work_dir, config.store_dir, config.output_dir) == (
        root / "data" / "work",
        root / "data" / "store",
        root / "data" / "output",
    )
    assert "config_version 0; read as version 1" in caplog.text


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("2", "config_version 2, but this code reads up to version 1"),
        ("-1", "must be a whole number"),
        ("'one'", "must be a whole number"),
        ("true", "must be a whole number"),
    ],
)
def test_bad_or_newer_version_is_refused(project: Path, value: str, message: str) -> None:
    settings = settings_of(project)
    text = settings.read_text(encoding="utf-8")
    settings.write_text(text.replace("config_version: 1", f"config_version: {value}"))
    with pytest.raises(ConfigError, match=message):
        load_config(settings)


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
    for folder in (paths.work_dir, paths.store_dir, paths.output_dir, paths.logs_dir):
        assert folder.is_dir()
    assert paths.store_dir == project / "precious"
    assert paths.work_dir == project.resolve() / "data" / "work"
    assert paths.output_dir == project.resolve() / "data" / "output"
    assert paths.log_file == project.resolve() / "logs" / "vienna_daily.log"


def test_build_paths_without_create_touches_nothing(project: Path) -> None:
    paths = build_paths(load_config(settings_of(project)), create=False)
    assert not paths.data_dir.exists()
    assert not paths.store_dir.exists()
    assert not paths.logs_dir.exists()


def test_ensure_creates_only_output_folders(project: Path) -> None:
    """Stage 5.5 item 3: ensure() creates output folders only, never an input folder."""
    before = set(project.rglob("*"))
    paths = build_paths(load_config(settings_of(project)))
    created = {p.resolve() for p in set(project.rglob("*")) | set(paths.outputs())} - {
        p.resolve() for p in before
    }
    allowed = {p.resolve() for p in paths.outputs()}
    assert created <= allowed
    assert all(p.is_dir() for p in allowed)
    assert not hasattr(paths, "raw_dir")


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


def test_a_default_backup_dir_linking_into_the_project_is_refused(project: Path) -> None:
    """Qodo #2 on PR #6: the default sibling folder is checked too."""
    inside = project / "data" / "bk"
    inside.mkdir(parents=True)
    link = project.resolve().parent / f"{project.name}-backups"
    try:
        link.symlink_to(inside, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(inside)], capture_output=True, check=False
        )
        if made.returncode:
            pytest.skip("cannot make a junction here")
    with pytest.raises(ConfigError, match="outside the project"):
        load_config(settings_of(project))
