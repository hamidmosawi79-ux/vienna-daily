"""devtools.doctor: read-only checks of tools, folders, disk, credentials and databases."""

from __future__ import annotations

import dataclasses
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from content_fakes import FAKE_CREDENTIAL
from ingest_fakes import completed

from vienna_daily.content.gemini import ENV_NAME
from vienna_daily.content.settings import ContentConfigError
from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core import Config, ConfigError
from vienna_daily.core.flags import FlagError, Flags
from vienna_daily.core.migrations import Database
from vienna_daily.devtools import doctor
from vienna_daily.edit.profiles import RenderProfileError
from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.index import DATABASE as CLIPS_DB
from vienna_daily.plugins.registry import PluginError, Registry

GB = 1024**3


def make_config(root: Path, secret: str | None = FAKE_CREDENTIAL, make: bool = True) -> Config:
    folders = {name: root / name for name in ("work", "store", "output", "backups")}
    if make:
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
    return Config(
        project_root=root,
        data_dir=root,
        work_dir=folders["work"],
        store_dir=folders["store"],
        output_dir=folders["output"],
        timezone="Europe/Vienna",
        backup_dir=folders["backups"],
        secrets={ENV_NAME: secret} if secret is not None else {},
    )


def version_run(command: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
    name = Path(command[0]).stem
    return completed(stdout=f"{name} version 9.1-test Copyright\n".encode())


@pytest.fixture(autouse=True)
def _tools_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", lambda n: f"C:/{n}.exe")


def make_db(path: Path, version: int) -> None:
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {version}")
    conn.close()


def run(tmp_path: Path, **overrides: Any) -> list[doctor.Check]:
    config = overrides.pop("config", None) or make_config(tmp_path)
    source = tmp_path / "footage"
    source.mkdir(exist_ok=True)
    kwargs: dict[str, Any] = {
        "load": lambda: config,
        "load_source": lambda: source,
        "load_content": lambda: None,
        "load_registry": lambda: Registry({}, {"fact_source": "dummy"}),
        "load_flags": lambda: Flags(),
        "load_profiles": lambda: None,
        "run": version_run,
        "free_bytes": lambda _: 100 * GB,
    }
    kwargs.update(overrides)
    return doctor.run_checks(20.0, **kwargs)


def by_name(checks: list[doctor.Check]) -> dict[str, doctor.Check]:
    return {check.name: check for check in checks}


def test_a_healthy_machine_passes_every_check(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    make_db(config.store_dir / "content.db", CONTENT_DB.latest)
    make_db(config.work_dir / "clips.db", CLIPS_DB.latest)
    checks = run(tmp_path, config=config)
    assert {c.status for c in checks} == {"OK"}, [c.line() for c in checks]
    names = by_name(checks)
    assert names["ffmpeg"].detail == "9.1-test"
    assert names["settings.yaml"].detail == "dry_run is true"
    assert names[ENV_NAME].detail == "set in .env (value not shown)"


def test_the_key_value_is_never_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    checks = run(tmp_path)
    assert all(FAKE_CREDENTIAL not in c.line() for c in checks)
    assert FAKE_CREDENTIAL not in capsys.readouterr().out


def test_missing_things_fail_or_warn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vienna_daily.core.media_tools.shutil.which", lambda n: None)
    config = make_config(tmp_path / "proj", secret=None, make=False)
    checks = by_name(run(tmp_path, config=config, load_source=lambda: tmp_path / "no-footage"))
    assert checks["ffmpeg"].status == "FAIL" and "not found on PATH" in checks["ffmpeg"].detail
    assert checks["ingest source"].status == "FAIL"
    assert checks[ENV_NAME].status == "FAIL"
    for name in ("work_dir", "store_dir", "output_dir", "backup_dir"):
        assert checks[name].status == "WARN", name
    assert (
        checks["content.db"].status == "WARN" and "not created yet" in checks["content.db"].detail
    )


def test_a_blank_key_is_not_set(tmp_path: Path) -> None:
    checks = by_name(run(tmp_path, config=make_config(tmp_path, secret="   ")))
    assert checks[ENV_NAME].status == "FAIL"


def test_fact_data_at_its_old_place_fails(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    (config.work_dir / "content.db").write_bytes(b"")
    check = by_name(run(tmp_path, config=config))["fact data location"]
    assert check.status == "FAIL" and "move_store" in check.detail


def test_unreadable_config_files_fail_instead_of_crashing(tmp_path: Path) -> None:
    def denied() -> Any:
        raise PermissionError("access denied")

    assert run(tmp_path, load=denied)[0].line() == "[FAIL] settings.yaml: access denied"
    checks = by_name(run(tmp_path, load_source=denied, load_content=denied))
    assert checks["ingest.yaml"].status == checks["content.yaml"].status == "FAIL"


def test_low_disk_space_fails(tmp_path: Path) -> None:
    checks = [c for c in run(tmp_path, free_bytes=lambda _: 5 * GB) if c.name.startswith("disk")]
    assert len(checks) == 1  # every folder is on the same drive: checked once
    assert checks[0].status == "FAIL" and "5.0 GB free (need 20 GB)" in checks[0].detail


def test_unreadable_disk_space_fails(tmp_path: Path) -> None:
    def broken(_: Path) -> int:
        raise OSError("device not ready")

    (check,) = [c for c in run(tmp_path, free_bytes=broken) if c.name.startswith("disk")]
    assert check.status == "FAIL" and "device not ready" in check.detail


def test_bad_config_files_fail(tmp_path: Path) -> None:
    def bad_settings() -> Config:
        raise ConfigError("settings.yaml is broken")

    assert [c.line() for c in run(tmp_path, load=bad_settings)] == [
        "[FAIL] settings.yaml: settings.yaml is broken"
    ]

    def bad_ingest() -> Path:
        raise IngestConfigError("ingest is broken")

    def bad_content() -> None:
        raise ContentConfigError("content is broken")

    checks = by_name(run(tmp_path, load_source=bad_ingest, load_content=bad_content))
    assert checks["ingest.yaml"].status == "FAIL"
    assert checks["content.yaml"].status == "FAIL"
    assert "ingest source" not in checks  # unknown source: not checked


@pytest.mark.parametrize(
    ("database", "version", "status", "text"),
    [
        (CONTENT_DB, CONTENT_DB.latest, "OK", "(current)"),
        (CONTENT_DB, CONTENT_DB.latest - 1, "FAIL", "migrate_db --apply"),
        (CONTENT_DB, CONTENT_DB.latest + 1, "FAIL", "newer than this code"),
        (CLIPS_DB, CLIPS_DB.latest - 1, "WARN", "migrates to"),
    ],
)
def test_database_versions(
    tmp_path: Path, database: Database, version: int, status: str, text: str
) -> None:
    path = tmp_path / database.name
    make_db(path, version)
    before = path.read_bytes()
    check = doctor.check_database(path, database)
    assert (check.status, text in check.detail) == (status, True), check.line()
    assert path.read_bytes() == before  # opened read-only


def test_an_unreadable_database_fails(tmp_path: Path) -> None:
    path = tmp_path / "content.db"
    path.write_bytes(b"this is not a database" * 100)
    check = doctor.check_database(path, CONTENT_DB)
    assert check.status == "FAIL" and "cannot read" in check.detail


def test_main_prints_and_sets_the_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = [doctor.Check("OK", "a", "fine"), doctor.Check("WARN", "b", "look")]
    monkeypatch.setattr(doctor, "run_checks", lambda min_free_gb: results)
    assert doctor.main([]) == 0
    out = capsys.readouterr().out
    assert "[  OK] a: fine" in out and "0 failed, 1 warnings, 2 checks" in out
    results.append(doctor.Check("FAIL", "c", "broken"))
    assert doctor.main(["--min-free-gb", "1"]) == 1


def test_free_bytes_reads_the_real_drive(tmp_path: Path) -> None:
    assert doctor._free_bytes(tmp_path) > 0
    assert doctor._existing(tmp_path / "not" / "yet") == tmp_path


def test_plugins_yaml_is_checked(tmp_path: Path) -> None:
    assert by_name(run(tmp_path))["plugins.yaml"].line() == (
        "[  OK] plugins.yaml: loads (active: fact_source=dummy)"
    )

    def broken() -> Registry:
        raise PluginError("plugin 'x' (fact_sources) supports interface 0, this code needs 1")

    check = by_name(run(tmp_path, load_registry=broken))["plugins.yaml"]
    assert check.status == "FAIL" and "supports interface 0" in check.detail
    assert "active: none" in doctor.check_plugins(lambda: Registry({})).detail


def test_publishing_switches_and_files(tmp_path: Path) -> None:
    checks = by_name(run(tmp_path))
    assert checks["publishing"].line() == "[  OK] publishing: off (dry run; needs both switches)"
    assert checks["render.yaml"].status == "OK"
    assert checks["feature flags"].line() == "[  OK] feature flags: all off (1 known)"
    assert checks["publish.db"].line() == (
        "[  OK] publish.db: not created yet (the first real publish creates it)"
    )
    real = dataclasses.replace(make_config(tmp_path), dry_run=False)
    flag_on = Flags({"real_publish": True})
    on = by_name(run(tmp_path, config=real, load_flags=lambda: flag_on))
    assert on["publishing"].status == "WARN" and "REAL publishing is ON" in on["publishing"].detail
    assert on["feature flags"].line() == "[  OK] feature flags: on: real_publish"
    assert by_name(run(tmp_path, config=real))["publishing"].status == "OK"  # one switch only

    def bad_flags() -> Flags:
        raise FlagError("flags.yaml: flag 'real_publish' must be true or false")

    def bad_render() -> None:
        raise RenderProfileError("render.yaml broken")

    checks = by_name(run(tmp_path, load_flags=bad_flags, load_profiles=bad_render))
    assert checks["flags.yaml"].status == checks["render.yaml"].status == "FAIL"
    assert "publishing" not in checks


def test_publisher_credentials_are_named_never_shown(tmp_path: Path) -> None:
    from vienna_daily.core.credentials import CredentialError
    from vienna_daily.plugins.registry import load_plugins

    def read(config: Config, name: str) -> str:
        if name == "YOUTUBE_REFRESH_TOKEN":
            raise CredentialError("not set")
        return "secret-value"

    checks = run(tmp_path, load_registry=load_plugins, read_publisher_credential=read)
    found = {c.name: (c.status, c.detail) for c in checks if c.name.startswith("youtube:")}
    assert found == {
        "youtube: YOUTUBE_CLIENT_ID": ("OK", "set (value not shown)"),
        "youtube: YOUTUBE_CLIENT_SECRET": ("OK", "set (value not shown)"),
        "youtube: YOUTUBE_REFRESH_TOKEN": ("WARN", "not set (a real upload needs it)"),
    }
    assert not any("secret-value" in c.line() for c in checks)


def test_a_broken_publisher_registry_adds_no_credential_checks(tmp_path: Path) -> None:
    def broken() -> Registry:
        raise PluginError("bad plugins.yaml")

    checks = run(tmp_path, load_registry=broken)
    assert not any(":" in c.name and c.name.startswith("youtube") for c in checks)
