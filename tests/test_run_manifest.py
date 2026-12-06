"""vienna_daily.core.run_manifest: what every run records (Stage 5.5 item 7)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.contracts import CONTRACTS, ContractError, RunManifest, validate
from vienna_daily.core import run_manifest
from vienna_daily.core.media_tools import ToolError
from vienna_daily.core.run_manifest import (
    RunManifestError,
    RunRecorder,
    combined_sha256,
    config_refs,
    database_version,
    file_ref,
    read_manifest,
)

CLOCK = datetime(2026, 12, 6, 10, 30, 0, tzinfo=UTC)


def clock() -> datetime:
    return CLOCK


def make_project(tmp_path: Path) -> Path:
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    (config / "settings.yaml").write_text("config_version: 1\ndry_run: true\n", encoding="utf-8")
    (config / "flags.yaml").write_text("flags:\n  real_publish: false\n", encoding="utf-8")
    return tmp_path


def recorder(tmp_path: Path, **kwargs: Any) -> RunRecorder:
    kwargs.setdefault("version_of", lambda name: f"{name} 1.0")
    return RunRecorder(
        "ingest", tmp_path / "runs", make_project(tmp_path), ["x", "--scan"], clock, **kwargs
    )


def test_a_successful_run(tmp_path: Path) -> None:
    db = tmp_path / "clips.db"
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA user_version = 3")
    conn.close()
    out = tmp_path / "out.bin"
    out.write_bytes(b"abc")
    with recorder(
        tmp_path,
        databases={"clips.db": db, "absent.db": tmp_path / "absent.db"},
        tools=("ffprobe",),
        models={"research": ["m1", "m2"]},
    ) as run:
        started = read_manifest(run.path)
        assert started.status == "running" and started.exit_code is None
        run.add_input(file_ref("source", out, hashed=False, fingerprint="size=3"))
        run.add_output(file_ref("result", out))
        run.count("made", 1)
    manifest = read_manifest(run.path)
    assert run.path.name == f"ingest_20261206T103000_{run.run_id[:8]}.json"
    assert manifest.status == "ok" and manifest.exit_code == 0
    assert manifest.started_at == manifest.finished_at == CLOCK.isoformat()
    assert manifest.command == ("x", "--scan")
    assert manifest.databases == {"clips.db": 3}  # a database that does not exist is left out
    assert manifest.tools == {"ffprobe": "ffprobe 1.0"}
    assert manifest.models == {"research": ("m1", "m2")}
    assert manifest.inputs[0].sha256 is None and manifest.inputs[0].fingerprint == "size=3"
    assert manifest.outputs[0].sha256 == hashlib.sha256(b"abc").hexdigest()
    assert manifest.summary == {"made": 1}
    assert manifest.contracts == {model.CONTRACT: model.VERSION for model in CONTRACTS}
    assert set(manifest.config) == {"flags.yaml", "settings.yaml"}
    assert manifest.config["settings.yaml"].config_version == 1
    assert manifest.config["flags.yaml"].config_version == 0  # no version key
    assert manifest.config_sha256 == combined_sha256(manifest.config)
    assert manifest.error is None
    assert not list(run.path.parent.glob("*.incomplete"))


@pytest.mark.parametrize(
    ("exit_code", "partial", "status"),
    [(None, False, "ok"), (0, True, "partial"), (1, False, "partial"), (2, True, "partial")],
)
def test_the_status_follows_the_exit_code(
    tmp_path: Path, exit_code: int | None, partial: bool, status: str
) -> None:
    with recorder(tmp_path) as run:
        run.exit_code = exit_code
        run.partial = partial
    manifest = read_manifest(run.path)
    assert manifest.status == status and manifest.exit_code == (exit_code or 0)


def test_a_failed_run_records_the_error_and_raises_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="boom"), recorder(tmp_path) as run:
        raise ValueError("boom")
    manifest = read_manifest(run.path)
    assert manifest.status == "failed" and manifest.exit_code == 1
    assert manifest.error == "ValueError: boom"


def test_an_interrupted_run(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt), recorder(tmp_path) as run:
        raise KeyboardInterrupt
    manifest = read_manifest(run.path)
    assert manifest.status == "interrupted" and manifest.exit_code == 130


def test_a_run_that_died_stays_running(tmp_path: Path) -> None:
    run = recorder(tmp_path).__enter__()  # never exited: the process died
    assert read_manifest(run.path).status == "running"


def test_the_stage_error_wins_over_a_manifest_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(ValueError, match="stage error"), recorder(tmp_path) as run:
        run.count("bad name", -1)
        run.add_output(file_ref("x", run.path))
        # an invalid entry makes the final write fail; the stage's own error must surface
        run._data["stage"] = "Not A Stage"
        raise ValueError("stage error")
    assert "Could not record the end of the run" in caplog.text


def test_a_manifest_error_after_a_clean_run_is_raised(tmp_path: Path) -> None:
    with (
        pytest.raises(RunManifestError, match=r"finished \(exit code 0\); only its manifest"),
        recorder(tmp_path) as run,
    ):
        run._data["stage"] = "Not A Stage"
    assert read_manifest(run.path).status == "running"  # the old one is kept, not half-written
    assert not list(run.path.parent.glob("*.incomplete"))


def test_a_failed_first_write_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    run = recorder(tmp_path)
    with pytest.raises(RunManifestError, match="No space left"):
        run.__enter__()
    assert list((tmp_path / "runs").iterdir()) == []


def test_a_runs_folder_that_cannot_be_made_is_a_manifest_error(tmp_path: Path) -> None:
    (tmp_path / "runs").write_text("a file, not a folder", encoding="utf-8")
    with pytest.raises(RunManifestError, match="cannot create run manifest"):
        recorder(tmp_path).__enter__()


def test_a_manifest_file_that_cannot_be_created_is_a_manifest_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        raise PermissionError(13, "Access is denied")

    run = recorder(tmp_path)
    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(RunManifestError, match=r"cannot create run manifest.*Access is denied"):
        run.__enter__()


def test_a_corrupt_database_is_a_manifest_error(tmp_path: Path) -> None:
    db = tmp_path / "clips.db"
    db.write_bytes(b"not a database" * 100)
    with pytest.raises(RunManifestError, match="not a database"):
        recorder(tmp_path, databases={"clips.db": db}).__enter__()


class StageError(Exception):
    pass


def test_exceptions_map_to_the_stage_exit_codes(tmp_path: Path) -> None:
    with pytest.raises(StageError), recorder(tmp_path, exit_codes={StageError: 2}) as run:
        raise StageError("source changed")
    manifest = read_manifest(run.path)
    assert manifest.status == "failed" and manifest.exit_code == 2


@pytest.mark.parametrize(
    ("code", "status", "exit_code"),
    [(0, "ok", 0), (None, "ok", 0), (3, "failed", 3), ("bye", "failed", 1)],
)
def test_system_exit_keeps_its_code(
    tmp_path: Path, code: int | str | None, status: str, exit_code: int
) -> None:
    with pytest.raises(SystemExit), recorder(tmp_path) as run:
        raise SystemExit(code)
    manifest = read_manifest(run.path)
    assert manifest.status == status and manifest.exit_code == exit_code


def test_a_given_code_version_is_used(tmp_path: Path) -> None:
    with recorder(tmp_path, code="abc123") as run:
        pass
    assert read_manifest(run.path).code == "abc123"


def test_a_manifest_file_is_never_shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uuid, "uuid4", lambda: type("U", (), {"hex": "a" * 32})())
    with recorder(tmp_path):
        pass
    second = recorder(tmp_path)
    with pytest.raises(RunManifestError, match="already exists"):
        second.__enter__()


def test_an_unavailable_tool_is_recorded(tmp_path: Path) -> None:
    def missing(name: str) -> str:
        raise ToolError(f"{name} not found on PATH")

    with recorder(tmp_path, tools=("ffmpeg",), version_of=missing) as run:
        pass
    assert read_manifest(run.path).tools == {"ffmpeg": "unavailable (ffmpeg not found on PATH)"}


def test_config_refs(tmp_path: Path) -> None:
    assert config_refs(tmp_path / "none") == {}
    config = make_project(tmp_path) / "config"
    (config / "broken.yaml").write_text("a: [", encoding="utf-8")
    (config / "negative.yaml").write_text("config_version: -1\n", encoding="utf-8")
    (config / "boolean.yaml").write_text("config_version: true\n", encoding="utf-8")
    refs = config_refs(config)
    assert refs["broken.yaml"].config_version is None
    assert refs["negative.yaml"].config_version is None
    assert refs["boolean.yaml"].config_version is None
    before = combined_sha256(refs)
    (config / "flags.yaml").write_text("flags: {}\n", encoding="utf-8")
    assert combined_sha256(config_refs(config)) != before


def test_database_version_is_read_only(tmp_path: Path) -> None:
    assert database_version(tmp_path / "none.db") is None
    assert not (tmp_path / "none.db").exists()
    db = tmp_path / "a.db"
    sqlite3.connect(db).close()
    assert database_version(db) == 0


def test_a_manifest_on_disk_must_match_the_contract(tmp_path: Path) -> None:
    with recorder(tmp_path) as run:
        pass
    data = json.loads(run.path.read_text(encoding="utf-8"))
    data["status"] = "done"
    with pytest.raises(ContractError, match="status"):
        validate(RunManifest, data, "x")
    del data["schema_version"]
    data["status"] = "ok"
    del data["details"]
    upgraded = validate(RunManifest, data, "x")  # version 0 -> 1 -> 2
    assert upgraded.schema_version == 2 and upgraded.details == {}


def test_a_version_1_manifest_still_reads_and_details_are_written(tmp_path: Path) -> None:
    run = recorder(tmp_path)
    with run:
        run.detail("proxy_decode", {"chosen": "qsv", "sample_seconds": {"cpu": 9.5, "qsv": None}})
    data = json.loads(run.path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["details"] == {
        "proxy_decode": {"chosen": "qsv", "sample_seconds": {"cpu": 9.5, "qsv": None}}
    }
    data["schema_version"] = 1
    del data["details"]
    assert validate(RunManifest, data, "x").details == {}


# ----------------------------------------------------------------- code version (git)


def test_code_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {"rev-parse": "abc123\n", "status": ""}

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[:3] == ["git", "-C", str(tmp_path)]
        return subprocess.CompletedProcess(command, 0, stdout=answers[command[3]], stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert run_manifest.code_version(tmp_path) == "abc123"
    answers["status"] = " M vienna_daily/ingest/cli.py\n"
    assert run_manifest.code_version(tmp_path) == "abc123+dirty"


def test_code_version_of_this_checkout() -> None:
    version = run_manifest.code_version(Path(run_manifest.__file__).resolve().parents[2])
    assert len(version.removesuffix("+dirty")) == 40


def test_code_version_ignores_git_variables_from_a_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: inside a git hook GIT_DIR points at this repository; a folder that is not
    a git checkout must still report "unknown", not this repository's commit."""
    root = Path(run_manifest.__file__).resolve().parents[2]
    clean = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    git_dir = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--absolute-git-dir"],
        capture_output=True,
        text=True,
        check=True,
        env=clean,
    ).stdout.strip()
    monkeypatch.setenv("GIT_DIR", git_dir)
    monkeypatch.setenv("GIT_INDEX_FILE", str(Path(git_dir) / "index"))
    assert run_manifest.code_version(tmp_path) == "unknown (not a git checkout)"


# ------------------------------------------------------------------ create-only (data/store)


def test_create_only_writes_two_files_and_never_replaces(tmp_path: Path) -> None:
    with recorder(tmp_path, create_only=True) as run:
        assert read_manifest(run.started_path).status == "running"
        assert not run.path.exists()
    assert read_manifest(run.path).status == "ok"
    assert read_manifest(run.started_path).status == "running"  # never rewritten
    assert run.started_path.name.endswith(".started.json")


def test_create_only_validates_before_creating_a_file(tmp_path: Path) -> None:
    run = recorder(tmp_path, create_only=True)
    run._data["stage"] = "Not A Stage"
    with pytest.raises(RunManifestError, match="stage"):
        run.__enter__()
    assert list((tmp_path / "runs").iterdir()) == []


def test_create_only_leaves_a_partly_written_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    run = recorder(tmp_path, create_only=True)
    with pytest.raises(RunManifestError, match="partly written file is left"):
        run.__enter__()
    assert run.started_path.exists()  # create-only: not even its own file is deleted


def test_a_database_with_a_hot_journal_does_not_block_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "content.db"
    sqlite3.connect(db).close()

    def locked(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(sqlite3, "connect", locked)
    assert database_version(db) is None
