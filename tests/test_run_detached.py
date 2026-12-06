"""Tests for vienna_daily.devtools.run_detached (long jobs outside the session)."""

from __future__ import annotations

import ctypes
import json
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.devtools import run_detached
from vienna_daily.devtools.run_detached import (
    clean_env,
    main,
    run_job,
    start_detached,
    wmi_command,
)


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    """A tiny git repo with one commit and a module `job` to run."""
    repo = tmp_path / "wt"
    repo.mkdir()
    (repo / "job.py").write_text(
        "import sys\nprint('hello', sys.argv[1:])\nsys.exit(int(sys.argv[1]))\n",
        encoding="utf-8",
    )
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "job.py"],
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-q",
            "-m",
            "init",
        ],
    ):
        subprocess.run(
            command, cwd=repo, check=True, capture_output=True, timeout=60, env=clean_env()
        )
    return repo


def _sha(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env=clean_env(),
    ).stdout.strip()


@pytest.mark.parametrize("code", [0, 3])
def test_run_job_logs_sha_output_and_exit(worktree: Path, tmp_path: Path, code: int) -> None:
    log = tmp_path / "job.log"
    awake: list[bool] = []
    assert run_job(worktree, log, "job", [str(code)], awake=awake.append) == code
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("started=")
    assert f"sha={_sha(worktree)} dirty=False module=job args={code}" in lines[0]
    assert lines[1] == f"hello ['{code}']"  # the module ran in the worktree
    assert lines[-1].startswith(f"exit={code} finished=")
    assert awake == [True, False]  # sleep blocked during the job, allowed after


def test_run_job_marks_a_dirty_worktree(worktree: Path, tmp_path: Path) -> None:
    (worktree / "job.py").write_text("print('changed')\n", encoding="utf-8")
    log = tmp_path / "job.log"
    run_job(worktree, log, "job", [], awake=lambda on: None)
    assert "dirty=True" in log.read_text(encoding="utf-8")


def test_run_job_outside_git(tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    awake: list[bool] = []
    assert run_job(tmp_path, log, "job", [], awake=awake.append) == 1
    text = log.read_text(encoding="utf-8")
    assert "error=not a git worktree" in text and "exit=1" in text
    assert awake == [True, False]


def test_run_job_python_missing(worktree: Path, tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    code = run_job(
        worktree, log, "job", [], python=str(tmp_path / "nope.exe"), awake=lambda on: None
    )
    assert code == 1
    assert "error=could not start" in log.read_text(encoding="utf-8")


def test_keep_awake_calls_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class Kernel32:
        def SetThreadExecutionState(self, flags: int) -> int:  # noqa: N802 (Win32 name)
            calls.append(flags)
            return 1

    class WinDLL:
        kernel32 = Kernel32()

    monkeypatch.setattr(ctypes, "windll", WinDLL(), raising=False)
    run_detached.keep_awake(True)
    run_detached.keep_awake(False)
    assert calls == [0x80000001, 0x80000000]
    monkeypatch.delattr(ctypes, "windll", raising=False)
    run_detached.keep_awake(True)  # not Windows: no error


def test_wmi_command_runs_this_file_in_run_mode(tmp_path: Path) -> None:
    line = wmi_command(
        tmp_path / "w t", tmp_path / "a.log", "vienna_daily.ingest", ["--scan"], "py"
    )
    assert line.startswith("py -X utf8 ")
    assert str(Path(run_detached.__file__).resolve()) in line
    assert f'--run --worktree "{tmp_path / "w t"}"' in line  # quoted: has a space
    assert line.endswith("-- vienna_daily.ingest --scan")


def test_start_detached_uses_wmi(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="4242\n", stderr="")

    assert start_detached('py "it\'s"', tmp_path, run=run) == 4242
    script = calls[0][-1]
    assert calls[0][:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Invoke-CimMethod -ClassName Win32_Process -MethodName Create" in script
    assert "CommandLine = 'py \"it''s\"'" in script  # single quotes doubled for PowerShell
    assert f"CurrentDirectory = '{tmp_path}'" in script


def test_start_detached_failure(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 9, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="code 9"):
        start_detached("x", tmp_path, run=run)


def has_lock_module(worktree: Path) -> None:
    """Only the front side looks for this file; the job itself runs the real core.job_lock."""
    (worktree / run_detached.LOCK_FILE).parent.mkdir(parents=True)
    (worktree / run_detached.LOCK_FILE).write_text("", encoding="utf-8")


def test_jobs_run_under_the_job_lock(
    worktree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_dir = tmp_path / "job-lock"
    lock_dir.mkdir(exist_ok=True)
    owner = {"host": socket.gethostname(), "started": "x", "job": "other", "token": "t",
             "holders": [{"pid": os.getpid(), "created": ""}]}  # fmt: skip
    (lock_dir / "menu-job.lock").write_text(json.dumps(owner), encoding="utf-8")
    log = tmp_path / "busy.log"
    assert run_job(worktree, log, "job", ["0"], awake=lambda on: None) == 1
    text = log.read_text(encoding="utf-8")
    assert "Another heavy job is running: 'other'" in text and "hello" not in text
    (lock_dir / "menu-job.lock").unlink()
    assert run_job(worktree, tmp_path / "ok.log", "job", ["0"], awake=lambda on: None) == 0
    assert not (lock_dir / "menu-job.lock").exists()  # released at the end


def test_main_starts_and_reports(
    worktree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[str] = []

    def fake_start(command_line: str, cwd: Path) -> int:
        seen.append(command_line)
        return 77

    monkeypatch.setattr(run_detached, "start_detached", fake_start)
    has_lock_module(worktree)
    log = tmp_path / "x.log"
    assert main(["--worktree", str(worktree), "--log", str(log), "--", "job", "0"]) == 0
    assert f"Started detached job pid=77; log: {log}" in capsys.readouterr().out
    assert seen[0].endswith("-- job 0")


def test_main_errors(
    worktree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = str(tmp_path / "x.log")
    assert main(["--worktree", str(tmp_path / "none"), "--log", log, "--", "job"]) == 1
    assert "worktree not found" in capsys.readouterr().err

    def failing(command_line: str, cwd: Path) -> int:
        raise RuntimeError("WMI could not start the job (code 2)")

    assert main(["--worktree", str(worktree), "--log", log, "--", "job"]) == 1
    assert "has no vienna_daily" in capsys.readouterr().err  # an older commit: not started

    monkeypatch.setattr(run_detached, "start_detached", failing)
    has_lock_module(worktree)
    assert main(["--worktree", str(worktree), "--log", log, "--", "job"]) == 1
    assert "WMI could not start" in capsys.readouterr().err


def test_main_run_mode(worktree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_detached, "keep_awake", lambda on: None)
    log = tmp_path / "r.log"
    assert main(["--run", "--worktree", str(worktree), "--log", str(log), "--", "job", "5"]) == 5
    assert "exit=5" in log.read_text(encoding="utf-8")


def test_script_entry_point_runs_the_job(
    worktree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detached process runs this file as a script (works without the package)."""
    log = tmp_path / "s.log"
    argv = ["run_detached.py", "--run", "--worktree", str(worktree), "--log", str(log)]
    monkeypatch.setattr(sys, "argv", [*argv, "--", "job", "0"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(run_detached.__file__, run_name="__main__")
    assert caught.value.code == 0
    assert "exit=0" in log.read_text(encoding="utf-8")


def test_job_gets_no_stdin(worktree: Path, tmp_path: Path) -> None:
    """A job that reads stdin must see end-of-input at once, never hang (seen with WMI)."""
    (worktree / "reader.py").write_text(
        "import sys\nprint('read', repr(sys.stdin.read()))\n", encoding="utf-8"
    )
    log = tmp_path / "in.log"
    assert run_job(worktree, log, "reader", [], awake=lambda on: None) == 0
    assert "read ''" in log.read_text(encoding="utf-8")


def test_git_variables_from_a_hook_are_ignored(
    worktree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a git hook GIT_INDEX_FILE/GIT_DIR are set; they must not leak into the job."""
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "other.index"))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other.git"))
    assert not any(key.startswith("GIT_") for key in clean_env())
    log = tmp_path / "env.log"
    assert run_job(worktree, log, "job", ["0"], awake=lambda on: None) == 0
    assert f"sha={_sha(worktree)} dirty=False" in log.read_text(encoding="utf-8")
