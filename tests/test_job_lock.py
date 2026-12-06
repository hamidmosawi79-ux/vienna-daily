"""core.job_lock: one heavy job at a time (menu, ingest --scan, run_detached)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from vienna_daily.core import job_lock
from vienna_daily.core.job_lock import (
    LOCK_NAME,
    TOKEN_ENV,
    JobLock,
    JobLockError,
    clear,
    lock_state,
)

HOST = socket.gethostname()


def alive(pid: int) -> bool:
    return pid in (100, 200)


def write_lock(work: Path, pid: int, host: str = HOST, token: str = "abc") -> Path:
    work.mkdir(parents=True, exist_ok=True)
    owner = {"pid": pid, "host": host, "started": "2026-12-06T10:00:00+01:00", "job": "ingest",
             "token": token}  # fmt: skip
    path = work / LOCK_NAME
    path.write_text(json.dumps(owner), encoding="utf-8")
    return path


def lock(work: Path, env: dict[str, str], pid: int = 100) -> JobLock:
    return JobLock(work, "test job", alive=alive, pid=pid, env=env,
                   clock=lambda: datetime(2026, 12, 6, 10, 0))  # fmt: skip


def test_states(tmp_path: Path) -> None:
    path = tmp_path / LOCK_NAME
    assert lock_state(path, alive).status == "free"
    write_lock(tmp_path, 100)
    running = lock_state(path, alive)
    assert running.status == "running" and running.token == "abc"
    assert running.detail.startswith("'ingest' (process 100 on ")
    write_lock(tmp_path, 9)
    assert lock_state(path, alive).status == "stale"
    write_lock(tmp_path, 9, host="another-pc")
    assert "another computer" in lock_state(path, alive).detail
    path.write_text('{"pid": 1}', encoding="utf-8")  # e.g. the first menu's lock format
    assert lock_state(path, alive).status == "stale"


def test_the_lock_is_taken_complete_and_released(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    with lock(tmp_path, env) as held:
        owner = json.loads((tmp_path / LOCK_NAME).read_text(encoding="utf-8"))
        assert owner["pid"] == 100 and owner["job"] == "test job" and owner["host"] == HOST
        assert owner["token"] == held.token == env[TOKEN_ENV]
        assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / LOCK_NAME).exists() and env == {}


def test_a_running_job_refuses_and_its_lock_stays(tmp_path: Path) -> None:
    path = write_lock(tmp_path, 200)
    with (
        pytest.raises(JobLockError, match=r"Another heavy job is running: 'ingest'"),
        lock(tmp_path, {}),
    ):
        pass
    assert json.loads(path.read_text())["pid"] == 200
    assert not list(tmp_path.glob("*.tmp"))


def test_a_stale_lock_is_reported_never_removed(tmp_path: Path) -> None:
    path = write_lock(tmp_path, 9)
    stale = r"Stale job lock: 'ingest'.*job_lock clear"
    with pytest.raises(JobLockError, match=stale), lock(tmp_path, {}):
        pass
    assert path.exists()


def test_a_child_shares_its_parents_lock(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    with lock(tmp_path, env) as parent:
        with lock(tmp_path, env, pid=200) as child:  # e.g. ingest started by the menu
            assert child.nested
        assert (tmp_path / LOCK_NAME).exists()  # the child never releases it
        assert env[TOKEN_ENV] == parent.token
    assert not (tmp_path / LOCK_NAME).exists()


def test_a_wrong_token_does_not_share(tmp_path: Path) -> None:
    write_lock(tmp_path, 200, token="theirs")
    with (
        pytest.raises(JobLockError, match="Another heavy job"),
        lock(tmp_path, {TOKEN_ENV: "mine"}),
    ):
        pass


def test_a_previous_token_is_restored(tmp_path: Path) -> None:
    env = {TOKEN_ENV: "from-a-finished-parent"}  # its lock is gone: not shared
    with lock(tmp_path, env) as held:
        assert env[TOKEN_ENV] == held.token
    assert env == {TOKEN_ENV: "from-a-finished-parent"}


def test_release_keeps_a_lock_that_is_not_ours(tmp_path: Path) -> None:
    with lock(tmp_path, {}):
        write_lock(tmp_path, 200, token="someone-else")  # e.g. cleared and retaken meanwhile
    assert json.loads((tmp_path / LOCK_NAME).read_text())["token"] == "someone-else"


def test_clear_removes_only_a_stale_unchanged_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / LOCK_NAME
    with pytest.raises(JobLockError, match="no job lock"):
        clear(path, alive)
    write_lock(tmp_path, 100)
    with pytest.raises(JobLockError, match="still running"):
        clear(path, alive)
    assert path.exists()
    write_lock(tmp_path, 9)
    real_state = job_lock.lock_state

    def changes_meanwhile(p: Path, a: object = None) -> job_lock.LockState:
        state = real_state(p, alive)
        write_lock(tmp_path, 9, token="new")
        return state

    monkeypatch.setattr(job_lock, "lock_state", changes_meanwhile)
    with pytest.raises(JobLockError, match="changed while it was checked"):
        clear(path, alive)
    monkeypatch.setattr(job_lock, "lock_state", real_state)
    assert "no longer running" in clear(path, alive)
    assert not path.exists()


def test_pid_alive_for_this_process_and_a_finished_one() -> None:
    assert job_lock.pid_alive(os.getpid())
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    assert not job_lock.pid_alive(int(done.stdout))
    assert not job_lock.pid_alive(0)


# ------------------------------------------------------------------------- command line


def cli(*args: str, env_dir: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, job_lock.DIR_ENV: str(env_dir)}
    env.pop(TOKEN_ENV, None)
    return subprocess.run(
        [sys.executable, "-m", "vienna_daily.core.job_lock", *args],
        capture_output=True, text=True, env=env, check=False,
    )  # fmt: skip


def test_cli_status_clear_and_run(tmp_path: Path) -> None:
    status = cli("status", env_dir=tmp_path)
    assert status.returncode == 0 and "Job lock: free" in status.stdout
    # run: the child sees the lock as running and holds the same token (shares it)
    nested = cli(
        "run", "--", "vienna_daily.core.job_lock", "run", "--", "platform", env_dir=tmp_path
    )
    assert nested.returncode == 0, nested.stderr
    assert not (tmp_path / LOCK_NAME).exists()
    write_lock(tmp_path, 4_000_000)  # a process id that does not exist: stale
    busy = cli("run", "--", "platform", env_dir=tmp_path)
    assert busy.returncode == 1 and "Stale job lock" in busy.stderr
    assert cli("status", env_dir=tmp_path).returncode == 1
    cleared = cli("clear", env_dir=tmp_path)
    assert cleared.returncode == 0 and "Cleared the stale job lock" in cleared.stdout
    assert cli("clear", env_dir=tmp_path).returncode == 1


def test_main_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(job_lock.DIR_ENV, str(tmp_path))
    assert job_lock.main(["status"]) == 0
    write_lock(tmp_path, 4_000_000)
    assert job_lock.main(["status"]) == 1
    assert job_lock.main(["run", "--", "platform"]) == 1
    assert "Stale job lock" in capsys.readouterr().err
    assert job_lock.main(["clear"]) == 0
    monkeypatch.setattr(job_lock, "subprocess", None)  # breaks `run`: shown in plain words
    assert job_lock.main(["run", "--", "platform"]) == 1
    assert "error: AttributeError" in capsys.readouterr().err
    monkeypatch.delenv(job_lock.DIR_ENV)
    monkeypatch.setattr(job_lock, "_work_dir", lambda: tmp_path / "configured")
    assert job_lock.main(["status"]) == 0


def test_an_unreadable_lock_counts_as_stale(tmp_path: Path) -> None:
    path = tmp_path / LOCK_NAME
    path.mkdir()  # reading a folder fails like a damaged file
    assert lock_state(path, alive).status == "stale"
    with pytest.raises(JobLockError, match="Not cleared: the lock changed"):
        clear(path, alive)  # it cannot be re-read to confirm, so nothing is removed


def test_the_configured_work_dir_is_used_without_the_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vienna_daily.core.config import load_config
    from vienna_daily.core.paths import build_paths

    monkeypatch.delenv(job_lock.DIR_ENV)
    assert job_lock._work_dir() == build_paths(load_config(), create=False).work_dir
