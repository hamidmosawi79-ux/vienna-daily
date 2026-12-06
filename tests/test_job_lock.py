"""core.job_lock: one heavy job at a time (menu, ingest --scan, run_detached)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.core import job_lock
from vienna_daily.core.job_lock import (
    LOCK_NAME,
    TOKEN_ENV,
    JobLock,
    JobLockError,
    clear,
    lock_dir,
    lock_state,
)

HOST = socket.gethostname()
STARTS = {100: "t100", 200: "t200", 300: "t300"}  # the processes that "run", with start times


def alive(pid: int) -> bool:
    return pid in STARTS


def created_of(pid: int) -> str:
    return STARTS.get(pid, "")


def write_lock(
    folder: Path,
    *holders: tuple[int, str],
    host: str = HOST,
    token: str = "abc",
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    owner = {"host": host, "started": "2026-12-06T10:00:00+01:00", "job": "ingest",
             "token": token, "holders": [{"pid": p, "created": c} for p, c in holders]}  # fmt: skip
    path = folder / LOCK_NAME
    path.write_text(json.dumps(owner), encoding="utf-8")
    return path


def lock(folder: Path, env: dict[str, str], pid: int = 100) -> JobLock:
    return JobLock(folder, "test job", alive=alive, created_of=created_of, pid=pid, env=env,
                   clock=lambda: datetime(2026, 12, 6, 10, 0))  # fmt: skip


def owner(folder: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((folder / LOCK_NAME).read_text(encoding="utf-8"))
    return data


def state(path: Path) -> job_lock.LockState:
    return lock_state(path, alive, created_of)


# ---------------------------------------------------------------------------------- states


def test_states(tmp_path: Path) -> None:
    path = tmp_path / LOCK_NAME
    assert state(path).status == "free"
    write_lock(tmp_path, (100, "t100"))
    running = state(path)
    assert running.status == "running" and running.token == "abc"
    assert running.detail.startswith("'ingest' (process 100 on ")
    write_lock(tmp_path, (9, "t9"))
    assert state(path).status == "stale"
    write_lock(tmp_path, (9, "t9"), host="another-pc")
    assert "another computer" in state(path).detail
    path.write_text('{"pid": 1}', encoding="utf-8")  # e.g. the first menu's lock format
    assert state(path).status == "stale"


def test_a_reused_process_id_is_not_the_old_holder(tmp_path: Path) -> None:
    write_lock(tmp_path, (100, "an-earlier-start"))  # 100 now belongs to another program
    assert state(tmp_path / LOCK_NAME).status == "stale"
    write_lock(tmp_path, (100, ""))  # start time unknown: assume it is the holder
    assert state(tmp_path / LOCK_NAME).status == "running"


def test_the_lock_runs_while_any_holder_runs(tmp_path: Path) -> None:
    """The menu (or a `run` wrapper) was killed, but the ingest it started still runs."""
    write_lock(tmp_path, (9, "t9"), (200, "t200"))
    assert state(tmp_path / LOCK_NAME).status == "running"
    with pytest.raises(JobLockError, match="still running"):
        clear(tmp_path / LOCK_NAME, alive, created_of)


def test_an_unreadable_lock_counts_as_stale(tmp_path: Path) -> None:
    path = tmp_path / LOCK_NAME
    path.mkdir()  # reading a folder fails like a damaged file
    assert state(path).status == "stale"


# ------------------------------------------------------------------------ taking the lock


def test_the_lock_is_taken_complete_and_released(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    with lock(tmp_path, env) as held:
        data = owner(tmp_path)
        assert data["holders"] == [{"pid": 100, "created": "t100"}]
        assert data["job"] == "test job" and data["host"] == HOST
        assert data["token"] == held.token == env[TOKEN_ENV]
        assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / LOCK_NAME).exists() and env == {}


def test_a_running_job_refuses_and_its_lock_stays(tmp_path: Path) -> None:
    write_lock(tmp_path, (200, "t200"))
    with pytest.raises(JobLockError, match=r"Another heavy job is running: 'ingest'"):
        lock(tmp_path, {}).__enter__()
    assert owner(tmp_path)["holders"][0]["pid"] == 200
    assert not list(tmp_path.glob("*.tmp"))


def test_a_stale_lock_is_reported_never_removed(tmp_path: Path) -> None:
    path = write_lock(tmp_path, (9, "t9"))
    with pytest.raises(JobLockError, match=r"Stale job lock: 'ingest'.*job_lock clear"):
        lock(tmp_path, {}).__enter__()
    assert path.exists()


def test_a_child_joins_its_parents_lock_and_leaves_it(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    with lock(tmp_path, env) as parent:
        with lock(tmp_path, env, pid=200) as child:  # e.g. ingest started by the menu
            assert child.nested
            assert [h["pid"] for h in owner(tmp_path)["holders"]] == [100, 200]
        assert [h["pid"] for h in owner(tmp_path)["holders"]] == [100]
        assert env[TOKEN_ENV] == parent.token
    assert not (tmp_path / LOCK_NAME).exists()


def test_a_wrong_or_stale_token_does_not_share(tmp_path: Path) -> None:
    write_lock(tmp_path, (200, "t200"), token="theirs")
    with pytest.raises(JobLockError, match="Another heavy job"):
        lock(tmp_path, {TOKEN_ENV: "mine"}).__enter__()
    write_lock(tmp_path, (9, "t9"), token="mine")  # a crashed parent's lock
    with pytest.raises(JobLockError, match="Stale job lock"):
        lock(tmp_path, {TOKEN_ENV: "mine"}).__enter__()


def test_a_previous_token_is_restored(tmp_path: Path) -> None:
    env = {TOKEN_ENV: "from-a-finished-parent"}  # its lock is gone: not shared
    with lock(tmp_path, env) as held:
        assert env[TOKEN_ENV] == held.token
    assert env == {TOKEN_ENV: "from-a-finished-parent"}


def test_release_keeps_a_lock_that_is_not_ours(tmp_path: Path) -> None:
    with lock(tmp_path, {}):
        write_lock(tmp_path, (200, "t200"), token="someone-else")  # cleared and retaken
    assert owner(tmp_path)["token"] == "someone-else"


def test_release_retries_while_windows_has_the_file_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job_lock, "RETRY_SECONDS", 0)
    real_unlink = Path.unlink
    failures = iter([True, True, False])

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == LOCK_NAME and next(failures, False):
            raise PermissionError("in use")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with lock(tmp_path, {}):
        pass
    assert not (tmp_path / LOCK_NAME).exists()


def test_a_release_that_keeps_failing_is_logged_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(job_lock, "RETRY_SECONDS", 0)
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == LOCK_NAME:
            raise PermissionError("in use")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(ValueError, match="the job's own error"), lock(tmp_path, {}):
        raise ValueError("the job's own error")  # never replaced by the release problem
    assert "Could not release" in caplog.text


def test_a_drive_without_hard_links_uses_an_exclusive_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(src: object, dst: object) -> None:
        raise OSError("hard links are not supported")

    monkeypatch.setattr("os.link", no_links)
    with lock(tmp_path, {}):
        assert owner(tmp_path)["holders"][0]["pid"] == 100
        with pytest.raises(JobLockError, match="Another heavy job"):
            lock(tmp_path, {}, pid=200).__enter__()
    assert not (tmp_path / LOCK_NAME).exists()


# ---------------------------------------------------------------------------------- clear


def test_clear_removes_only_a_stale_lock(tmp_path: Path) -> None:
    path = tmp_path / LOCK_NAME
    with pytest.raises(JobLockError, match="no job lock"):
        clear(path, alive, created_of)
    write_lock(tmp_path, (100, "t100"))
    with pytest.raises(JobLockError, match="still running"):
        clear(path, alive, created_of)
    assert path.exists()
    assert "process 100" in clear(path, alive, created_of, force=True)  # e.g. renamed PC
    write_lock(tmp_path, (9, "t9"))
    assert "no longer running" in clear(path, alive, created_of)
    assert not path.exists() and not list(tmp_path.iterdir())


def test_clear_puts_back_a_lock_that_changed_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_lock(tmp_path, (9, "t9"))
    real_state = job_lock.lock_state

    def then_a_new_job_starts(p: Path, a: Any = None, c: Any = None) -> job_lock.LockState:
        checked = real_state(p, alive, created_of)
        write_lock(tmp_path, (200, "t200"), token="new-job")
        return checked

    monkeypatch.setattr(job_lock, "lock_state", then_a_new_job_starts)
    with pytest.raises(JobLockError, match="changed while it was checked; look again"):
        clear(path, alive, created_of)
    assert owner(tmp_path)["token"] == "new-job"  # the new job's lock is back in place
    assert [p.name for p in tmp_path.iterdir()] == [LOCK_NAME]


def test_clear_of_a_lock_that_is_already_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_lock(tmp_path, (9, "t9"))
    real_state = job_lock.lock_state

    def then_someone_else_clears(p: Path, a: Any = None, c: Any = None) -> job_lock.LockState:
        checked = real_state(p, alive, created_of)
        path.unlink()
        return checked

    monkeypatch.setattr(job_lock, "lock_state", then_someone_else_clears)
    with pytest.raises(JobLockError, match="already gone"):
        clear(path, alive, created_of)


# -------------------------------------------------------------------------------- where


def test_the_lock_lives_in_the_shared_git_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(job_lock.DIR_ENV)
    main = tmp_path / "main"
    gitdir = main / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    fallback = tmp_path / "work"
    assert lock_dir(main, fallback) == main / ".git"
    assert lock_dir(worktree, fallback) == (main / ".git").resolve()  # the same lock
    assert lock_dir(tmp_path / "no-git", fallback) == fallback
    (worktree / ".git").write_text("gitdir: ../main/.git/worktrees/wt\n", encoding="utf-8")
    assert lock_dir(worktree, fallback) == (main / ".git").resolve()  # a relative gitdir
    (gitdir / "commondir").unlink()
    assert lock_dir(worktree, fallback) == worktree / "../main/.git/worktrees/wt"
    (worktree / ".git").write_text("broken", encoding="utf-8")
    assert lock_dir(worktree, fallback) == fallback
    monkeypatch.setenv(job_lock.DIR_ENV, str(tmp_path / "override"))
    assert lock_dir(main, fallback) == tmp_path / "override"  # for everyone, not only the CLI


def test_this_repository_uses_its_git_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(job_lock.DIR_ENV)
    root = Path(job_lock.__file__).resolve().parents[2]
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "--git-common-dir"],
                         capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    common = Path(git) if Path(git).is_absolute() else root / git
    assert lock_dir(root, root / "data" / "work").resolve() == common.resolve()


# ------------------------------------------------------------------------------ processes


def test_process_identity_for_this_process_and_a_finished_one() -> None:
    assert job_lock.pid_alive(os.getpid())
    assert job_lock.process_created(os.getpid())
    assert job_lock.process_created(os.getpid()) == job_lock.process_created(os.getpid())
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    assert not job_lock.pid_alive(int(done.stdout))
    assert not job_lock.pid_alive(0) and job_lock.process_created(0) == ""


def test_process_created_on_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fields = " ".join(str(n) for n in range(3, 25))  # fields 3..24; field 22 is "22"
    stat = tmp_path / "stat"
    stat.write_text(f"1234 (my (job)) {fields}", encoding="ascii")
    monkeypatch.setattr(
        "vienna_daily.core.job_lock.Path", lambda p: stat if "/proc/" in str(p) else Path(p)
    )
    monkeypatch.setattr("sys.platform", "linux")
    assert job_lock.process_created(1234) == "22"
    stat.unlink()
    assert job_lock.process_created(1234) == ""


def test_holder_running_ignores_broken_entries() -> None:
    assert not job_lock.holder_running("not a holder", alive, created_of)
    assert not job_lock.holder_running({"pid": "x"}, alive, created_of)


# ---------------------------------------------------------------------------- command line


def cli(*args: str, folder: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, job_lock.DIR_ENV: str(folder)}
    env.pop(TOKEN_ENV, None)
    return subprocess.run(
        [sys.executable, "-m", "vienna_daily.core.job_lock", *args],
        capture_output=True, text=True, env=env, check=False,
    )  # fmt: skip


def test_cli_status_clear_and_run(tmp_path: Path) -> None:
    status = cli("status", folder=tmp_path)
    assert status.returncode == 0 and "Job lock: free" in status.stdout
    # A real child under a real `run` joins the lock: its own `status` sees it running.
    nested = cli("run", "--", "vienna_daily.core.job_lock", "run", "--",
                 "vienna_daily.core.job_lock", "status", folder=tmp_path)  # fmt: skip
    assert nested.returncode == 1 and "Job lock: running" in nested.stdout, nested.stderr
    assert not (tmp_path / LOCK_NAME).exists()
    write_lock(tmp_path, (4_000_000, ""))  # a process id that does not exist: stale
    busy = cli("run", "--", "platform", folder=tmp_path)
    assert busy.returncode == 1 and "Stale job lock" in busy.stderr
    assert cli("status", folder=tmp_path).returncode == 1
    cleared = cli("clear", folder=tmp_path)
    assert cleared.returncode == 0 and "Cleared the job lock" in cleared.stdout
    assert cli("clear", folder=tmp_path).returncode == 1


def test_main_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(job_lock.DIR_ENV, str(tmp_path))
    assert job_lock.main(["status"]) == 0
    write_lock(tmp_path, (os.getpid(), ""))
    assert job_lock.main(["clear"]) == 1
    assert "clear --force" in capsys.readouterr().err
    assert job_lock.main(["clear", "--force"]) == 0
    monkeypatch.setattr(job_lock, "subprocess", None)  # breaks `run`: shown in plain words
    assert job_lock.main(["run", "--", "platform"]) == 1
    assert "error: AttributeError" in capsys.readouterr().err


def test_main_uses_the_configured_place_without_the_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vienna_daily.core.config import load_config
    from vienna_daily.core.paths import build_paths

    monkeypatch.delenv(job_lock.DIR_ENV)
    config = load_config()
    expected = lock_dir(config.project_root, build_paths(config, create=False).work_dir)
    assert job_lock._folder() == expected
