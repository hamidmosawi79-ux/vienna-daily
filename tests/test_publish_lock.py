"""vienna_daily.publish.lock: one real publish at a time; a stale lock is reported, never
removed automatically."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import IO

import pytest
from plugin_dummies.good import DummyPublisher
from test_publish import job, make_config, registry, run

from vienna_daily.core.job_lock import pid_alive
from vienna_daily.devtools.doctor import check_publish_lock
from vienna_daily.publish.lock import (
    LOCK_NAME,
    YOUNG_SECONDS,
    PublishLock,
    PublishLockedError,
    lock_state,
)
from vienna_daily.publish.log import PublishError


def lock_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "store" / LOCK_NAME


def dead_pid() -> int:
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(child.stdout)


def read_line(stream: IO[str], timeout: float) -> str:
    """One line from `stream`, or fail after `timeout` seconds (no hang in CI)."""
    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.append(stream.readline()), daemon=True)
    reader.start()
    reader.join(timeout)
    if not lines or not lines[0].strip():
        pytest.fail(f"the child process printed no line within {timeout:.0f} s")
    return lines[0]


def write_lock(path: Path, pid: int, host: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = {"pid": pid, "host": host or socket.gethostname(), "started": "2026-12-06T09:00:00"}
    path.write_text(json.dumps(owner), encoding="utf-8")


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "out" / "v.mp4"
    path.parent.mkdir()
    path.write_bytes(b"rendered video bytes")
    return path


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    DummyPublisher.calls.clear()


def test_a_second_run_is_refused_while_the_first_holds_the_lock(
    tmp_path: Path, video: Path
) -> None:
    with (
        PublishLock(lock_path(tmp_path)),  # the first run, still going
        pytest.raises(PublishLockedError, match="Another publish is running"),
    ):
        run(tmp_path, video)
    assert DummyPublisher.calls == []
    assert not lock_path(tmp_path).exists()  # released by the first run only
    assert run(tmp_path, video).status == "published"  # free again


def test_a_second_process_is_refused(tmp_path: Path, video: Path) -> None:
    """A real second process holds the lock; this run is refused, naming that process."""
    script = (
        "import os, sys; from pathlib import Path; "
        "from vienna_daily.publish.lock import PublishLock\n"
        "with PublishLock(Path(sys.argv[1])):\n"
        "    print(os.getpid(), flush=True); sys.stdin.readline()\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path(tmp_path))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # The child's own id: the venv's python.exe may be a launcher with another id.
        assert child.stdout is not None
        holder = int(read_line(child.stdout, timeout=60))
        with pytest.raises(PublishLockedError, match=f"process {holder} on"):
            run(tmp_path, video)
    finally:
        _, errors = child.communicate("done\n", timeout=60)
    assert child.returncode == 0, errors
    assert run(tmp_path, video).status == "published"
    assert DummyPublisher.calls and len(DummyPublisher.calls) == 1


def test_a_stale_lock_is_reported_and_kept(tmp_path: Path, video: Path) -> None:
    path = lock_path(tmp_path)
    pid = dead_pid()
    write_lock(path, pid)
    before = path.read_bytes()
    with pytest.raises(PublishLockedError) as error:
        run(tmp_path, video)
    message = str(error.value)
    assert message.startswith(f"Stale publish lock: left by process {pid}")
    assert "no longer running" in message and "delete the lock file by hand" in message
    assert path.read_bytes() == before  # never removed automatically
    assert DummyPublisher.calls == []
    assert not (path.parent / "publish.db").exists()  # nothing else touched


def test_the_lock_is_released_after_a_failed_publish(tmp_path: Path, video: Path) -> None:
    with pytest.raises(PublishError):
        run(tmp_path, video, registry=registry("fail"))
    assert not lock_path(tmp_path).exists()


def test_a_dry_run_takes_no_lock(tmp_path: Path, video: Path) -> None:
    write_lock(lock_path(tmp_path), dead_pid())  # even a stale lock does not matter
    result = run(tmp_path, video, config=make_config(tmp_path, dry_run=True), job=job(video))
    assert result.status == "dry_run"


@pytest.mark.parametrize(
    ("content", "detail"),
    [("not json", "is not a valid lock file"), ('{"pid": "x"}', "is not a valid lock file")],
)
def test_an_unreadable_lock_is_stale(tmp_path: Path, content: str, detail: str) -> None:
    path = lock_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    state = lock_state(path)  # just written: a run may be writing it
    assert state.status == "running" and "is being created" in state.detail
    old = time.time() - YOUNG_SECONDS - 5
    os.utime(path, (old, old))
    state = lock_state(path)
    assert state.status == "stale" and detail in state.detail


def test_a_lock_that_cannot_be_read_is_stale(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    path.mkdir(parents=True)  # a folder where the file should be
    assert lock_state(path).status == "stale"
    with pytest.raises(PublishLockedError, match="Stale publish lock"):
        PublishLock(path).__enter__()


def test_lock_states(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    assert lock_state(path).status == "free"
    write_lock(path, os.getpid())
    assert lock_state(path).status == "running"
    write_lock(path, 123, host="other-pc")
    state = lock_state(path)
    assert state.status == "running" and "another computer" in state.detail


def test_pid_alive_on_this_computer() -> None:
    assert pid_alive(os.getpid())
    assert not pid_alive(dead_pid())
    assert not pid_alive(0) and not pid_alive(-1)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process access rules")
def test_a_process_of_another_user_counts_as_running() -> None:
    assert pid_alive(4)  # the System process: it exists, OpenProcess is denied


@pytest.mark.parametrize(
    ("raised", "alive"), [(None, True), (ProcessLookupError, False), (PermissionError, True)]
)
def test_pid_alive_on_posix(
    monkeypatch: pytest.MonkeyPatch, raised: type[Exception] | None, alive: bool
) -> None:
    def kill(pid: int, signal: int) -> None:
        assert signal == 0  # only checks; never a real signal
        if raised:
            raise raised

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("os.kill", kill)
    assert pid_alive(1234) is alive


def test_doctor_shows_the_lock(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    assert check_publish_lock(path).line() == "[  OK] publish lock: free"
    write_lock(path, os.getpid())
    assert check_publish_lock(path).status == "WARN"
    write_lock(path, dead_pid())
    check = check_publish_lock(path)
    assert check.status == "FAIL" and check.detail.startswith("STALE: left by process")


def test_a_lock_that_cannot_be_created_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    path = lock_path(tmp_path)
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(PublishError, match="Cannot create the publish lock") as error:
        PublishLock(path).__enter__()
    assert not isinstance(error.value, PublishLockedError)


def test_a_failed_write_removes_the_new_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file was created but could not be written (e.g. disk full): it is removed again,
    so it is not mistaken for a lock left by a crash."""
    real_open = Path.open

    class FullDisk:
        def __init__(self, handle: IO[str]) -> None:
            self.handle = handle

        def __enter__(self) -> FullDisk:
            return self

        def __exit__(self, *exc: object) -> None:
            self.handle.close()

        def write(self, text: str) -> int:
            raise OSError(28, "No space left on device")

    def open_full(self: Path, mode: str = "r", encoding: str | None = None) -> FullDisk:
        return FullDisk(real_open(self, mode, encoding=encoding))

    path = lock_path(tmp_path)
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(Path, "open", open_full)
    with pytest.raises(PublishError, match="Cannot write the publish lock") as error:
        PublishLock(path).__enter__()
    assert not isinstance(error.value, PublishLockedError)
    assert not path.exists()


def test_a_run_never_removes_a_lock_it_did_not_write(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    with PublishLock(path):
        write_lock(path, 4242)  # replaced meanwhile (deleted by hand, taken by another run)
        foreign = path.read_bytes()
    assert path.read_bytes() == foreign  # left alone
    path.unlink()
    with PublishLock(path):
        path.unlink()  # gone meanwhile: the end of the run does not fail
    assert not path.exists()


def test_a_lock_that_becomes_unreadable_is_left_alone(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    with PublishLock(path):
        path.unlink()
        path.mkdir()  # something else now: the run leaves it alone
    assert path.is_dir()


def test_the_age_of_a_missing_lock_counts_as_old(tmp_path: Path) -> None:
    from vienna_daily.publish.lock import _age

    assert _age(tmp_path / "missing") == float("inf")


def test_exit_without_holding_the_lock_does_nothing(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    write_lock(path, 4242)
    PublishLock(path).__exit__(None, None, None)  # never entered: not ours
    assert path.exists()


def test_a_lock_from_the_future_is_not_taken_as_new(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    future = time.time() + 86400  # clock skew
    os.utime(path, (future, future))
    assert lock_state(path).status == "stale"


def test_two_locks_in_the_same_second_are_told_apart(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    fixed = lambda: datetime(2026, 12, 6, 12, 0, 0)  # noqa: E731  # same second for both
    first = PublishLock(path, fixed).__enter__()
    path.unlink()  # deleted by hand while the first run is live
    with PublishLock(path, fixed):
        first.__exit__(None, None, None)  # must not remove the second run's lock
        assert path.exists()
    assert not path.exists()
