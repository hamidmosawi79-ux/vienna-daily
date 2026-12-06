"""One heavy job at a time: <work_dir>/menu-job.lock.

Taken by the launcher menu (its heavy actions), `ingest --scan` (with or without --proxies) and
every devtools/run_detached job, so a job started in one place never runs heavy work next to
one started in another.

- The lock file appears complete in one step (a hard link to a finished temp file): nobody
  ever reads it half-written. It holds the owner's process id, computer name, start time,
  job and a random token.
- Nesting: while a lock is held, its token is in the environment (VIENNA_DAILY_JOB_TOKEN), so
  a child the holder starts (the menu runs ingest) shares it instead of refusing.
- A lock whose owner is still running refuses. A lock whose owner is GONE (a crash, a power
  cut) is STALE: it is reported, never removed automatically. A person checks that the job
  really ended, then clears it: `python -m vienna_daily.core.job_lock clear` (or the menu),
  which removes only a stale lock, and only if it is still the one that was checked.
- A lock from another computer counts as running (its processes cannot be seen).

    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock status
    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock clear
    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock run -- MODULE [ARGS...]
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType

LOCK_NAME = "menu-job.lock"
TOKEN_ENV = "VIENNA_DAILY_JOB_TOKEN"
# The command line (status / clear / run) finds the lock in this folder instead of the
# configured work_dir when it is set: the test suite uses it so that no test ever
# touches the real lock.
DIR_ENV = "VIENNA_DAILY_JOB_LOCK_DIR"


class JobLockError(Exception):
    """Another heavy job holds the lock, or a stale lock is left; the message says what to do."""


def pid_alive(pid: int) -> bool:
    """Whether a process with this id exists on this computer (never signals it)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        query_limited_information = 0x1000
        handle = kernel32.OpenProcess(query_limited_information, False, pid)
        if not handle:
            # 5 = access denied: the process exists but belongs to someone else.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            still_active = 259
            return bool(ok) and code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:  # POSIX: signal 0 only checks that the process exists
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass(frozen=True)
class LockState:
    status: str  # "free", "running" or "stale"
    detail: str
    text: str = ""  # the lock file's content, as read (clear() checks it is unchanged)
    token: str = ""


def lock_path(work_dir: Path) -> Path:
    return work_dir / LOCK_NAME


def lock_state(path: Path, alive: Callable[[int], bool] = pid_alive) -> LockState:
    """Read-only look at the lock."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return LockState("free", f"no lock at {path}")
    except OSError as exc:
        return LockState("stale", f"{path} cannot be read ({type(exc).__name__})")
    try:
        owner = json.loads(text)
        pid, host = int(owner["pid"]), str(owner["host"])
        started, job, token = str(owner["started"]), str(owner["job"]), str(owner["token"])
    except (ValueError, KeyError, TypeError):
        return LockState("stale", f"{path} is not a valid lock file", text)
    who = f"'{job}' (process {pid} on {host}, started {started})"
    if host != socket.gethostname():
        return LockState("running", f"{who}; another computer: assumed running", text, token)
    if alive(pid):
        return LockState("running", who, text, token)
    return LockState("stale", f"{who}, which is no longer running", text, token)


def refusal(path: Path, state: LockState) -> str:
    if state.status == "running":
        return f"Another heavy job is running: {state.detail}. Try again when it has finished."
    return (
        f"Stale job lock: {state.detail}. A job probably crashed. Check that it is not running "
        f"(and what it left half done), then clear the lock: "
        f".venv\\Scripts\\python.exe -m vienna_daily.core.job_lock clear (or the menu). "
        f"Lock file: {path}"
    )


class JobLock:
    """Hold the job lock for a `with` block (see the module docstring)."""

    def __init__(
        self,
        work_dir: Path,
        job: str,
        *,
        alive: Callable[[int], bool] = pid_alive,
        pid: int | None = None,
        env: MutableMapping[str, str] | None = None,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.path = lock_path(work_dir)
        self.job = job
        self.alive = alive
        self.pid = os.getpid() if pid is None else pid
        self.env = os.environ if env is None else env
        self.clock = clock
        self.token = ""
        self.nested = False
        self._previous: str | None = None

    def __enter__(self) -> JobLock:
        inherited = self.env.get(TOKEN_ENV, "")
        if inherited:
            state = lock_state(self.path, self.alive)
            if state.status == "running" and state.token == inherited:
                self.nested = True  # our parent holds it for us
                return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_hex(16)
        owner = {
            "pid": self.pid,
            "host": socket.gethostname(),
            "started": self.clock().astimezone().isoformat(timespec="seconds"),
            "job": self.job,
            "token": self.token,
        }
        temp = self.path.with_name(f"{LOCK_NAME}.{self.pid}.{self.token[:8]}.tmp")
        temp.write_text(json.dumps(owner), encoding="utf-8")
        try:
            os.link(temp, self.path)
        except FileExistsError:
            raise JobLockError(refusal(self.path, lock_state(self.path, self.alive))) from None
        finally:
            temp.unlink(missing_ok=True)
        self._previous = self.env.get(TOKEN_ENV)
        self.env[TOKEN_ENV] = self.token
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.nested:
            return
        if self._previous is None:
            self.env.pop(TOKEN_ENV, None)
        else:
            self.env[TOKEN_ENV] = self._previous
        if lock_state(self.path, self.alive).token == self.token:  # still ours: remove it
            self.path.unlink(missing_ok=True)


def clear(path: Path, alive: Callable[[int], bool] = pid_alive) -> str:
    """Remove a STALE lock (never a running one). Returns what was removed."""
    state = lock_state(path, alive)
    if state.status == "free":
        raise JobLockError(f"There is no job lock to clear ({path}).")
    if state.status == "running":
        raise JobLockError(f"Not cleared: the job is still running: {state.detail}.")
    try:
        current: str | None = path.read_text(encoding="utf-8")
    except OSError:
        current = None  # cannot confirm it is the lock that was checked: never remove it
    if current is None or current != state.text:
        raise JobLockError("Not cleared: the lock changed while it was checked; look again.")
    path.unlink(missing_ok=True)
    return state.detail


def _work_dir() -> Path:
    override = os.environ.get(DIR_ENV)
    if override:
        return Path(override)
    from vienna_daily.core.config import load_config
    from vienna_daily.core.paths import build_paths

    return build_paths(load_config(), create=False).work_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.core.job_lock",
        description="Show, clear (stale only) or run a module under the heavy-job lock.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show the lock (exit 0: free)")
    sub.add_parser("clear", help="remove a STALE lock (never a running one)")
    run = sub.add_parser("run", help="run `python -m MODULE ARGS` holding the lock")
    run.add_argument("job", nargs="+", help="MODULE [ARGS...] (put -- before it)")
    args = parser.parse_args(argv)
    try:
        path = lock_path(_work_dir())
        if args.command == "status":
            state = lock_state(path)
            print(f"Job lock: {state.status}: {state.detail}")
            return 0 if state.status == "free" else 1
        if args.command == "clear":
            print(f"Cleared the stale job lock: {clear(path)}")
            return 0
        with JobLock(path.parent, " ".join(args.job)):
            command = [sys.executable, "-m", *args.job]
            return subprocess.run(command, check=False).returncode
    except JobLockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # e.g. a broken settings.yaml: plain words, exit 1
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
