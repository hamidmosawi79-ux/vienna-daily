"""One heavy job at a time: menu-job.lock, shared by every checkout of the repository.

Taken by the launcher menu (its heavy actions), `ingest --scan` (with or without --proxies) and
every devtools/run_detached job, so a job started in one place never runs heavy work next to
one started in another.

- WHERE: in the repository's common git folder (`.git`, the same for the main checkout and
  every `git worktree`), so a worktree job and the menu see the same lock. Outside a git
  checkout: the configured work_dir. VIENNA_DAILY_JOB_LOCK_DIR overrides both (the test suite
  uses it so that no test touches the real lock).
- The lock file appears complete in one step (a hard link to a finished temp file; on a drive
  without hard links, an exclusive create). It records the computer, start time, job, a
  random token and its HOLDERS: each process (id + start time) working under it.
- Nesting: while a lock is held, its token is in the environment (VIENNA_DAILY_JOB_TOKEN). A
  child the holder starts (the menu runs ingest) joins it as another holder instead of
  refusing, and leaves when it ends. The lock counts as RUNNING while ANY holder still runs:
  if the menu or a `job_lock run` wrapper is killed, the ingest it started keeps the lock.
- A process id that Windows gave to a new program is not taken for the old holder: the
  holder's process start time must match.
- A lock whose holders are all gone (a crash, a power cut) is STALE: it is reported, never
  removed automatically. A person checks that the job really ended, then clears it:
  `python -m vienna_daily.core.job_lock clear` (or the menu), which removes only a stale lock
  that is still the one that was checked. `clear --force` also removes a "running" lock, for
  a lock that can never end by itself (e.g. written under the computer's old name).
- A lock from another computer counts as running (its processes cannot be seen).

    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock status
    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock clear [--force]
    .venv\\Scripts\\python.exe -m vienna_daily.core.job_lock run -- MODULE [ARGS...]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

log = logging.getLogger("vienna_daily.core.job_lock")

LOCK_NAME = "menu-job.lock"
TOKEN_ENV = "VIENNA_DAILY_JOB_TOKEN"
DIR_ENV = "VIENNA_DAILY_JOB_LOCK_DIR"
RETRIES = 40  # a file another process is reading cannot be replaced or deleted on Windows
RETRY_SECONDS = 0.05


class JobLockError(Exception):
    """Another heavy job holds the lock, or a stale lock is left; the message says what to do."""


# ------------------------------------------------------------------------------ processes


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


def process_created(pid: int) -> str:
    """The process's start time as an opaque string ("" if it cannot be read)."""
    if pid <= 0:
        return ""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # query limited information
        if not handle:
            return ""
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return ""
            created = times[0]
            return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
        finally:
            kernel32.CloseHandle(handle)
    try:  # Linux: field 22 of /proc/<pid>/stat (start time in clock ticks since boot)
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


Alive = Callable[[int], bool]
Created = Callable[[int], str]


def holder_running(
    holder: Any, alive: Alive = pid_alive, created_of: Created = process_created
) -> bool:
    try:
        pid, created = int(holder["pid"]), str(holder.get("created", ""))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    if not alive(pid):
        return False
    now = created_of(pid) if created else ""
    return not (created and now and now != created)  # a reused id is another program


# ----------------------------------------------------------------------------- the file


def lock_dir(project_root: Path, fallback: Path) -> Path:
    """The folder of the lock (see the module docstring)."""
    override = os.environ.get(DIR_ENV)
    if override:
        return Path(override)
    dot_git = project_root / ".git"
    try:
        if dot_git.is_dir():
            return dot_git
        if dot_git.is_file():  # a worktree: "gitdir: <main>/.git/worktrees/<name>"
            gitdir = Path(dot_git.read_text(encoding="utf-8").split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = project_root / gitdir
            common = gitdir / "commondir"
            if common.is_file():
                target = Path(common.read_text(encoding="utf-8").strip())
                return (target if target.is_absolute() else gitdir / target).resolve()
            return gitdir
    except (OSError, IndexError):
        pass
    return fallback


def lock_path(folder: Path) -> Path:
    return folder / LOCK_NAME


@dataclass(frozen=True)
class LockState:
    status: str  # "free", "running" or "stale"
    detail: str
    text: str = ""  # the lock file's content, as read
    token: str = ""


def lock_state(
    path: Path, alive: Alive = pid_alive, created_of: Created = process_created
) -> LockState:
    """Read-only look at the lock."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return LockState("free", f"no lock at {path}")
    except OSError as exc:
        return LockState("stale", f"{path} cannot be read ({type(exc).__name__})")
    try:
        owner = json.loads(text)
        host, started = str(owner["host"]), str(owner["started"])
        job, token, holders = str(owner["job"]), str(owner["token"]), list(owner["holders"])
        pids = ", ".join(str(int(h["pid"])) for h in holders)
    except (ValueError, KeyError, TypeError):
        return LockState("stale", f"{path} is not a valid lock file", text)
    who = f"'{job}' (process {pids} on {host}, started {started})"
    if host != socket.gethostname():
        return LockState("running", f"{who}; another computer: assumed running", text, token)
    if any(holder_running(h, alive, created_of) for h in holders):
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


def _retry(action: Callable[[], object]) -> None:
    """Run `action`, retrying while Windows refuses because another process has the file
    open (PermissionError); the last failure is raised."""
    for attempt in range(RETRIES):
        try:
            action()
            return
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(RETRY_SECONDS)


def _create(path: Path, text: str, tag: str) -> bool:
    """Create the lock with its content in one step; False if it exists."""
    temp = path.with_name(f"{LOCK_NAME}.{tag}.tmp")
    temp.write_text(text, encoding="utf-8")
    try:
        os.link(temp, path)
        return True
    except FileExistsError:
        return False
    except OSError:  # no hard links on this drive (FAT, some network shares)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
        return True
    finally:
        temp.unlink(missing_ok=True)


def _rewrite(path: Path, owner: dict[str, Any], tag: str) -> None:
    """Replace the lock's content in one step (readers see the old or the new file)."""
    temp = path.with_name(f"{LOCK_NAME}.{tag}.tmp")
    temp.write_text(json.dumps(owner), encoding="utf-8")
    try:
        _retry(lambda: temp.replace(path))
    finally:
        temp.unlink(missing_ok=True)


# ------------------------------------------------------------------------------ the lock


class JobLock:
    """Hold the job lock for a `with` block (see the module docstring)."""

    def __init__(
        self,
        folder: Path,
        job: str,
        *,
        alive: Alive = pid_alive,
        created_of: Created = process_created,
        pid: int | None = None,
        env: MutableMapping[str, str] | None = None,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.path = lock_path(folder)
        self.job = job
        self.alive = alive
        self.created_of = created_of
        self.pid = os.getpid() if pid is None else pid
        self.env = os.environ if env is None else env
        self.clock = clock
        self.token = ""
        self.nested = False
        self._previous: str | None = None

    @property
    def holder(self) -> dict[str, Any]:
        return {"pid": self.pid, "created": self.created_of(self.pid)}

    def _state(self) -> LockState:
        return lock_state(self.path, self.alive, self.created_of)

    def __enter__(self) -> JobLock:
        inherited = self.env.get(TOKEN_ENV, "")
        if inherited:
            state = self._state()
            if state.status == "running" and state.token == inherited:
                owner = json.loads(state.text)
                owner["holders"].append(self.holder)  # our parent holds it: join
                _rewrite(self.path, owner, f"{self.pid}.join")
                self.token, self.nested = inherited, True
                return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_hex(16)
        owner = {
            "host": socket.gethostname(),
            "started": self.clock().astimezone().isoformat(timespec="seconds"),
            "job": self.job,
            "token": self.token,
            "holders": [self.holder],
        }
        if not _create(self.path, json.dumps(owner), f"{self.pid}.{self.token[:8]}"):
            raise JobLockError(refusal(self.path, self._state()))
        self._previous = self.env.get(TOKEN_ENV)
        self.env[TOKEN_ENV] = self.token
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            state = self._state()
            if state.token != self.token:
                return  # no longer ours (cleared by hand): leave it alone
            if self.nested:
                owner = json.loads(state.text)
                owner["holders"] = [h for h in owner["holders"] if h.get("pid") != self.pid]
                _rewrite(self.path, owner, f"{self.pid}.leave")
            else:
                _retry(lambda: self.path.unlink(missing_ok=True))
        except (OSError, ValueError) as error:  # never hide the job's own result
            log.warning("Could not release %s (%s); it will show as stale", self.path, error)
        finally:
            if not self.nested:
                if self._previous is None:
                    self.env.pop(TOKEN_ENV, None)
                else:
                    self.env[TOKEN_ENV] = self._previous


def clear(
    path: Path,
    alive: Alive = pid_alive,
    created_of: Created = process_created,
    force: bool = False,
) -> str:
    """Remove a STALE lock (a running one only with force). Returns what was removed."""
    state = lock_state(path, alive, created_of)
    if state.status == "free":
        raise JobLockError(f"There is no job lock to clear ({path}).")
    if state.status == "running" and not force:
        raise JobLockError(
            f"Not cleared: the job is still running: {state.detail}. (Only if you are sure it "
            "cannot be: clear --force.)"
        )
    # Move it aside first (one step), then check that it is the lock that was looked at: two
    # clears at once, or a new job taking the lock meanwhile, never lose a live lock.
    aside = path.with_name(f"{LOCK_NAME}.clearing-{secrets.token_hex(4)}")
    try:
        _retry(lambda: path.replace(aside))
    except FileNotFoundError:
        raise JobLockError("Not cleared: the lock is already gone; look again.") from None
    try:
        moved = aside.read_text(encoding="utf-8")
    except OSError:
        moved = None
    if moved != state.text:  # not the lock that was checked: put it back
        restored = moved is not None and _create(path, moved, f"restore.{aside.name[-8:]}")
        if restored:
            aside.unlink(missing_ok=True)
        where = "" if restored else f" (it is kept in {aside})"
        raise JobLockError(f"Not cleared: the lock changed while it was checked{where}; look again")
    aside.unlink(missing_ok=True)
    return state.detail


# --------------------------------------------------------------------------- command line


def _folder() -> Path:
    override = os.environ.get(DIR_ENV)
    if override:
        return Path(override)
    from vienna_daily.core.config import load_config
    from vienna_daily.core.paths import build_paths

    config = load_config()
    return lock_dir(config.project_root, build_paths(config, create=False).work_dir)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.core.job_lock",
        description="Show, clear (stale only) or run a module under the heavy-job lock.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show the lock (exit 0: free)")
    clear_parser = sub.add_parser("clear", help="remove a STALE lock")
    clear_parser.add_argument(
        "--force", action="store_true", help="also a 'running' lock that can never end"
    )
    run = sub.add_parser("run", help="run `python -m MODULE ARGS` holding the lock")
    run.add_argument("job", nargs="+", help="MODULE [ARGS...] (put -- before it)")
    args = parser.parse_args(argv)
    try:
        folder = _folder()
        path = lock_path(folder)
        if args.command == "status":
            state = lock_state(path)
            print(f"Job lock: {state.status}: {state.detail}")
            return 0 if state.status == "free" else 1
        if args.command == "clear":
            print(f"Cleared the job lock: {clear(path, force=args.force)}")
            return 0
        with JobLock(folder, " ".join(args.job)):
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
