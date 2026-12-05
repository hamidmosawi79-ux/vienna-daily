"""One real publish at a time: data/store/publish.lock, held for the whole publish run.

The lock file is created with an exclusive create (it never replaces an existing file) and
holds the owner's process id, computer name and start time. It is removed when the run ends,
also after an error. If it already exists, the run stops with PublishLockedError:
- the owner is still running on this computer: another publish is in progress;
- the owner is gone (a crash, a power cut) or the file is unreadable: a STALE lock. It is
  reported, never removed automatically: the crashed run may have left a publish.db row in
  `started`, and a person checks that (and the platform) before deleting the lock file.

A lock from another computer is treated as running (we cannot see its processes). A process
id that the system reused for another program also looks running: both refuse, never
publish twice. Dry runs take no lock (they touch nothing in data/store).
"""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType

from vienna_daily.publish.log import PublishError

LOCK_NAME = "publish.lock"


class PublishLockedError(PublishError):
    """Another publish holds the lock, or a stale lock is left from a crashed run."""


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
    """What is at the lock path: absent, held by a running process, or stale."""

    status: str  # "free", "running" or "stale"
    detail: str


def lock_state(path: Path, alive: Callable[[int], bool] = pid_alive) -> LockState:
    """Read-only look at the lock (doctor and the refusal message use it)."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return LockState("free", f"no lock at {path}")
    except OSError as exc:
        return LockState("stale", f"{path} cannot be read ({type(exc).__name__})")
    try:
        owner = json.loads(text)
        pid, host, started = int(owner["pid"]), str(owner["host"]), str(owner["started"])
    except (ValueError, KeyError, TypeError):
        return LockState("stale", f"{path} is not a valid lock file")
    who = f"process {pid} on {host}, started {started}"
    if host != socket.gethostname():
        return LockState("running", f"held by {who} (another computer: assumed running)")
    if alive(pid):
        return LockState("running", f"held by {who}")
    return LockState("stale", f"left by {who}, which is no longer running")


def _refusal(path: Path, state: LockState) -> str:
    if state.status == "running":
        return f"Another publish is running ({state.detail}). Try again when it has finished."
    return (
        f"Stale publish lock: {state.detail}. A publish probably crashed. Check publish.db "
        "for rows in 'started' and the platform for the upload, then delete the lock file "
        f"by hand: {path}"
    )


class PublishLock:
    """`with PublishLock(store_dir / LOCK_NAME): ...` holds the lock for the block."""

    def __init__(
        self,
        path: Path,
        clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        alive: Callable[[int], bool] = pid_alive,
    ) -> None:
        self.path = path
        self._clock = clock
        self._alive = alive
        self._held = False

    def __enter__(self) -> PublishLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        owner = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started": self._clock().isoformat(timespec="seconds"),
        }
        try:
            with self.path.open("x", encoding="utf-8") as handle:  # never replaces a file
                handle.write(json.dumps(owner))
        except OSError as exc:  # FileExistsError; on Windows a folder there: PermissionError
            if not (isinstance(exc, FileExistsError) or self.path.exists()):
                raise PublishError(
                    f"Cannot create the publish lock {self.path} ({type(exc).__name__})"
                ) from None
            raise PublishLockedError(
                _refusal(self.path, lock_state(self.path, self._alive))
            ) from None
        self._held = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._held:
            self.path.unlink(missing_ok=True)
            self._held = False
