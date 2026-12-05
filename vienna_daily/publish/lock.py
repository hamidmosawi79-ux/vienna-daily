"""One real publish at a time: data/store/publish.lock, held for the whole publish run.

The lock file is created with an exclusive create (it never replaces an existing file) and
holds the owner's process id, computer name and start time. It is removed when the run ends,
also after an error. If it already exists, the run stops with PublishLockedError:
- the owner is still running on this computer: another publish is in progress;
- the owner is gone (a crash, a power cut) or the file is unreadable: a STALE lock. It is
  reported, never removed automatically: the crashed run may have left a publish.db row in
  `started`, and a person checks that (and the platform) before deleting the lock file.

A lock from another computer is treated as running (we cannot see its processes). A process
id that the system reused for another program also looks running, and so does an empty or
unreadable lock younger than YOUNG_SECONDS (a run that is writing it): all of them refuse,
never publish twice. A run removes the lock at its end only if the file still holds what it
wrote. Dry runs take no lock (they touch nothing in data/store).
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType

from vienna_daily.publish.log import PublishError

LOCK_NAME = "publish.lock"
# An empty or unreadable lock younger than this is taken as being written by a run that just
# started (create and write are two steps), not as stale.
YOUNG_SECONDS = 60.0
CLOCK_TOLERANCE = 5.0  # seconds a fresh file's time may be ahead of time.time()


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
    """What is at the lock path: absent, held by a running process, or stale."""

    status: str  # "free", "running" or "stale"
    detail: str


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return float("inf")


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
        age = _age(path)
        # A time clearly in the future (clock skew) counts as old; a few seconds ahead is the
        # file system's own timestamp rounding on a lock just written.
        if -CLOCK_TOLERANCE <= age < YOUNG_SECONDS:
            return LockState("running", f"{path} is being created ({age:.0f} s old)")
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
        self._content = ""

    def __enter__(self) -> PublishLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        owner = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started": self._clock().isoformat(timespec="seconds"),
            "token": uuid.uuid4().hex,  # tells this run's lock from any later one
        }
        content = json.dumps(owner)
        try:
            handle = self.path.open("x", encoding="utf-8")  # never replaces a file
        except OSError as exc:  # FileExistsError; on Windows a folder there: PermissionError
            if not (isinstance(exc, FileExistsError) or self.path.exists()):
                raise PublishError(
                    f"Cannot create the publish lock {self.path} ({type(exc).__name__})"
                ) from None
            raise PublishLockedError(
                _refusal(self.path, lock_state(self.path, self._alive))
            ) from None
        # The file is ours now: if writing it fails, remove it again (else it would look
        # like a lock left by a crash and block every later run).
        try:
            with handle:
                handle.write(content)
        except OSError as exc:
            with contextlib.suppress(OSError):  # if this fails too, it turns stale in 60 s
                self.path.unlink(missing_ok=True)
            raise PublishError(
                f"Cannot write the publish lock {self.path} ({type(exc).__name__})"
            ) from None
        self._held, self._content = True, content
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Remove the lock only if it is still the one this run wrote (a person may have
        deleted it and another run taken it meanwhile)."""
        if not self._held:
            return
        self._held = False
        try:
            if self.path.read_text(encoding="utf-8") != self._content:
                return  # not ours any more: leave it
        except OSError:
            return
        self.path.unlink(missing_ok=True)
