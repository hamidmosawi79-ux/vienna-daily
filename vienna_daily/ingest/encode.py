"""Run one ffmpeg encode and stop it only if it makes NO progress for a while (Stage 5.6).

ffmpeg runs with `-progress pipe:1 -nostats`: every ~0.5 s it writes key=value lines to stdout
(out_time_us, total_size, ..., then progress=continue or progress=end). Progress means
out_time_us or total_size grew. There is no wall-clock limit: a slow encode that keeps moving
is never stopped. It fails only if nothing moved for `stall_seconds`.

Sleep is not a stall. Windows' monotonic clock keeps counting while the PC sleeps (a healthy
encode once "timed out" after 2 h of sleep). The loop checks every POLL_SECONDS; if two checks
are more than SLEEP_GAP_SECONDS apart, the process was suspended, so the stall timer restarts
(logged) instead of failing.

On a stall ffmpeg is asked to stop ("q" on stdin), killed if it has not exited after
STOP_WAIT_SECONDS, and a ProxyError names the clip and when it last made progress. The caller
deletes the partial output and still checks a finished proxy with ffprobe.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from typing import IO, Protocol

from vienna_daily.ingest.errors import ProxyError

# How often the stall timer is checked. Short, because on Windows a blocked queue.get() is not
# interrupted by Ctrl+C: cleanup can start at most this late (ffmpeg gets the Ctrl+C itself).
POLL_SECONDS = 1.0
SLEEP_GAP_SECONDS = 60.0  # two checks further apart than this: the PC slept (or was suspended)
STOP_WAIT_SECONDS = 10.0  # after "q", wait this long before killing ffmpeg
PROGRESS_ARGS = ("-progress", "pipe:1", "-nostats")
_EOF = None

log = logging.getLogger("vienna_daily.ingest.encode")


class Process(Protocol):
    """The parts of subprocess.Popen used here (text mode)."""

    stdin: IO[str] | None
    stdout: IO[str] | None
    stderr: IO[str] | None

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def kill(self) -> None: ...


Start = Callable[[Sequence[str]], Process]
Clock = Callable[[], float]  # seconds, monotonic
Wall = Callable[[], datetime]  # local time, for messages only


def start_ffmpeg(command: Sequence[str]) -> Process:
    return subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


class StallWatch:
    """Decides, from progress lines and a clock, whether an encode has stalled."""

    def __init__(self, stall_seconds: float, clock: Clock, wall: Wall, name: str) -> None:
        self.stall_seconds = stall_seconds
        self.clock, self.wall, self.name = clock, wall, name
        now = clock()
        self.last_check = now
        self.last_progress = now
        self.last_progress_wall = wall()
        self.out_time_us = -1
        self.total_size = -1
        self.ended = False

    def feed(self, line: str) -> None:
        key, _, value = line.strip().partition("=")
        if key == "progress" and value == "end":
            self.ended = True
        elif key in ("out_time_us", "total_size"):
            try:
                number = int(value)
            except ValueError:  # "N/A" before the first frame
                return
            if number > getattr(self, key):
                setattr(self, key, number)
                self.last_progress = self.clock()
                self.last_progress_wall = self.wall()

    def stalled(self) -> bool:
        """Called after every poll. True if nothing moved for stall_seconds."""
        now = self.clock()
        gap = now - self.last_check
        self.last_check = now
        if gap > SLEEP_GAP_SECONDS:
            log.warning(
                "%s: %.0f s between two checks (the PC slept or the process was suspended); "
                "stall timer restarted",
                self.name,
                gap,
            )
            self.last_progress = now
            return False
        return now - self.last_progress >= self.stall_seconds

    def position(self) -> str:
        if self.out_time_us < 0:
            return "before the first frame"
        seconds = self.out_time_us / 1_000_000
        return f"at {int(seconds // 60):02d}:{seconds % 60:04.1f} of the clip"


def _pump(stream: Iterable[str], lines: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            lines.put(line)
    finally:
        lines.put(_EOF)


def _keep_tail(stream: Iterable[str], tail: deque[str]) -> None:
    for line in stream:
        if line.strip():
            tail.append(line.strip())


def stop(process: Process) -> None:
    """Ask ffmpeg to stop ("q"); kill it if it has not exited after STOP_WAIT_SECONDS."""
    if process.stdin is not None:
        with contextlib.suppress(OSError, ValueError):  # stdin may already be closed
            process.stdin.write("q\n")
            process.stdin.flush()
        with contextlib.suppress(OSError, ValueError):
            process.stdin.close()
    try:
        process.wait(timeout=STOP_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg did not stop after %s s; killing it", STOP_WAIT_SECONDS)
        process.kill()
        process.wait()


def _stop_stalled(process: Process, watch: StallWatch, stall_seconds: float, name: str) -> None:
    stop(process)
    raise ProxyError(
        f"ffmpeg made no progress for {stall_seconds / 60:g} min on {name} "
        f"(last progress at {watch.last_progress_wall:%H:%M:%S}, {watch.position()}); stopped"
    )


def run_encode(
    command: Sequence[str],
    name: str,
    stall_seconds: float,
    start: Start = start_ffmpeg,
    clock: Clock = time.monotonic,
    wall: Wall = datetime.now,
    poll_seconds: float = POLL_SECONDS,
) -> None:
    """Run ffmpeg (`command` must contain PROGRESS_ARGS) until it ends. Raises ProxyError on
    a stall or a non-zero exit. On any other exception (Ctrl+C) ffmpeg is killed first."""
    process = start(command)
    if process.stdout is None or process.stderr is None:
        process.kill()
        process.wait()  # release the process (and its hold on the output file) now
        raise ProxyError(f"ffmpeg for {name} was started without output pipes")
    lines: queue.Queue[str | None] = queue.Queue()
    tail: deque[str] = deque(maxlen=20)
    readers = [
        threading.Thread(target=_pump, args=(process.stdout, lines), daemon=True),
        threading.Thread(target=_keep_tail, args=(process.stderr, tail), daemon=True),
    ]
    for reader in readers:
        reader.start()
    watch = StallWatch(stall_seconds, clock, wall, name)
    finished = False
    try:
        while not finished:
            try:
                line = lines.get(timeout=poll_seconds)
                while line is not _EOF:
                    watch.feed(line)
                    line = lines.get_nowait()
                finished = True  # stdout closed: ffmpeg is exiting
            except queue.Empty:
                pass
            if not finished and watch.stalled():
                _stop_stalled(process, watch, stall_seconds, name)
        # stdout is closed; ffmpeg should exit at once. Still bounded by the stall check, so a
        # process that hangs on exit cannot hang ingest.
        while True:
            try:
                code = process.wait(timeout=poll_seconds)
                break
            except subprocess.TimeoutExpired:
                if watch.stalled():
                    _stop_stalled(process, watch, stall_seconds, name)
    finally:
        if process.poll() is None:  # interrupted (Ctrl+C) or an error above: never leave it
            process.kill()
            process.wait()
    for reader in readers:
        reader.join(timeout=STOP_WAIT_SECONDS)
    if code != 0:
        raise ProxyError(f"ffmpeg failed for {name}: {tail[-1] if tail else 'no output'}")
    if not watch.ended:
        log.warning("%s: ffmpeg exited 0 without progress=end", name)
