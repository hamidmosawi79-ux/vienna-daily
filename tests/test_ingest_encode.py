"""ingest.encode: stall detection for ffmpeg (Stage 5.6). A fake ffmpeg and a fake clock; no
real encode. One test runs a tiny Python script as the "ffmpeg" to cover the real pipes."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.ingest import encode
from vienna_daily.ingest.encode import StallWatch, run_encode, start_ffmpeg
from vienna_daily.ingest.errors import ProxyError
from vienna_daily.ingest.proxy import proxy_command
from vienna_daily.ingest.settings import ProxySettings

WALL = datetime(2026, 12, 6, 14, 30, 5)
STALL = 600.0  # 10 min


class FakeClock:
    """Monotonic seconds; `step` is added on every read unless set to 0."""

    def __init__(self, step: float = 0.0) -> None:
        self.now = 0.0
        self.step = step
        self.jumps: dict[int, float] = {}  # read number -> extra seconds (a sleep)
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        self.now += self.step + self.jumps.get(self.reads, 0.0)
        return self.now


def progress(out_time_us: int, size: int, state: str = "continue") -> list[str]:
    return [f"out_time_us={out_time_us}\n", f"total_size={size}\n", f"progress={state}\n"]


# ------------------------------------------------------------------- StallWatch (pure logic)


def watch(clock: FakeClock, stall: float = STALL) -> StallWatch:
    return StallWatch(stall, clock, lambda: WALL, "a.MP4")


def test_steady_progress_never_stalls() -> None:
    clock = FakeClock()
    w = watch(clock)
    for second in range(1, 3600):
        clock.now = float(second)
        for line in progress(second * 1_000_000, second * 1000):
            w.feed(line)
        assert not w.stalled()


def test_slow_but_moving_never_stalls() -> None:
    clock = FakeClock()
    w = watch(clock)
    for step in range(1, 50):  # one small step every 9.5 min, checks every 5 s in between
        for _ in range(114):
            clock.now += 5.0
            assert not w.stalled()
        w.feed(f"out_time_us={step}\n")


def test_no_progress_stalls_after_exactly_n() -> None:
    clock = FakeClock()
    w = watch(clock)
    w.feed("out_time_us=5000000\n")
    for _ in range(119):  # 119 checks x 5 s = 595 s
        clock.now += 5.0
        assert not w.stalled()
    clock.now += 5.0  # 600 s
    assert w.stalled()
    assert w.position() == "at 00:05.0 of the clip"


def test_repeated_values_and_na_are_not_progress() -> None:
    clock = FakeClock()
    w = watch(clock, stall=10.0)
    w.feed("out_time_us=N/A\n")
    w.feed("total_size=N/A\n")
    assert w.position() == "before the first frame"
    w.feed("out_time_us=1000\n")
    clock.now = 10.0
    w.feed("out_time_us=1000\n")  # same value: not progress
    w.feed("progress=continue\n")
    w.feed("bitrate=12kbits/s\n")
    assert w.stalled()


def test_a_sleep_gap_restarts_the_timer(caplog: pytest.LogCaptureFixture) -> None:
    clock = FakeClock()
    w = watch(clock)
    for t in range(5, 300, 5):  # regular checks up to 5 min, no progress
        clock.now = float(t)
        assert not w.stalled()
    clock.now = 300.0 + 2 * 3600  # the PC slept 2 h
    with caplog.at_level(logging.WARNING, "vienna_daily.ingest.encode"):
        assert not w.stalled()
    assert "PC slept" in caplog.text and "stall timer restarted" in caplog.text
    for _ in range(119):  # still no progress after waking: fails only after N more
        clock.now += 5.0
        assert not w.stalled()
    clock.now += 5.0
    assert w.stalled()


def test_progress_end_is_recorded() -> None:
    w = watch(FakeClock())
    w.feed("progress=continue\n")
    assert not w.ended
    w.feed("progress=end\n")
    assert w.ended


# ------------------------------------------------------------------- run_encode, fake ffmpeg


class FakeStream:
    def __init__(self, lines: Sequence[str], until: threading.Event | None = None) -> None:
        self.lines, self.until = list(lines), until

    def __iter__(self) -> Iterator[str]:
        yield from self.lines
        if self.until is not None:
            self.until.wait(10)  # a hung ffmpeg: no more output until it is stopped


class FakeStdin:
    def __init__(self, process: FakeProcess) -> None:
        self.process, self.written = process, ""

    def write(self, text: str) -> int:
        self.written += text
        return len(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        if self.process.obeys_q and "q" in self.written:
            self.process.exit(255)


class FakeProcess:
    """A fake ffmpeg: prints `lines` on stdout, `errors` on stderr. hang=True keeps stdout
    open (no progress) until it is stopped; obeys_q=False ignores the "q" request."""

    def __init__(
        self,
        lines: Sequence[str] = (),
        errors: Sequence[str] = (),
        code: int = 0,
        hang: bool = False,
        obeys_q: bool = True,
    ) -> None:
        self.exited = threading.Event()
        self.code: int | None = None if hang else code
        if not hang:
            self.exited.set()
        self.obeys_q = obeys_q
        self.killed = False
        self.stdin = FakeStdin(self)
        self.stdout = FakeStream(lines, self.exited if hang else None)
        self.stderr = FakeStream(errors)
        self.command: list[str] = []

    def exit(self, code: int) -> None:
        self.code = code
        self.exited.set()

    def poll(self) -> int | None:
        return self.code if self.exited.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if not self.exited.is_set() and timeout is not None:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        self.exited.wait(10)
        assert self.code is not None
        return self.code

    def kill(self) -> None:
        self.killed = True
        self.exit(-9)


def run(process: FakeProcess, clock: FakeClock, stall: float = STALL) -> None:
    def start(command: Sequence[str]) -> FakeProcess:
        process.command = list(command)
        return process

    run_encode(
        ["ffmpeg", "-progress", "pipe:1"],
        "a.MP4",
        stall,
        start=start,  # type: ignore[arg-type]  # FakeProcess: a structural stand-in
        clock=clock,
        wall=lambda: WALL,
        poll_seconds=0.001,
    )


def test_progress_end_finishes_ok() -> None:
    process = FakeProcess(progress(1_000_000, 10) + progress(2_000_000, 20, "end"))
    run(process, FakeClock())
    assert not process.killed and process.stdin.written == ""


def test_exit_zero_without_end_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, "vienna_daily.ingest.encode"):
        run(FakeProcess(progress(1, 1)), FakeClock())
    assert "without progress=end" in caplog.text


def test_a_failing_ffmpeg_gives_a_clear_error() -> None:
    failing = FakeProcess(errors=["warning\n", "\n", "Conversion failed!\n"], code=1)
    with pytest.raises(ProxyError, match=r"ffmpeg failed for a\.MP4: Conversion failed!"):
        run(failing, FakeClock())
    with pytest.raises(ProxyError, match=r"ffmpeg failed for a\.MP4: no output"):
        run(FakeProcess(code=1), FakeClock())


def test_a_stall_stops_ffmpeg_and_names_the_clip() -> None:
    process = FakeProcess(progress(83_400_000, 999), hang=True)
    with pytest.raises(ProxyError) as caught:
        run(process, FakeClock(step=5.0), stall=60.0)
    message = str(caught.value)
    assert "no progress for 1 min on a.MP4" in message
    assert "last progress at 14:30:05" in message and "at 01:23.4 of the clip" in message
    assert process.stdin.written == "q\n" and not process.killed  # stopped cleanly


def test_a_stall_kills_ffmpeg_if_it_ignores_q() -> None:
    process = FakeProcess(hang=True, obeys_q=False)
    with pytest.raises(ProxyError, match="no progress"):
        run(process, FakeClock(step=5.0), stall=60.0)
    assert process.stdin.written == "q\n" and process.killed


def test_a_sleep_during_the_encode_is_not_a_failure() -> None:
    # The clock jumps 2 h between two checks while the encode is otherwise fine.
    clock = FakeClock(step=1.0)
    clock.jumps[3] = 7200.0
    process = FakeProcess(progress(1_000_000, 10) + progress(2_000_000, 20, "end"))
    run(process, clock, stall=60.0)
    assert not process.killed


def test_an_interruption_kills_ffmpeg() -> None:
    process = FakeProcess(hang=True)

    class Interrupting(FakeClock):
        def __call__(self) -> float:
            if self.reads >= 3:
                raise KeyboardInterrupt
            return super().__call__()

    with pytest.raises(KeyboardInterrupt):
        run(process, Interrupting(step=1.0))
    assert process.killed


def test_a_process_without_pipes_is_refused() -> None:
    process = FakeProcess()
    process.stdout = None  # type: ignore[assignment]  # simulate a misconfigured start
    with pytest.raises(ProxyError, match="without output pipes"):
        run(process, FakeClock())
    assert process.killed


# ------------------------------------------------------------------- real pipes (no ffmpeg)


SCRIPT = (
    "import sys\n"
    "for i in range(1, 4):\n"
    "    print(f'out_time_us={i * 1000000}', flush=True)\n"
    "    print(f'total_size={i * 100}', flush=True)\n"
    "    print('progress=continue', flush=True)\n"
    "print('progress=end', flush=True)\n"
    "print('a warning', file=sys.stderr)\n"
    "if len(sys.argv) > 1: print('Conversion failed!', file=sys.stderr); sys.exit(1)\n"
)


def test_real_pipes_with_a_stand_in_process() -> None:
    run_encode([sys.executable, "-c", SCRIPT], "a.MP4", STALL, start=start_ffmpeg)
    with pytest.raises(ProxyError, match=r"ffmpeg failed for a\.MP4: Conversion failed!"):
        run_encode([sys.executable, "-c", SCRIPT, "fail"], "a.MP4", STALL, start=start_ffmpeg)


def test_the_constants_fit_together() -> None:
    assert encode.SLEEP_GAP_SECONDS > 5 * encode.POLL_SECONDS
    assert encode.PROGRESS_ARGS == ("-progress", "pipe:1", "-nostats")


def test_a_hang_after_stdout_closes_is_still_a_stall() -> None:
    # stdout ends (EOF) but the process never exits: bounded by the stall check.
    process = FakeProcess(progress(1, 1), hang=True)
    process.stdout = FakeStream(progress(1, 1))  # EOF at once, process still running
    with pytest.raises(ProxyError, match="no progress for 1 min"):
        run(process, FakeClock(step=5.0), stall=60.0)
    assert process.stdin.written == "q\n"


def test_a_sleep_during_a_hang_delays_but_does_not_prevent_the_stall(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock(step=5.0)
    clock.jumps[6] = 7200.0  # the PC slept 2 h during the hang
    process = FakeProcess(hang=True)
    with (
        caplog.at_level(logging.WARNING, "vienna_daily.ingest.encode"),
        pytest.raises(ProxyError, match="no progress for 1 min"),
    ):
        run(process, clock, stall=60.0)
    assert "stall timer restarted" in caplog.text
    assert clock.now >= 7200.0 + 60.0  # failed only 1 min after waking, not at once


STDIN_SCRIPT = (
    "import sys\n"
    "print('out_time_us=1000000', flush=True)\n"
    "print('progress=continue', flush=True)\n"
    "line = sys.stdin.readline()\n"  # hangs with no progress until it is told to stop
    "sys.exit(0 if line.strip() == 'q' else 7)\n"
)


def test_q_reaches_a_real_process_through_its_stdin() -> None:
    clock = FakeClock(step=10.0)  # 10 s per check: a 30 s stall time passes quickly
    with pytest.raises(ProxyError, match=r"no progress for 0\.5 min"):
        run_encode(
            [sys.executable, "-c", STDIN_SCRIPT],
            "a.MP4",
            30.0,
            start=start_ffmpeg,
            clock=clock,
            wall=lambda: WALL,
            poll_seconds=0.05,
        )


# ------------------------------------------------------------------- real ffmpeg (CI: required)

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
REQUIRED = os.environ.get("VIENNA_REQUIRE_FFMPEG") == "1"


def test_a_real_ffmpeg_encode_reports_progress_and_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The real `-progress pipe:1` output is parsed and progress=end finishes the encode."""
    if not HAVE_FFMPEG:
        if REQUIRED:
            pytest.fail("VIENNA_REQUIRE_FFMPEG=1 but ffmpeg is not on PATH")
        pytest.skip("ffmpeg not available")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=320x180:rate=25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    watches: list[StallWatch] = []

    class Recording(StallWatch):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            watches.append(self)

    monkeypatch.setattr(encode, "StallWatch", Recording)
    settings = ProxySettings(height=90, crf=30, preset="ultrafast", audio_bitrate="96k")
    out = tmp_path / "proxy.partial.mp4"
    with caplog.at_level(logging.WARNING, "vienna_daily.ingest.encode"):
        run_encode(proxy_command("ffmpeg", clip, out, settings, has_audio=False), "clip.mp4", 60.0)
    (watch,) = watches
    assert watch.ended  # progress=end was read
    assert watch.out_time_us >= 1_900_000  # about 2 s of video encoded
    assert watch.total_size > 0
    assert "without progress=end" not in caplog.text
    assert out.stat().st_size > 0
