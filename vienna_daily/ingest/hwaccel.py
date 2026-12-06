"""Choose how proxies decode their source: a hardware decoder or the CPU (proxy performance).

proxy.hwaccel in config/ingest.yaml:
- "none": the CPU.
- a method name (d3d11va, qsv, cuda, d3d12va): that method, no measuring.
- "auto": once per run, a SAMPLE_SECONDS decode of one real clip is timed with the CPU and with
  every method this ffmpeg lists (`ffmpeg -hwaccels`) that ingest knows. The fastest one that
  decodes cleanly wins; every timing is logged. A method that fails, or that ffmpeg silently
  replaced by the CPU (it then warns about the hwaccel), is not used.

Whatever is chosen, a clip whose hardware encode fails is encoded again on the CPU
(ingest.proxy.build_proxy): the CPU is always the fallback.
"""

from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from vienna_daily.core.media_tools import Runner
from vienna_daily.ingest.settings import HWACCELS

SAMPLE_SECONDS = 5
SAMPLE_TIMEOUT = 120.0  # seconds; a sample decode that takes longer counts as failed
CPU = "cpu"  # the name used in logs and timings for decoding without a hwaccel

log = logging.getLogger("vienna_daily.ingest.hwaccel")


def available(ffmpeg: str, run: Runner = subprocess.run) -> tuple[str, ...]:
    """The methods in HWACCELS that this ffmpeg build lists, in HWACCELS order."""
    try:
        result = run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            capture_output=True,
            timeout=SAMPLE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ()
    if result.returncode != 0:
        return ()
    listed = set(result.stdout.decode("utf-8", errors="replace").split())
    return tuple(method for method in HWACCELS if method in listed)


def decode_command(ffmpeg: str, clip: Path, method: str | None) -> list[str]:
    """Decode the first SAMPLE_SECONDS of the clip's first video stream and discard it."""
    command = [ffmpeg, "-hide_banner", "-v", "warning", "-nostdin"]
    if method is not None:
        command += ["-hwaccel", method]
    return [
        *command,
        "-t",
        str(SAMPLE_SECONDS),
        "-i",
        str(clip),
        "-map",
        "0:V:0",
        "-f",
        "null",
        "-",
    ]


def measure(
    ffmpeg: str,
    clip: Path,
    method: str | None,
    run: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
) -> float | None:
    """Seconds for the sample decode, or None if it failed or fell back to the CPU."""
    name = method or CPU
    started = clock()
    try:
        result = run(
            decode_command(ffmpeg, clip, method),
            capture_output=True,
            timeout=SAMPLE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.info("hwaccel %s: sample decode failed (%s)", name, exc)
        return None
    elapsed = clock() - started
    errors = result.stderr.decode("utf-8", errors="replace").strip()
    fell_back = method is not None and any(
        word in errors.lower() for word in ("hwaccel", "failed", "error")
    )
    if result.returncode != 0 or fell_back:
        last = errors.splitlines()[-1] if errors else f"exit code {result.returncode}"
        log.info("hwaccel %s: not usable (%s)", name, last)
        return None
    log.info("hwaccel %s: %.2f s for a %d s sample", name, elapsed, SAMPLE_SECONDS)
    return elapsed


def choose(
    setting: str,
    ffmpeg: str,
    sample: Path,
    run: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
) -> str | None:
    """The hwaccel to use for this run (None: the CPU). See the module docstring."""
    if setting == "none":
        return None
    if setting != "auto":
        return setting
    timings: dict[str | None, float] = {}
    for method in (None, *available(ffmpeg, run)):
        seconds = measure(ffmpeg, sample, method, run, clock)
        if seconds is not None:
            timings[method] = seconds
    if not timings:
        log.warning("hwaccel auto: no sample decode worked on %s; using the CPU", sample.name)
        return None
    best = min(timings, key=lambda method: timings[method])
    log.info("hwaccel auto: chose %s (measured on %s)", best or CPU, sample.name)
    return best
