"""Choose how proxies decode their source: a hardware decoder or the CPU (proxy performance).

proxy.hwaccel in config/ingest.yaml:
- "none": the CPU.
- a method name (d3d11va, qsv, cuda, d3d12va): that method, no measuring.
- "auto": once per proxy run, the real proxy pipeline (decode, fps, scale, libx264) is timed on
  the first SAMPLE_SECONDS of one clip, on the CPU and with every method this ffmpeg lists
  (`ffmpeg -hwaccels`) that ingest knows. The fastest one that works cleanly wins; every timing
  is logged. A method that fails, or that ffmpeg replaced by something else (FALLBACK_SIGNS in
  its warnings), is not used. The file is read once before timing, so the first method does
  not pay for a cold cache.

qsv keeps the frames on the GPU (ingest.proxy.proxy_command); on this project's PC (Intel UHD
770 + AMD RX 570) that is several times faster than the CPU for DJI 4K 119.88 fps HEVC.
Whatever is chosen, a clip whose hardware encode fails is encoded again on the CPU
(ingest.proxy.build_proxy): the CPU is always the fallback.
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from vienna_daily.contracts import MediaInfo
from vienna_daily.core.media_tools import Runner
from vienna_daily.ingest.proxy import proxy_command, qsv_supports
from vienna_daily.ingest.settings import HWACCELS, ProxySettings

SAMPLE_SECONDS = 5
SAMPLE_TIMEOUT = 120.0  # seconds; a sample that takes longer counts as failed
CPU = "cpu"  # the name used in logs for decoding without a hwaccel
# ffmpeg's messages when a hwaccel could not be used as asked (lower case).
FALLBACK_SIGNS = (
    "failed setup for format",
    "hwaccel initialisation returned error",
    "defaulting hwaccel_output_format",
    "device creation failed",
    "failed to initialise",
    "no device available",
)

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


def sample_command(
    ffmpeg: str,
    clip: Path,
    info: MediaInfo,
    settings: ProxySettings,
    method: str | None,
    output: Path,
) -> list[str]:
    """The real proxy command for the first SAMPLE_SECONDS, with warnings shown."""
    command = proxy_command(
        ffmpeg,
        clip,
        output,
        settings,
        info.has_audio,
        info.fps,
        method,
        (info.width, info.height),
        info.rotation,
    )
    command[command.index("-v") + 1] = "warning"
    return [*command[:-1], "-t", str(SAMPLE_SECONDS), command[-1]]


def warm_up_command(ffmpeg: str, clip: Path) -> list[str]:
    """Read the sample once (stream copy, no decode) so every timing starts with a warm cache."""
    return [
        *(ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-t", str(SAMPLE_SECONDS)),
        *("-i", str(clip), "-map", "0:V:0", "-c", "copy", "-f", "null", "-"),
    ]


def measure(
    command: list[str],
    method: str | None,
    run: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
) -> float | None:
    """Seconds for the sample, or None if it failed or ffmpeg did not use the method."""
    name = method or CPU
    started = clock()
    try:
        result = run(
            command,
            capture_output=True,
            stdin=subprocess.DEVNULL,  # a key press (or a parent's pipe) must not reach ffmpeg
            timeout=SAMPLE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.info("hwaccel %s: sample failed (%s)", name, exc)
        return None
    elapsed = clock() - started
    warnings = result.stderr.decode("utf-8", errors="replace").strip()
    sign = next((s for s in FALLBACK_SIGNS if s in warnings.lower()), None)
    if result.returncode != 0 or (method is not None and sign is not None):
        last = warnings.splitlines()[-1] if warnings else f"exit code {result.returncode}"
        log.info("hwaccel %s: not usable (%s)", name, last)
        return None
    log.info("hwaccel %s: %.2f s for a %d s sample", name, elapsed, SAMPLE_SECONDS)
    return elapsed


def demanding(clips: Mapping[Path, MediaInfo]) -> Path:
    """The sample clip for "auto": the most pixels per second, preferring clips that every
    method can take (a 90-degree clip would leave qsv out of the measurement)."""
    usable = [clip for clip, info in clips.items() if qsv_supports(info.rotation)] or list(clips)
    return max(usable, key=lambda c: clips[c].width * clips[c].height * (clips[c].fps or 0))


def choose(
    setting: str,
    ffmpeg: str,
    sample: Path,
    info: MediaInfo,
    settings: ProxySettings,
    run: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
    report: dict[str, float | None] | None = None,
) -> str | None:
    """The hwaccel to use for this run (None: the CPU). See the module docstring. With "auto",
    `report` (if given) receives each method's sample seconds (None: not usable)."""
    if setting == "none":
        return None
    if setting != "auto":
        return setting
    methods = [m for m in available(ffmpeg, run) if m != "qsv" or qsv_supports(info.rotation)]
    timings: dict[str | None, float] = {}
    with tempfile.TemporaryDirectory(prefix="vienna-hwaccel-") as folder:
        output = Path(folder) / "sample.mp4"
        # Only a cache warm-up: the timings below report real problems.
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            run(
                warm_up_command(ffmpeg, sample),
                capture_output=True,
                timeout=SAMPLE_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
        for method in (None, *methods):
            command = sample_command(ffmpeg, sample, info, settings, method, output)
            seconds = measure(command, method, run, clock)
            if report is not None:
                report[method or CPU] = None if seconds is None else round(seconds, 2)
            if seconds is not None:
                timings[method] = seconds
    if not timings:
        log.warning("hwaccel auto: no sample worked on %s; using the CPU", sample.name)
        return None
    best = min(timings, key=lambda method: timings[method])
    log.info("hwaccel auto: chose %s (measured on %s)", best or CPU, sample.name)
    return best
