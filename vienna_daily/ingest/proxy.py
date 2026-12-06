"""Small 8-bit H.264 proxies for shot selection: data/work/proxies/<fingerprint>.mp4.

The source is only an ffmpeg *input*. The output path is checked to be outside every source
folder, ffmpeg writes to <fingerprint>.partial.mp4 first and the file is renamed only after
it is complete, so a half-written proxy is never taken for a valid one. If the run is stopped
mid-encode (Ctrl+C, a killed parent), the partial file is removed before the stop goes on, and
remove_stale_partials() clears any left by a run that was killed too hard to clean up.

There is no wall-clock limit: ingest.encode stops ffmpeg only if it makes no progress for
proxy.stall_minutes (config/ingest.yaml), and a sleeping PC does not count as a stall.

HDR (HLG/PQ) and 10-bit sources are simply converted to 8-bit yuv420p without tone mapping.
That is fine here: proxies are only used to choose shots, never for the final video.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from vienna_daily.contracts import MediaInfo
from vienna_daily.ingest.encode import PROGRESS_ARGS, run_encode
from vienna_daily.ingest.errors import ProbeError, ProxyError
from vienna_daily.ingest.probe import find_tool
from vienna_daily.ingest.safety import ensure_outside
from vienna_daily.ingest.settings import ProxySettings

# (command, clip name, stall seconds): runs the encode, raises ProxyError on failure.
Encode = Callable[[list[str], str, float], None]

PARTIAL_SUFFIX = ".partial.mp4"
FPS_TOLERANCE = 0.5  # frame rates are rationals (29.97, 30000/1001): compare with a margin

log = logging.getLogger("vienna_daily.ingest.proxy")


def proxy_path(proxies_dir: Path, fingerprint: str) -> Path:
    return proxies_dir / f"{fingerprint}.mp4"


def remove_stale_partials(proxies_dir: Path) -> list[Path]:
    """Delete half-written proxies left by an earlier run. Returns the removed paths."""
    if not proxies_dir.is_dir():
        return []
    stale = sorted(proxies_dir.glob(f"*{PARTIAL_SUFFIX}"))
    for path in stale:
        path.unlink(missing_ok=True)
    return stale


def proxy_command(
    ffmpeg: str,
    source: Path,
    output: Path,
    settings: ProxySettings,
    has_audio: bool,
    source_fps: float | None = None,
    hwaccel: str | None = None,
) -> list[str]:
    """`source_fps` above settings.max_fps adds an fps filter (before the scale, so only the
    kept frames are scaled). `hwaccel`: decode with that method (None: the CPU)."""
    command = [
        ffmpeg,
        "-hide_banner",
        "-v",
        "error",
        *PROGRESS_ARGS,  # key=value progress on stdout (stall detection); stdin is a pipe
        "-y",
    ]
    if hwaccel is not None:
        command += ["-hwaccel", hwaccel]  # decoded frames come back to memory for the filters
    command += [
        "-i",
        str(source),
        # The first real video stream ("V" skips attached pictures such as DJI thumbnails),
        # plus the first audio stream if there is one. Data streams (DJI djmd/dbgi, timecode)
        # are not mapped.
        "-map",
        "0:V:0",
    ]
    if has_audio:
        command += ["-map", "0:a:0"]
    filters = (
        [f"fps={settings.max_fps:g}"]
        if (source_fps or 0.0) > settings.max_fps + FPS_TOLERANCE
        else []
    )
    filters += [f"scale=-2:{settings.height}", "format=yuv420p"]  # keep aspect, even width, 8-bit
    command += [
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-preset",
        settings.preset,
        "-crf",
        str(settings.crf),
        "-pix_fmt",
        "yuv420p",
    ]
    command += ["-c:a", "aac", "-b:a", settings.audio_bitrate] if has_audio else ["-an"]
    command += [
        "-map_metadata",
        "-1",  # no container metadata in proxies (no GPS/location tags either)
        "-movflags",
        # +faststart rewrites the file after the last frame, with no progress lines meanwhile
        # (seconds for a proxy). It counts toward the stall time: keep stall_minutes >= 1.
        "+faststart",
        str(output),
    ]
    return command


def is_valid_proxy(
    path: Path, source: MediaInfo, settings: ProxySettings, probe: Callable[[Path], MediaInfo]
) -> bool:
    """True if `path` exists, is readable, has the proxy height, at most max_fps and the
    source's duration. (Proxies made before max_fps existed are faster and get rebuilt.)"""
    if not path.is_file():
        return False
    try:
        info = probe(path)
    except ProbeError:
        return False
    tolerance = max(1.0, 0.02 * source.duration)
    return (
        info.height == settings.height
        and info.bit_depth == 8
        and (info.fps or 0.0) <= settings.max_fps + FPS_TOLERANCE  # unknown: not checked
        and abs(info.duration - source.duration) <= tolerance
    )


def build_proxy(
    source: Path,
    info: MediaInfo,
    output: Path,
    settings: ProxySettings,
    sources: Sequence[Path],
    probe: Callable[[Path], MediaInfo],
    encode: Encode = run_encode,
    ffmpeg: str | None = None,
    hwaccel: str | None = None,
) -> bool:
    """Make the proxy unless a valid one exists. Returns True if a new proxy was written.
    `hwaccel`: decode with that method; if that encode fails, the clip is encoded again on
    the CPU (logged)."""
    ensure_outside(output, sources)
    if is_valid_proxy(output, info, settings, probe):
        return False
    partial = ensure_outside(output.with_name(output.stem + PARTIAL_SUFFIX), sources)
    tool = ffmpeg or find_tool("ffmpeg")
    stall = settings.stall_minutes * 60

    def command(method: str | None) -> list[str]:
        return proxy_command(tool, source, partial, settings, info.has_audio, info.fps, method)

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            encode(command(hwaccel), source.name, stall)
        except ProxyError as exc:
            if hwaccel is None:
                raise
            log.warning("%s: %s decode failed (%s); encoding on the CPU", source.name, hwaccel, exc)
            _discard(partial)
            encode(command(None), source.name, stall)
        partial.replace(output)
    except OSError as exc:  # folder, ffmpeg start or rename failed: this clip fails, not the run
        _discard(partial)
        raise ProxyError(f"Could not make the proxy for {source.name}: {exc}") from exc
    except BaseException:
        # ffmpeg failed or stalled, or the run was interrupted (Ctrl+C, SystemExit; the
        # encode has already stopped ffmpeg). Never leave a half-written proxy behind, then go
        # on raising.
        _discard(partial)
        raise
    if not is_valid_proxy(output, info, settings, probe):
        _discard(output)
        raise ProxyError(f"The proxy for {source.name} failed its check and was removed")
    return True


def _discard(path: Path) -> None:
    """Best-effort delete. A failure here must never replace the error being handled; a
    partial file that survives is removed by remove_stale_partials() on the next run."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)
