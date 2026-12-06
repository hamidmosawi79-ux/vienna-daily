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
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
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


def proxy_rate(source_fps: float | None, max_fps: float) -> str | None:
    """The fps filter rate for a source faster than max_fps: the source rate divided by the
    smallest whole number that brings it to max_fps or below (119.88 -> 29.97, 59.94 -> 29.97,
    50 -> 25), so frames are dropped evenly and none is duplicated. None: keep the rate."""
    if not source_fps or source_fps <= max_fps + FPS_TOLERANCE:
        return None
    ntsc = round(source_fps * 1.001)  # 119.88 is really 120000/1001
    if abs(source_fps - ntsc * 1000 / 1001) < 0.005:
        base = Fraction(ntsc * 1000, 1001)
    else:
        base = Fraction(source_fps).limit_denominator(1000)
    rate = base / math.ceil(source_fps / max_fps - 1e-9)
    return f"{rate.numerator}/{rate.denominator}"


def qsv_supports(rotation: int) -> bool:
    """The qsv path handles no rotation and 180 degrees (checked against the CPU path on DJI
    footage); 90/270 stay on the CPU."""
    return rotation % 180 == 0


def proxy_width(source_size: tuple[int, int], height: int) -> int:
    """The even proxy width that keeps the source's aspect ratio (as scale=-2 does)."""
    width, source_height = source_size
    return max(2, round(width * height / source_height / 2) * 2)


def proxy_command(
    ffmpeg: str,
    source: Path,
    output: Path,
    settings: ProxySettings,
    has_audio: bool,
    source_fps: float | None = None,
    hwaccel: str | None = None,
    source_size: tuple[int, int] | None = None,
    rotation: int = 0,
) -> list[str]:
    """`source_fps` above settings.max_fps adds an fps filter first, so only the kept frames
    are scaled. `hwaccel`: decode with that method (None: the CPU). "qsv" keeps the frames on
    the GPU for the fps drop and the scale (vpp_qsv) and needs `source_size` (width, height);
    the others hand every decoded frame back to memory for the CPU filters.

    Rotation (the source's display matrix, degrees): the CPU path turns the pixels itself
    (ffmpeg autorotate) and writes no rotation tag. On the qsv path ffmpeg would only copy the
    tag, so a 180-degree source is turned on the GPU (transpose=reversal) and its tag is
    cleared (-display_rotation 0): the same pixels, no tag, as the CPU proxy. Other rotations
    are not supported on qsv (qsv_supports)."""
    gpu = hwaccel == "qsv"
    turn = gpu and rotation % 360 == 180
    if gpu and not qsv_supports(rotation):
        raise ValueError(f"hwaccel qsv does not handle a {rotation}-degree rotation")
    command = [
        ffmpeg,
        "-hide_banner",
        "-v",
        "error",
        *PROGRESS_ARGS,  # key=value progress on stdout (stall detection); stdin is a pipe
        "-y",
    ]
    if gpu:
        command += ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"]
        command += ["-display_rotation", "0"] if turn else []  # turned below instead
    elif hwaccel is not None:
        command += ["-hwaccel", hwaccel]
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
    filters = [f"fps={rate}"] if (rate := proxy_rate(source_fps, settings.max_fps)) else []
    if gpu:
        if source_size is None:
            raise ValueError("hwaccel qsv needs the source size")
        width = proxy_width(source_size, settings.height)
        # Scaled and made 8-bit (nv12) on the GPU; only the small frames come back.
        filters += [
            f"vpp_qsv=w={width}:h={settings.height}:format=nv12"
            + (":transpose=reversal" if turn else ""),
            "hwdownload",
            "format=nv12",
        ]
    else:
        filters += [f"scale=-2:{settings.height}"]  # keep aspect, even width
    filters += ["format=yuv420p"]  # 8-bit 4:2:0 for libx264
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


def proxy_problem(
    path: Path, source: MediaInfo, settings: ProxySettings, probe: Callable[[Path], MediaInfo]
) -> str | None:
    """Why the existing proxy at `path` does not match the spec, or None if it does: the proxy
    height, 8-bit, the source's duration and, for a source faster than max_fps, at most
    max_fps (proxies made before max_fps existed are faster and get rebuilt)."""
    try:
        info = probe(path)
    except ProbeError as exc:
        return f"unreadable ({exc})"
    if info.height != settings.height:
        return f"height {info.height}, not {settings.height}"
    if info.bit_depth != 8:
        return f"{info.bit_depth}-bit, not 8-bit"
    if abs(info.duration - source.duration) > max(1.0, 0.02 * source.duration):
        return f"duration {info.duration:.1f} s, source {source.duration:.1f} s"
    capped = proxy_rate(source.fps, settings.max_fps) is not None
    if capped and (info.fps or 0.0) > settings.max_fps + FPS_TOLERANCE:
        return f"{info.fps:g} fps, more than proxy.max_fps {settings.max_fps:g}"
    return None


def is_valid_proxy(
    path: Path, source: MediaInfo, settings: ProxySettings, probe: Callable[[Path], MediaInfo]
) -> bool:
    """True if `path` exists, is readable and matches the proxy spec (see proxy_problem)."""
    return path.is_file() and proxy_problem(path, source, settings, probe) is None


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
    notify: Callable[[str], None] | None = None,
    decoded: Callable[[str, str | None], None] | None = None,
) -> bool:
    """Make the proxy unless a valid one exists. Returns True if a new proxy was written.
    `hwaccel`: decode with that method; if that fails (encode error, stall or a proxy that
    fails its check), the clip is encoded again on the CPU. `notify` receives one line when an
    existing proxy is rebuilt (and why) or the CPU takes over. `decoded` receives, for a proxy
    that was made, the decoder used ("cpu" or the hwaccel) and the reason the CPU took over
    (None if it did not)."""

    def tell(message: str) -> None:
        log.warning(message)
        if notify is not None:
            notify(message)

    ensure_outside(output, sources)
    if output.is_file():
        problem = proxy_problem(output, info, settings, probe)
        if problem is None:
            return False
        tell(f"{source.name}: rebuilding the proxy ({problem})")
    partial = ensure_outside(output.with_name(output.stem + PARTIAL_SUFFIX), sources)
    tool = ffmpeg or find_tool("ffmpeg")
    fallback: str | None = None
    if hwaccel == "qsv" and not qsv_supports(info.rotation):
        hwaccel = None  # the CPU path rotates any angle (autorotate)
        fallback = f"qsv does not handle a {info.rotation}-degree rotation"
    size = (info.width, info.height)

    def attempt(method: str | None) -> None:
        command = proxy_command(
            tool, source, partial, settings, info.has_audio, info.fps, method, size, info.rotation
        )
        encode(command, source.name, settings.stall_minutes * 60)
        partial.replace(output)
        if not is_valid_proxy(output, info, settings, probe):
            _discard(output)
            raise ProxyError(f"The proxy for {source.name} failed its check and was removed")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            attempt(hwaccel)
        except ProxyError as exc:
            if hwaccel is None:
                raise
            _discard(partial)
            tell(f"{source.name}: {hwaccel} failed ({exc}); encoding on the CPU")
            fallback = f"{hwaccel} failed: {exc}"
            hwaccel = None
            try:
                attempt(None)
            except BaseException:
                if decoded is not None:  # the CPU failed too: keep why it was tried
                    decoded("cpu", fallback)
                raise
    except OSError as exc:  # folder, ffmpeg start or rename failed: this clip fails, not the run
        _discard(partial)
        raise ProxyError(f"Could not make the proxy for {source.name}: {exc}") from exc
    except BaseException:
        # ffmpeg failed or stalled, or the run was interrupted (Ctrl+C, SystemExit; the
        # encode has already stopped ffmpeg). Never leave a half-written proxy behind, then go
        # on raising.
        _discard(partial)
        raise
    if decoded is not None:
        decoded(hwaccel or "cpu", fallback)
    return True


def _discard(path: Path) -> None:
    """Best-effort delete. A failure here must never replace the error being handled; a
    partial file that survives is removed by remove_stale_partials() on the next run."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)
