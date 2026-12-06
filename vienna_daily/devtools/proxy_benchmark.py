"""Time proxy encodes before/after the proxy performance change, on real clips (read only).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.proxy_benchmark --seconds 120

For each source clip (default: every clip in config/ingest.yaml's source folder) it encodes the
first SECONDS twice and times both:
- before: the CPU, the source frame rate (the proxy spec before this change);
- after: the configured spec (proxy.max_fps, proxy.hwaccel; "auto" is measured once, on the
  first clip).
It prints x realtime for each and an estimate for rebuilding every proxy in full. Outputs go to
--out (default <project>-bench, outside the project); sources are only read, and nothing in
data/ (clips.db, proxies) is touched.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from vienna_daily.contracts import MediaInfo
from vienna_daily.core import ConfigError, load_config
from vienna_daily.ingest import hwaccel
from vienna_daily.ingest.encode import run_encode
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.probe import find_tool, probe_file
from vienna_daily.ingest.proxy import Encode, proxy_command, qsv_supports
from vienna_daily.ingest.safety import ensure_outside, list_source_files
from vienna_daily.ingest.settings import ProxySettings, load_ingest_settings

Choose = Callable[[str, str, Path, MediaInfo, ProxySettings], str | None]
BEFORE = "before"
AFTER = "after"


@dataclass(frozen=True)
class Timing:
    clip: str
    mode: str  # BEFORE or AFTER
    decode: str  # "cpu" or the hwaccel
    encoded: float  # seconds of video encoded
    wall: float  # seconds it took
    full_duration: float  # the whole clip, seconds
    fps: float  # the output's frame rate

    @property
    def realtime(self) -> float:
        return self.encoded / self.wall if self.wall > 0 else 0.0

    @property
    def full_estimate(self) -> float:
        """Seconds to encode the whole clip at this speed."""
        return self.full_duration / self.realtime if self.realtime > 0 else 0.0


def segment_command(command: list[str], seconds: float) -> list[str]:
    """The proxy command limited to the first `seconds` of output."""
    return [*command[:-1], "-t", f"{seconds:g}", command[-1]]


def time_one(
    ffmpeg: str,
    clip: Path,
    info: MediaInfo,
    settings: ProxySettings,
    method: str | None,
    mode: str,
    output: Path,
    seconds: float,
    probe: Callable[[Path], MediaInfo],
    encode: Encode = run_encode,
    clock: Callable[[], float] = time.monotonic,
) -> Timing:
    output.unlink(missing_ok=True)
    size = (info.width, info.height)
    command = proxy_command(
        ffmpeg, clip, output, settings, info.has_audio, info.fps, method, size, info.rotation
    )
    started = clock()
    encode(segment_command(command, seconds), clip.name, settings.stall_minutes * 60)
    wall = clock() - started
    made = probe(output)
    return Timing(
        clip.name, mode, method or "cpu", made.duration, wall, info.duration, made.fps or 0.0
    )


def run_benchmark(
    clips: Sequence[Path],
    settings: ProxySettings,
    out_dir: Path,
    seconds: float,
    sources: Sequence[Path],
    probe: Callable[[Path], MediaInfo],
    project_root: Path,
    choose: Choose = hwaccel.choose,
    encode: Encode = run_encode,
    clock: Callable[[], float] = time.monotonic,
    ffmpeg: str | None = None,
) -> list[Timing]:
    """Before/after timings per clip. A clip that fails is reported and skipped."""
    ensure_outside(out_dir / "x.mp4", [*sources, project_root])
    out_dir.mkdir(parents=True, exist_ok=True)
    tool = ffmpeg or find_tool("ffmpeg")
    infos = {clip: probe(clip) for clip in clips}
    method = None
    if infos:  # measured on the most demanding clip, as ingest does
        sample = max(infos, key=lambda c: infos[c].width * infos[c].height * (infos[c].fps or 0))
        method = choose(settings.hwaccel, tool, sample, infos[sample], settings)
    before = replace(settings, max_fps=10_000.0)  # no fps cap: the old spec (CPU, native fps)
    timings = []
    for number, clip in enumerate(clips, 1):
        after = method if method != "qsv" or qsv_supports(infos[clip].rotation) else None
        for spec, used, mode in ((before, None, BEFORE), (settings, after, AFTER)):
            output = out_dir / f"{number:02d}_{clip.stem}.{mode}.mp4"  # unique per clip
            try:
                timing = time_one(
                    tool, clip, infos[clip], spec, used, mode, output, seconds, probe, encode, clock
                )
            except IngestError as exc:
                print(f"{clip.name:<36} {mode:<6} FAILED: {exc}")
                continue
            print(
                f"{timing.clip:<36} {mode:<6} {timing.decode:<8} {timing.fps:6.2f} fps  "
                f"{timing.wall:7.1f} s for {timing.encoded:5.1f} s  "
                f"{timing.realtime:5.2f}x realtime"
            )
            timings.append(timing)
    return timings


def summary(timings: Sequence[Timing]) -> list[str]:
    lines = []
    for mode in (BEFORE, AFTER):
        total = sum(t.full_estimate for t in timings if t.mode == mode)
        lines.append(f"full rebuild, {mode}: about {total / 60:,.0f} min ({total / 3600:.1f} h)")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.proxy_benchmark",
        description="Time proxy encodes before/after on the first SECONDS of real clips.",
    )
    parser.add_argument("clips", nargs="*", type=Path, help="default: every source clip")
    parser.add_argument("--seconds", type=float, default=120.0, help="seconds per clip")
    parser.add_argument("--out", type=Path, help="output folder (default <project>-bench)")
    args = parser.parse_args(argv)
    # Show the auto choice's timings (ingest.hwaccel logs them at INFO).
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("vienna_daily.ingest.hwaccel").setLevel(logging.INFO)
    try:
        config = load_config()
        settings = load_ingest_settings()
        root = config.project_root
        out_dir = args.out or root.parent / f"{root.name}-bench"
        clips = args.clips or list_source_files(settings.sources, settings.extensions)
        timings = run_benchmark(
            clips,
            settings.proxy,
            out_dir,
            args.seconds,
            settings.sources,
            probe=lambda p: probe_file(p, settings.probe_timeout),
            project_root=root,
        )
    except (ConfigError, IngestError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for line in summary(timings):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
