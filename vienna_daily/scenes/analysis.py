"""Stage 6b: shot candidates and their measures, from the 540p proxies only (docs/PLAN.md,
Stage 6). The sources are never read here; render (Stage 7) reads them.

All times are seconds from the start of the proxy's video (its first timestamp is
taken as 0, also when the file starts later). Per clip, three ffmpeg passes over the
proxy (each limited to the clip's usable area, e.g.
without the dashboard):
- scene cuts: `select=gt(scene,T)` at the proxy's full frame rate;
- frames sampled at `analysis.sample_fps`, gray: sharpness (variance of the Laplacian),
  brightness (mean luma), clipped share (pixels crushed black or blown white) and motion (mean
  absolute difference to the previous sample);
- the audio's momentary loudness (EBU R128, 400 ms) every 100 ms, if the clip has audio.

These RAW measures are cached per clip in <work_dir>/scenes/ (rebuildable), keyed by
everything they depend on: the analysis, numpy, OpenCV and face-model versions, the sample
rate, the scene threshold, the usable area and the proxy file itself. Candidates and scores
are derived from the cache each time (pure functions below), so changing the windows or the
weights never needs a new analysis.

Candidates: the parts between cuts. A part longer than `window_seconds` is split into
windows of that length every `window_step_seconds` (dashcam footage has few cuts); parts
shorter than `min_shot_seconds` are dropped. No candidate crosses a cut.

Scores, each 0..1 (higher is better), from the medians over the candidate's samples:
- sharpness: log scale, SHARP_FULL (at 540p) and above is 1;
- brightness: 1 at mean luma BRIGHT_BEST, falling to 0 at 0 and 1, times (1 - clipped share);
- motion: 0 when parked (below MOTION_PARKED) or shaking (above MOTION_SHAKE), 1 inside
  MOTION_GOOD, linear in between.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.scenes import UsableArea
from vienna_daily.core.media_tools import Runner, find_tool, tool_version
from vienna_daily.scenes.faces import versions
from vienna_daily.scenes.settings import Analysis, Scoring

CACHE_VERSION = 1  # the layout of the cache file
SHARP_FULL = 400.0  # Laplacian variance at 540p that counts as fully sharp
BRIGHT_BEST = 0.45  # mean luma (0..1) that scores 1
CLIP_LOW, CLIP_HIGH = 8, 247  # 8-bit luma at or beyond these counts as crushed / blown
MOTION_PARKED, MOTION_GOOD, MOTION_SHAKE = 0.004, (0.015, 0.08), 0.25  # mean abs diff, 0..1
SILENCE_LUFS = -70.0  # the absolute gate of EBU R128: quieter blocks are not counted
TIMEOUT = 3600.0  # seconds for one ffmpeg pass over a proxy
REPLACE_TRIES = 40

_PTS = re.compile(r"pts_time:\s*([0-9.]+)")
_R128 = re.compile(r"\bt:\s*([0-9.]+)\s+TARGET:.*?\bM:\s*(-?[0-9.]+|-?inf|nan)")


class AnalysisError(Exception):
    """A proxy could not be analysed; the message says which and why."""


# ------------------------------------------------------------------------------- the cache


class ClipMeasures(BaseModel):
    """The raw measures of one clip's proxy (the cache file)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cache_version: int = CACHE_VERSION
    key: str
    clip: str
    fingerprint: str
    proxy: str
    duration: float
    sample_fps: float
    box: tuple[int, int, int, int]  # the usable area in proxy pixels (x, y, w, h)
    # (time, sharpness, brightness, clipped share, motion); motion of the first sample is 0
    samples: list[tuple[float, float, float, float, float]]
    cuts: list[float]
    loudness: list[tuple[float, float]] | None  # (time, momentary LUFS); None: no audio


@dataclass(frozen=True)
class Tools:
    """ffmpeg / ffprobe and how they are run (tests pass fakes)."""

    ffmpeg: str
    ffprobe: str
    run: Runner = subprocess.run
    popen: Callable[..., Any] = subprocess.Popen
    version: str = ""  # ffmpeg's version (part of the cache key)

    @classmethod
    def find(cls) -> Tools:
        ffmpeg = find_tool("ffmpeg")
        return cls(ffmpeg, find_tool("ffprobe"), version=tool_version("ffmpeg", path=ffmpeg))


def cache_key(
    clip: ClipRecord, proxy: Path, analysis: Analysis, usable: UsableArea, tools: Tools
) -> str:
    """Everything the raw measures depend on."""
    stat = proxy.stat()
    parts = {
        "cache": CACHE_VERSION,
        "versions": versions(),
        "clip": clip.path,  # two identical files in two folders: two entries
        "fingerprint": clip.fingerprint,
        "proxy": [proxy.name, stat.st_size, stat.st_mtime_ns],
        "ffmpeg": tools.version,  # scene scores and loudness may change between versions
        "clipped": [CLIP_LOW, CLIP_HIGH],
        "sample_fps": analysis.sample_fps,
        "scene_threshold": analysis.scene_threshold,
        "usable": usable.model_dump(mode="json"),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _cache_file(cache_dir: Path, clip: ClipRecord) -> Path:
    where = hashlib.sha256(clip.path.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{Path(clip.path).stem}-{clip.fingerprint[:12]}-{where}.json"


def load_cached(cache_dir: Path, clip: ClipRecord, key: str) -> ClipMeasures | None:
    path = _cache_file(cache_dir, clip)
    try:
        cached = ClipMeasures.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing or unreadable: analyse again (the cache is rebuildable)
    return cached if cached.key == key else None


def save_cached(cache_dir: Path, clip: ClipRecord, measures: ClipMeasures) -> Path:
    path = _cache_file(cache_dir, clip)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    temp.write_text(measures.model_dump_json(), encoding="utf-8")
    try:
        for attempt in range(REPLACE_TRIES):  # readers see the old or the new file
            try:
                temp.replace(path)
                break
            except PermissionError:  # Windows: another process has the file open
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(0.05)
    finally:
        temp.unlink(missing_ok=True)
    return path


# --------------------------------------------------------------------------- ffmpeg passes


def proxy_size(proxy: Path, tools: Tools) -> tuple[int, int]:
    result = tools.run(
        [tools.ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(proxy)],
        capture_output=True, check=False, timeout=60,
    )  # fmt: skip
    text = result.stdout.decode("utf-8", "replace").strip()
    match = re.fullmatch(r"(\d+),(\d+)", text)
    if result.returncode != 0 or match is None:
        raise AnalysisError(f"ffprobe cannot read the size of {proxy}")
    return int(match[1]), int(match[2])


def _crop(box: tuple[int, int, int, int]) -> str:
    x, y, w, h = box
    return f"crop={w}:{h}:{x}:{y}"


def scene_cuts(
    proxy: Path, threshold: float, box: tuple[int, int, int, int], tools: Tools
) -> list[float]:
    """Times (s) where a new scene starts, in the usable area."""
    result = tools.run(
        [tools.ffmpeg, "-v", "error", "-nostdin", "-i", str(proxy), "-map", "0:v:0", "-an",
         "-vf", f"setpts=PTS-STARTPTS,{_crop(box)},select='gt(scene,{threshold})',"
                "metadata=print:file=-",
         "-f", "null", "-"],
        capture_output=True, check=False, timeout=TIMEOUT,
    )  # fmt: skip
    if result.returncode != 0:
        raise AnalysisError(f"scene detection failed on {proxy}: {_last_line(result.stderr)}")
    return [float(m[1]) for m in _PTS.finditer(result.stdout.decode("utf-8", "replace"))]


def loudness(proxy: Path, tools: Tools) -> list[tuple[float, float]]:
    """(time, momentary loudness in LUFS) every 100 ms; silence is -inf/-120 and gated later."""
    result = tools.run(
        [tools.ffmpeg, "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-i", str(proxy),
         "-map", "0:a:0", "-vn", "-af", "ebur128=framelog=info", "-f", "null", "-"],
        capture_output=True, check=False, timeout=TIMEOUT,
    )  # fmt: skip
    if result.returncode != 0:
        raise AnalysisError(f"loudness measurement failed on {proxy}: {_last_line(result.stderr)}")
    found = []
    for match in _R128.finditer(result.stderr.decode("utf-8", "replace")):
        value = float(match[2])
        found.append((float(match[1]), value if math.isfinite(value) else -math.inf))
    return found


def sampled_frames(
    proxy: Path, fps: float, box: tuple[int, int, int, int], tools: Tools
) -> Generator[np.ndarray, None, None]:
    """Gray frames of the usable area, `fps` per second, streamed (never all in memory).
    The frames become gray BEFORE the crop: cropping yuv420 to an odd size silently rounds it
    to an even one (found in testing: a 383-row crop gave 382 rows)."""
    _, _, w, h = box
    size = w * h
    # ffmpeg's messages go to a temp file, not a pipe: a pipe nobody reads while the frames
    # are read fills up on a damaged proxy and blocks ffmpeg (and so this loop) for ever.
    with tempfile.TemporaryFile() as errors:
        process = tools.popen(
            [tools.ffmpeg, "-v", "error", "-nostdin", "-i", str(proxy), "-map", "0:v:0", "-an",
             "-vf", f"setpts=PTS-STARTPTS,fps={fps},format=gray,{_crop(box)}",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            stdout=subprocess.PIPE, stderr=errors,
        )  # fmt: skip
        timed_out = threading.Event()

        def stop() -> None:  # a hung ffmpeg is stopped after TIMEOUT
            timed_out.set()
            process.kill()

        timer = threading.Timer(TIMEOUT, stop)
        timer.daemon = True
        timer.start()
        left_over = 0
        finished = False
        try:
            while True:
                data = process.stdout.read(size)
                if len(data) < size:
                    left_over = len(data)
                    break
                yield np.frombuffer(data, np.uint8).reshape(h, w)
            finished = True
        finally:
            timer.cancel()
            if not finished and process.poll() is None:
                process.kill()  # the caller stopped early (an error, or it had enough)
            process.stdout.close()
            code = process.wait()
        if timed_out.is_set():
            raise AnalysisError(f"frame sampling of {proxy} timed out after {TIMEOUT:.0f} s")
        if code != 0:
            errors.seek(0)
            raise AnalysisError(f"frame sampling failed on {proxy}: {_last_line(errors.read())}")
    if left_over:  # the frames are not w x h: every measure would be shifted
        raise AnalysisError(f"frame sampling of {proxy} returned frames of an unexpected size")


def _last_line(data: bytes | str) -> str:
    text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "no message"


# ------------------------------------------------------------------------------ measures


def measure(
    frames: Iterable[np.ndarray], fps: float
) -> list[tuple[float, float, float, float, float]]:
    """(time, sharpness, brightness, clipped share, motion) per sampled gray frame."""
    found = []
    previous: np.ndarray | None = None
    for index, frame in enumerate(frames):
        sharpness = float(cv2.Laplacian(frame, cv2.CV_64F).var())
        brightness = float(frame.mean()) / 255.0
        clipped = float(np.count_nonzero((frame <= CLIP_LOW) | (frame >= CLIP_HIGH))) / frame.size
        motion = 0.0
        if previous is not None:
            diff = cv2.absdiff(frame, previous)
            motion = float(diff.mean()) / 255.0
        found.append((round(index / fps, 3), sharpness, brightness, clipped, motion))
        previous = frame
    return found


def analyse(
    clip: ClipRecord,
    analysis: Analysis,
    usable: UsableArea,
    cache_dir: Path,
    tools: Tools,
) -> ClipMeasures:
    """The clip's raw measures, from the cache when it is still valid."""
    if clip.status != "ok" or clip.info is None:
        raise AnalysisError(f"{clip.name} is not a usable clip (status {clip.status})")
    if clip.proxy_status != "ok" or not clip.proxy_path:
        raise AnalysisError(f"{clip.name} has no valid proxy (run ingest --scan --proxies)")
    proxy = Path(clip.proxy_path)
    if not proxy.is_file():
        raise AnalysisError(f"the proxy of {clip.name} is missing: {proxy}")
    key = cache_key(clip, proxy, analysis, usable, tools)
    cached = load_cached(cache_dir, clip, key)
    if cached is not None:
        return cached
    width, height = proxy_size(proxy, tools)
    box = usable.box(width, height)
    if box[2] < 16 or box[3] < 16:
        raise AnalysisError(f"the usable area of {clip.name} is too small: {box}")
    measures = ClipMeasures(
        key=key,
        clip=clip.path,
        fingerprint=clip.fingerprint,
        proxy=str(proxy),
        duration=clip.info.duration,
        sample_fps=analysis.sample_fps,
        box=box,
        samples=measure(
            sampled_frames(proxy, analysis.sample_fps, box, tools), analysis.sample_fps
        ),
        cuts=scene_cuts(proxy, analysis.scene_threshold, box, tools),
        loudness=loudness(proxy, tools) if clip.info.has_audio else None,
    )
    save_cached(cache_dir, clip, measures)
    return measures


# ---------------------------------------------------------------------------- candidates


def windows(
    duration: float, cuts: Sequence[float], analysis: Analysis
) -> list[tuple[float, float]]:
    """(start, end) of every candidate (see the module docstring)."""
    edges = [0.0, *sorted(c for c in cuts if 0.0 < c < duration), duration]
    found: list[tuple[float, float]] = []
    for start, end in pairwise(edges):
        length = end - start
        if length < analysis.min_shot_seconds:
            continue
        if length <= analysis.window_seconds:
            found.append((round(start, 3), round(end, 3)))
            continue
        at = start
        while at + analysis.window_seconds <= end + 1e-9:
            found.append((round(at, 3), round(at + analysis.window_seconds, 3)))
            at += analysis.window_step_seconds
    return found


def sharpness_score(value: float) -> float:
    return min(1.0, math.log1p(max(value, 0.0)) / math.log1p(SHARP_FULL))


def brightness_score(mean: float, clipped: float) -> float:
    spread = BRIGHT_BEST if mean <= BRIGHT_BEST else 1.0 - BRIGHT_BEST
    return max(0.0, 1.0 - abs(mean - BRIGHT_BEST) / spread) * (1.0 - min(1.0, clipped))


def motion_score(value: float) -> float:
    low, high = MOTION_GOOD
    if value <= MOTION_PARKED or value >= MOTION_SHAKE:
        return 0.0
    if value < low:
        return (value - MOTION_PARKED) / (low - MOTION_PARKED)
    if value > high:
        return (MOTION_SHAKE - value) / (MOTION_SHAKE - high)
    return 1.0


def shot_loudness(
    found: Sequence[tuple[float, float]] | None, start: float, end: float
) -> float | None:
    """Mean loudness (power average of the momentary values, gated at -70 LUFS) of a window;
    None if the clip has no audio. A silent window is SILENCE_LUFS."""
    if found is None:
        return None
    powers = [10 ** (lufs / 10) for t, lufs in found if start <= t < end and lufs > SILENCE_LUFS]
    if not powers:
        return SILENCE_LUFS
    return round(10 * math.log10(sum(powers) / len(powers)), 1)


@dataclass(frozen=True)
class Candidate:
    """A possible shot with its measures and part scores (faces come in 6c)."""

    clip: str
    start: float
    end: float
    sharpness: float  # medians over the candidate's samples
    brightness: float
    clipped: float
    motion: float
    sharpness_score: float
    brightness_score: float
    motion_score: float
    audio_lufs: float | None

    def total(self, scoring: Scoring, face_penalty: float = 0.0) -> float:
        """Weighted mean of the part scores minus the weighted face penalty."""
        weights = scoring.sharpness + scoring.brightness + scoring.motion
        if weights <= 0:
            return 0.0
        good = (
            scoring.sharpness * self.sharpness_score
            + scoring.brightness * self.brightness_score
            + scoring.motion * self.motion_score
        )
        return round((good - scoring.face_penalty * face_penalty) / weights, 4)


def candidates(measures: ClipMeasures, analysis: Analysis) -> list[Candidate]:
    """Every candidate of one clip, in time order."""
    found = []
    for start, end in windows(measures.duration, measures.cuts, analysis):
        # Motion needs a previous sample inside the window: the first one compares across.
        inside = [s for s in measures.samples if start <= s[0] < end]
        if len(inside) < 2:
            continue
        sharp = median(s[1] for s in inside)
        bright = median(s[2] for s in inside)
        clipped = median(s[3] for s in inside)
        motion = median(s[4] for s in inside[1:])
        found.append(
            Candidate(
                clip=measures.clip,
                start=start,
                end=end,
                sharpness=round(sharp, 2),
                brightness=round(bright, 4),
                clipped=round(clipped, 4),
                motion=round(motion, 5),
                sharpness_score=round(sharpness_score(sharp), 4),
                brightness_score=round(brightness_score(bright, clipped), 4),
                motion_score=round(motion_score(motion), 4),
                audio_lufs=shot_loudness(measures.loudness, start, end),
            )
        )
    return found
