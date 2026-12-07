"""Stage 6b: shot candidates and their measures, from the 540p proxies only (docs/PLAN.md,
Stage 6). The sources are never read here; render (Stage 7) reads them.

All times are seconds from the start of the proxy's video (its first timestamp is
taken as 0, also when the file starts later). Per clip, three ffmpeg passes over the
proxy (each limited to the clip's usable area, e.g.
without the dashboard):
- scene cuts: `select=gt(scene,T)` at the proxy's full frame rate;
- frames sampled at `analysis.sample_fps`, gray: sharpness (variance of the Laplacian) and
  motion (mean absolute difference to the previous sample);
- the same frames' RAW luma (the Y plane, before any conversion to RGB, which would expand
  limited range and clip the super-whites): brightness (mean luma, 0 = black, 1 = white of
  the proxy's colour range), crushed share and blown share (see settings.Exposure);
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
- sharpness: log scale, 0 at SHARP_LOW and below, 1 at SHARP_FULL (at 540p) and above;
- brightness: 1 at mean luma BRIGHT_BEST, falling to 0 at BRIGHT_BEST +- BRIGHT_SPREAD;
- exposure: from the MEAN crushed and blown shares over the samples (a short glare counts):
  1 up to exposure.penalty_from, linear to 0 at the exclude share; above it the candidate
  is `overexposed` and never used;
- motion: 0 when parked (below MOTION_PARKED) or shaking (above MOTION_SHAKE), 1 inside
  MOTION_GOOD, linear in between.
The total: the weighted mean of the parts minus the weighted face penalty, then mapped by
scoring.calibration (piecewise linear, monotone: it spreads the totals, it never reorders
them). The curves and the anchors were calibrated on the 2026-11/12 day footage (Stage 6
fix b): 10th percentile ~0.3, median ~0.6, 90th ~0.9.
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
from pydantic import BaseModel, ConfigDict, model_validator

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.scenes import UsableArea
from vienna_daily.core.media_tools import Runner, find_tool, tool_version
from vienna_daily.render.detectors import PersonDetector
from vienna_daily.scenes.faces import create_detector, face_boxes, versions
from vienna_daily.scenes.settings import Analysis, Exposure, Faces, People, Scoring

CACHE_VERSION = 7  # the layout of the cache file (6: the look hash; 7: people per sample)
PEOPLE_VERSION = 1  # person detection on the proxy (part of the cache key)
PROFILE_BINS = 64  # columns of the horizontal profiles (where the crop goes)
# A pixel that changes by at least this much (of 255) between two samples counts as fast
# motion (roadside objects rushing past, usually blurred); it counts AGAINST a crop position.
FAST_DIFF = 40
SHARP_LOW, SHARP_FULL = 60.0, 1200.0  # Laplacian variance at 540p: scores 0 .. 1
BRIGHT_BEST, BRIGHT_SPREAD = 0.45, 0.2  # mean luma (0..1) that scores 1; 0 this far away
LIMITED_CODES = 219.0  # 8-bit limited range: black 16, white 235
# The sun (or a strong light) in frame, on the raw luma (0..1 of the range), radii in pixels of
# a 960-wide frame (scaled to the real width): a round, saturated core (mean within SUN_CORE_R
# at least SUN_CORE), bright in EVERY direction just around it (each of 8 sectors of the ring
# SUN_CORE_R..2xSUN_CORE_R at least SUN_RING: a halo, not the edge of a bright sky), fading by
# at least SUN_DROP by SUN_FAR_R..2xSUN_FAR_R (the glare); not within SUN_CORE_R*2 of an edge.
# Fitted on the 2026-11/12 footage: all 8 shots the lead marked as sun/flare are flagged in
# 9-12 of their 12 samples, bright overcast sky and white facades in at most 1.
SUN_CORE, SUN_RING, SUN_DROP = 0.98, 0.85, 0.2
SUN_CORE_R, SUN_FAR_R = 8, 64
SUN_PEAKS = 5  # the brightest local maxima looked at per frame
# The look of a frame for near-duplicates: a difference hash of the usable area's raw luma,
# LOOK_SIZE x LOOK_SIZE bits (is each cell brighter than its left neighbour?), as hex.
LOOK_SIZE = 16
DEFAULT_EXPOSURE = Exposure()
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
    # (time, sharpness, brightness, crushed + blown share, motion); motion of the first
    # sample is 0
    samples: list[tuple[float, float, float, float, float]]
    # per sample (crushed share, blown share) of the raw luma; None: not measured (tests)
    exposure: list[tuple[float, float]] | None = None
    sun: list[int] | None = None  # per sample 1: the sun in frame (sun_in_frame); None: tests
    looks: list[str] | None = None  # per sample the look hash (look_hash); None: tests
    color_range: str = "tv"  # the proxy's colour range as ffprobe reports it
    # per sample, across the usable width in PROFILE_BINS columns: where the edges are
    # (shares summing to 1), and how much of each column moves fast (0..1; the first sample
    # has no motion: all 0); and the faces found (x, y, w, h as fractions of the usable area)
    edges: list[list[float]]
    fast: list[list[float]]
    faces: list[list[tuple[float, float, float, float]]]
    face_confidence: float | None  # the detector's threshold; None: faces were not looked for
    # per sample the people found (x, y, w, h as fractions of the usable area); None: not
    # looked for (tests, or a planner without people settings)
    people: list[list[tuple[float, float, float, float]]] | None = None

    @model_validator(mode="after")
    def _one_entry_per_sample(self) -> ClipMeasures:
        if not len(self.samples) == len(self.edges) == len(self.fast) == len(self.faces):
            raise ValueError("samples, edges, fast and faces must have one entry per sample")
        if self.exposure is not None and len(self.exposure) != len(self.samples):
            raise ValueError("exposure must have one entry per sample")
        if self.sun is not None and len(self.sun) != len(self.samples):
            raise ValueError("sun must have one entry per sample")
        if self.looks is not None and len(self.looks) != len(self.samples):
            raise ValueError("looks must have one entry per sample")
        if self.people is not None and len(self.people) != len(self.samples):
            raise ValueError("people must have one entry per sample")
        return self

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
    clip: ClipRecord,
    proxy: Path,
    analysis: Analysis,
    usable: UsableArea,
    tools: Tools,
    faces: Faces | None = None,
    exposure: Exposure = DEFAULT_EXPOSURE,
    people: People | None = None,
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
        "exposure_margins": [exposure.shadow_margin, exposure.highlight_margin],
        "profiles": [PROFILE_BINS, FAST_DIFF],
        "face_confidence": None if faces is None else faces.min_confidence,
        "people": None if people is None else [PEOPLE_VERSION, people.min_confidence],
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


def color_range(proxy: Path, tools: Tools) -> str:
    """The video stream's colour range ("tv", "pc", or "unknown"/"" when not tagged)."""
    result = tools.run(
        [tools.ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=color_range", "-of", "csv=p=0", str(proxy)],
        capture_output=True, check=False, timeout=60,
    )  # fmt: skip
    if result.returncode != 0:
        raise AnalysisError(f"ffprobe cannot read the colour range of {proxy}")
    return result.stdout.decode("utf-8", "replace").strip().lower()


@dataclass(frozen=True)
class Levels:
    """8-bit luma codes of black and white in a colour range."""

    black: float
    white: float

    @classmethod
    def of(cls, color_range: str) -> Levels:
        """Full range only when tagged so; untagged YUV video is limited range."""
        return cls(0.0, 255.0) if color_range in ("pc", "jpeg") else cls(16.0, 235.0)


def exposure_of(luma: np.ndarray, levels: Levels, exposure: Exposure) -> tuple[float, float, float]:
    """(brightness 0..1, crushed share, blown share) of one raw 8-bit luma plane."""
    span = levels.white - levels.black
    scale = span / LIMITED_CODES  # the margins are limited-range codes
    values = luma.astype(np.float32)
    brightness = float(np.clip((values - levels.black) / span, 0.0, 1.0).mean())
    crushed = np.count_nonzero(values <= levels.black + exposure.shadow_margin * scale)
    blown = np.count_nonzero(values >= levels.white - exposure.highlight_margin * scale)
    return brightness, float(crushed) / luma.size, float(blown) / luma.size


FULL_RANGE = Levels(0.0, 255.0)


def _sun_masks(scale: float) -> tuple[np.ndarray, np.ndarray, int, list[np.ndarray]]:
    core_r, far_r = SUN_CORE_R * scale, SUN_FAR_R * scale
    size = math.ceil(2 * far_r)
    yy, xx = np.mgrid[-size : size + 1, -size : size + 1]
    distance, angle = np.hypot(yy, xx), np.arctan2(yy, xx)
    ring = (distance >= core_r) & (distance < 2 * core_r)
    sectors = [
        ring & (angle >= -math.pi + k * math.pi / 4) & (angle < -math.pi + (k + 1) * math.pi / 4)
        for k in range(8)
    ]
    far = (distance >= far_r) & (distance < 2 * far_r)
    return distance < core_r, far, size, sectors


def look_hash(luma: np.ndarray) -> str:
    """The frame's look (see LOOK_SIZE) as hex."""
    small = cv2.resize(luma.astype(np.float32), (LOOK_SIZE + 1, LOOK_SIZE),
                       interpolation=cv2.INTER_AREA)  # fmt: skip
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return np.packbits(bits).tobytes().hex()


def look_distance(a: str, b: str) -> float:
    """The share of bits two look hashes differ in (0: the same look, about 0.5: unrelated)."""
    x, y = int(a, 16), int(b, 16)
    return (x ^ y).bit_count() / (len(a) * 4)


def _finite_mean(values: np.ndarray) -> float:
    """The mean of the values inside the frame (outside is NaN); none: 0."""
    inside = values[np.isfinite(values)]
    return float(inside.mean()) if inside.size else 0.0


def sun_in_frame(luma: np.ndarray, levels: Levels) -> bool:
    """True when the sun (or a strong light) with a glare halo is in the frame (see the
    SUN_* constants)."""
    height, width = luma.shape
    scale = width / 960
    norm = np.clip((luma.astype(np.float32) - levels.black) / (levels.white - levels.black), 0, 1)
    blurred = cv2.GaussianBlur(norm, (0, 0), 3 * scale)
    window = round(31 * scale) | 1
    peaks = (blurred == cv2.dilate(blurred, np.ones((window, window), np.uint8))) & (blurred > 0.9)
    edge = round(2 * SUN_CORE_R * scale)
    peaks[:edge], peaks[height - edge :], peaks[:, :edge], peaks[:, width - edge :] = (
        False, False, False, False,
    )  # fmt: skip
    ys, xs = np.nonzero(peaks)
    if len(ys) == 0:
        return False
    core, far, size, sectors = _sun_masks(scale)
    padded = np.pad(norm, size, mode="constant", constant_values=np.nan)
    for index in np.argsort(-blurred[ys, xs])[:SUN_PEAKS]:
        y, x = ys[index] + size, xs[index] + size
        patch = padded[y - size : y + size + 1, x - size : x + size + 1]
        centre = _finite_mean(patch[core])
        if centre < SUN_CORE or centre - _finite_mean(patch[far]) < SUN_DROP:
            continue
        if min(_finite_mean(patch[s]) for s in sectors) >= SUN_RING:
            return True
    return False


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
    proxy: Path, fps: float, box: tuple[int, int, int, int], tools: Tools, luma: bool = False
) -> Generator[np.ndarray, None, None]:
    """BGR frames of the usable area, `fps` per second, streamed (never all in memory).
    The frames become BGR BEFORE the crop: cropping yuv420 to an odd size silently rounds it
    to an even one (found in testing: a 383-row crop gave 382 rows). With `luma`: the raw Y
    plane instead (extractplanes keeps the stored codes; also before the crop)."""
    _, _, w, h = box
    channels = 1 if luma else 3
    size = w * h * channels
    convert = "extractplanes=y" if luma else "format=bgr24"
    pix_fmt = "gray" if luma else "bgr24"
    # ffmpeg's messages go to a temp file, not a pipe: a pipe nobody reads while the frames
    # are read fills up on a damaged proxy and blocks ffmpeg (and so this loop) for ever.
    with tempfile.TemporaryFile() as errors:
        process = tools.popen(
            [tools.ffmpeg, "-v", "error", "-nostdin", "-i", str(proxy), "-map", "0:v:0", "-an",
             "-vf", f"setpts=PTS-STARTPTS,fps={fps},{convert},{_crop(box)}",
             "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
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
                frame = np.frombuffer(data, np.uint8)
                yield frame.reshape(h, w) if luma else frame.reshape(h, w, 3)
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


Detect = Callable[[np.ndarray], list[tuple[float, float, float, float]]]  # BGR -> boxes


@dataclass(frozen=True)
class Measured:
    samples: list[tuple[float, float, float, float, float]]
    edges: list[list[float]]
    fast: list[list[float]]
    faces: list[list[tuple[float, float, float, float]]]
    exposure: list[tuple[float, float]]
    sun: list[int]
    looks: list[str]
    people: list[list[tuple[float, float, float, float]]] | None = None


def _columns(values: np.ndarray) -> np.ndarray:
    """The mean of each of PROFILE_BINS column bands."""
    columns = values.mean(axis=0, dtype=np.float64).reshape(1, -1)
    return cv2.resize(columns, (PROFILE_BINS, 1), interpolation=cv2.INTER_AREA).ravel()


def edge_profile(gray: np.ndarray) -> list[float]:
    """Where the detail (edges) is across the width: PROFILE_BINS shares summing to 1."""
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    bins = _columns(edges)
    total = float(bins.sum())
    if total <= 0:
        return [round(1 / PROFILE_BINS, 5)] * PROFILE_BINS
    return [round(float(v) / total, 5) for v in bins]


def fast_profile(diff: np.ndarray | None) -> list[float]:
    """How much of each column band moves fast (0..1) since the previous sample."""
    if diff is None:
        return [0.0] * PROFILE_BINS
    return [round(float(v), 5) for v in _columns((diff >= FAST_DIFF).astype(np.float32))]


def _inside(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    """A face box as fractions of the frame, cut to the frame (YuNet may reach past an edge:
    a face cut off at the border must not count as larger than what is visible)."""
    x, y, w, h = box
    x0, y0 = min(max(x, 0.0), width), min(max(y, 0.0), height)
    x1, y1 = min(max(x + w, 0.0), width), min(max(y + h, 0.0), height)
    return (
        round(x0 / width, 4),
        round(y0 / height, 4),
        round((x1 - x0) / width, 4),
        round((y1 - y0) / height, 4),
    )


def measure(
    frames: Iterable[np.ndarray],
    fps: float,
    detect: Detect | None = None,
    luma: Iterable[np.ndarray] | None = None,
    levels: Levels | None = None,
    exposure: Exposure = DEFAULT_EXPOSURE,
    detect_people: Detect | None = None,
) -> Measured:
    """Per sampled frame (BGR, or gray in tests): (time, sharpness, brightness, crushed +
    blown share, motion), the edge and fast-motion profiles, the faces (fractions of the
    frame) and (crushed, blown). Brightness and exposure come from `luma` (the raw Y planes of
    the same frames, in `levels`); without it from the gray frame, as full range."""
    samples, edges, fast, faces, shares, suns, looks = [], [], [], [], [], [], []
    people: list[list[tuple[float, float, float, float]]] = []
    previous: np.ndarray | None = None
    planes = iter(luma) if luma is not None else None
    levels = levels or FULL_RANGE
    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        plane = gray if planes is None else next(planes, None)
        if plane is None or plane.shape != gray.shape:
            raise AnalysisError("the luma planes do not match the sampled frames")
        brightness, crushed, blown = exposure_of(plane, levels, exposure)
        clipped = crushed + blown
        diff = None if previous is None else cv2.absdiff(gray, previous)
        motion = 0.0 if diff is None else float(diff.mean()) / 255.0
        samples.append((round(index / fps, 3), sharpness, brightness, clipped, motion))
        shares.append((round(crushed, 6), round(blown, 6)))
        suns.append(int(sun_in_frame(plane, levels)))
        looks.append(look_hash(plane))
        edges.append(edge_profile(gray))
        fast.append(fast_profile(diff))
        height, width = gray.shape
        found = detect(frame) if detect is not None and frame.ndim == 3 else []
        faces.append([_inside(box, width, height) for box in found])
        if detect_people is not None and frame.ndim == 3:
            people.append([_inside(box, width, height) for box in detect_people(frame)])
        previous = gray
    if planes is not None and next(planes, None) is not None:
        raise AnalysisError("the luma planes do not match the sampled frames")
    return Measured(samples, edges, fast, faces, shares, suns, looks,
                    people if detect_people is not None else None)  # fmt: skip


def analyse(
    clip: ClipRecord,
    analysis: Analysis,
    usable: UsableArea,
    cache_dir: Path,
    tools: Tools,
    faces: Faces | None = None,
    exposure: Exposure = DEFAULT_EXPOSURE,
    people: People | None = None,
) -> ClipMeasures:
    """The clip's raw measures, from the cache when it is still valid. With `faces`, YuNet
    looks for faces in every sampled frame (the planner always passes it)."""
    if clip.status != "ok" or clip.info is None:
        raise AnalysisError(f"{clip.name} is not a usable clip (status {clip.status})")
    if clip.proxy_status != "ok" or not clip.proxy_path:
        raise AnalysisError(f"{clip.name} has no valid proxy (run ingest --scan --proxies)")
    proxy = Path(clip.proxy_path)
    if not proxy.is_file():
        raise AnalysisError(f"the proxy of {clip.name} is missing: {proxy}")
    key = cache_key(clip, proxy, analysis, usable, tools, faces, exposure, people)
    cached = load_cached(cache_dir, clip, key)
    if cached is not None:
        return cached
    width, height = proxy_size(proxy, tools)
    box = usable.box(width, height)
    if box[2] < 16 or box[3] < 16:
        raise AnalysisError(f"the usable area of {clip.name} is too small: {box}")
    detect: Detect | None = None
    if faces is not None:
        detector = create_detector(box[2], box[3], faces.min_confidence)

        def detect(frame: np.ndarray) -> list[tuple[float, float, float, float]]:
            return face_boxes(detector, frame)

    detect_people: Detect | None = None
    if people is not None:
        persons = PersonDetector(people.min_confidence)

        def detect_people(frame: np.ndarray) -> list[tuple[float, float, float, float]]:
            return [(b.x, b.y, b.w, b.h) for b in persons.people(frame)]

    tagged = color_range(proxy, tools)
    measured = measure(
        sampled_frames(proxy, analysis.sample_fps, box, tools),
        analysis.sample_fps,
        detect,
        luma=sampled_frames(proxy, analysis.sample_fps, box, tools, luma=True),
        levels=Levels.of(tagged),
        exposure=exposure,
        detect_people=detect_people,
    )
    measures = ClipMeasures(
        key=key,
        clip=clip.path,
        fingerprint=clip.fingerprint,
        proxy=str(proxy),
        duration=clip.info.duration,
        sample_fps=analysis.sample_fps,
        box=box,
        samples=measured.samples,
        edges=measured.edges,
        fast=measured.fast,
        faces=measured.faces,
        exposure=measured.exposure,
        sun=measured.sun,
        looks=measured.looks,
        color_range=tagged,
        face_confidence=None if faces is None else faces.min_confidence,
        people=measured.people,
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
    if value <= SHARP_LOW:
        return 0.0
    return min(1.0, math.log(value / SHARP_LOW) / math.log(SHARP_FULL / SHARP_LOW))


def brightness_score(mean: float) -> float:
    return max(0.0, 1.0 - abs(mean - BRIGHT_BEST) / BRIGHT_SPREAD)


def calibrated(raw: float, anchors: Sequence[Sequence[float]]) -> float:
    """`raw` (0..1) mapped through the anchors (raw, total), with (0, 0) and (1, 1) added;
    below 0 is 0, above 1 is 1."""
    xs = [0.0, *(a[0] for a in anchors), 1.0]
    ys = [0.0, *(a[1] for a in anchors), 1.0]
    return float(np.interp(raw, xs, ys))


def _falling(share: float, start: float, stop: float) -> float:
    if share <= start:
        return 1.0
    return max(0.0, 1.0 - (share - start) / (stop - start))


def exposure_score(crushed: float, blown: float, exposure: Exposure) -> float:
    """1 while both shares are small, falling to 0 at the exclude share (the worse one)."""
    return min(
        _falling(crushed, exposure.penalty_from, exposure.exclude_crushed),
        _falling(blown, exposure.penalty_from, exposure.exclude_blown),
    )


def overexposed(crushed: float, blown: float, exposure: Exposure) -> bool:
    """Too many crushed or blown pixels: the shot is not used."""
    return crushed > exposure.exclude_crushed or blown > exposure.exclude_blown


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
    face_share: float = 0.0  # the largest face seen, as a share of the usable area
    person_share: float = 0.0  # the tallest person seen, as a share of the usable HEIGHT
    crushed: float = 0.0  # MEAN shares over the candidate's samples
    blown: float = 0.0
    exposure_score: float = 1.0
    overexposed: bool = False
    sun_share: float = 0.0  # share of the candidate's samples with the sun in frame
    looks: tuple[str, ...] = ()  # look hashes of its first, middle and last sample
    edges: tuple[float, ...] = ()  # the mean edge profile over the candidate's samples
    fast: tuple[float, ...] = ()  # the mean fast-motion profile (motion samples only)

    def total(
        self, scoring: Scoring, face_penalty: float = 0.0, person_penalty: float = 0.0
    ) -> float:
        """Weighted mean of the part scores minus the weighted penalties, calibrated."""
        weights = scoring.sharpness + scoring.brightness + scoring.motion + scoring.exposure
        if weights <= 0:
            return 0.0
        good = (
            scoring.sharpness * self.sharpness_score
            + scoring.brightness * self.brightness_score
            + scoring.motion * self.motion_score
            + scoring.exposure * self.exposure_score
        )
        penalty = (
            scoring.face_penalty * face_penalty
            + scoring.sun_penalty * self.sun_share
            + scoring.person_penalty * person_penalty
        )
        raw = (good - penalty) / weights
        return round(calibrated(raw, scoring.calibration), 4)


def candidates(
    measures: ClipMeasures, analysis: Analysis, exposure: Exposure = DEFAULT_EXPOSURE
) -> list[Candidate]:
    """Every candidate of one clip, in time order."""
    found = []
    for start, end in windows(measures.duration, measures.cuts, analysis):
        # Motion needs a previous sample inside the window: the first one compares across.
        rows = [i for i, s in enumerate(measures.samples) if start <= s[0] < end]
        inside = [measures.samples[i] for i in rows]
        if len(inside) < 2:
            continue
        # the largest face per sample; the SECOND largest of those counts, so one false
        # detection in a single frame cannot penalise or exclude the whole shot
        per_sample = sorted(
            (max((w * h for _, _, w, h in measures.faces[i]), default=0.0) for i in rows),
            reverse=True,
        )
        face_share = per_sample[1]
        # the same for people (the tallest per sample, the second tallest of those counts)
        tallest = (
            sorted(
                (max((h for _, _, _, h in measures.people[i]), default=0.0) for i in rows),
                reverse=True,
            )
            if measures.people is not None
            else [0.0, 0.0]
        )
        person_share = tallest[1]
        edges = np.array([measures.edges[i] for i in rows], dtype=np.float64).mean(axis=0)
        # the first row compares with the frame before the candidate (sample 0: none; else
        # across a cut, where nearly everything changes): not part of the shot's motion
        moving = [measures.fast[i] for i in rows[1:]]
        fast = np.array(moving, dtype=np.float64).mean(axis=0) if moving else np.zeros(1)
        sharp = median(s[1] for s in inside)
        bright = median(s[2] for s in inside)
        clipped = median(s[3] for s in inside)
        motion = median(s[4] for s in inside[1:])
        shares = [measures.exposure[i] for i in rows] if measures.exposure else [(0.0, 0.0)]
        crushed = sum(c for c, _ in shares) / len(shares)
        blown = sum(b for _, b in shares) / len(shares)
        sun_share = sum(measures.sun[i] for i in rows) / len(rows) if measures.sun else 0.0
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
                brightness_score=round(brightness_score(bright), 4),
                motion_score=round(motion_score(motion), 4),
                audio_lufs=shot_loudness(measures.loudness, start, end),
                face_share=round(face_share, 4),
                person_share=round(person_share, 4),
                crushed=round(crushed, 5),
                blown=round(blown, 5),
                exposure_score=round(exposure_score(crushed, blown, exposure), 4),
                overexposed=overexposed(crushed, blown, exposure),
                sun_share=round(sun_share, 4),
                looks=tuple(measures.looks[i] for i in (rows[0], rows[len(rows) // 2], rows[-1]))
                if measures.looks
                else (),
                edges=tuple(round(float(v), 5) for v in edges),
                fast=tuple(round(float(v), 5) for v in fast) if moving else (),
            )
        )
    return found
