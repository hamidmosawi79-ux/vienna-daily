"""Stage 7c-7d: the approved shot plan, cinematic grade and bilingual text per output profile.

Per shot, in plan order:

1. The SOURCE is read once, at the output rate (29.97 fps), only in the region around the
   shot's output windows (render/windows.py; the rest of the frame reaches no video).
2. Privacy first, before anything else touches a frame: the areas of the lead's PROOF sheet
   (render/privacy_masks.py; no second detection), saved for every
   `detection.every_nth_frame` output frame and carried to the frames in between
   (`blur.hold_frames`, the same rule as masks.hold), then irreversible pixelation
   (render/masks.py; docs/MODELS.md for the known face limit). Every shot's masks are checked
   (plan, models, privacy settings, frame grid) before the first frame is encoded.
   With the blur switched off (`enabled: false` in config/privacy.yaml) the chain is given no
   masks (None) and this step only passes the frames on: nothing is pixelated.
3. For each profile that uses the shot: its window is cut out and scaled to the profile size
   (16:9 never upscales; 9:16 at most `crop.max_upscale_9x16`, as planned), the section fade
   is applied, then FFmpeg applies the configured 3D LUT and composites the profile-sized
   two-line captions (overlay/captions.py), one after the other, before encoding one segment.

Each profile's segments are joined by stream copy in the profile's shot order. Sections: every
`video.shots_per_section` shots (config/render.yaml); hard cuts inside a section, a dip to
black of `video.fade_seconds` between sections (half out, half in; the length stays the same).
Text timing follows the profile's joined-video timeline. Audio, QA and the manifest follow in
Stages 7e/7f.

HDR sources (HLG / PQ) are refused: there is no tone mapping yet (STATUS.md, known items).
"""

from __future__ import annotations

import subprocess
import tempfile
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vienna_daily.contracts import ShotPlan
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.contracts.render import Encoder, RenderProfile, TextTiming
from vienna_daily.contracts.scenes import Shot
from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import read_yaml
from vienna_daily.edit.profiles import DEFAULT_RENDER, RenderProfileError, load_render_platforms
from vienna_daily.overlay.brand import Brand, BrandError, load_brand
from vienna_daily.overlay.brand import SafeZone as BrandSafeZone
from vienna_daily.overlay.captions import render_captions
from vienna_daily.overlay.render import OverlayError, OverlaySpec, save_png
from vienna_daily.render.masks import Rect, pixelate
from vienna_daily.render.outputs import (
    OutputError,
    check_platform_destinations,
    distribute_profile_videos,
)
from vienna_daily.render.privacy_masks import MaskError, MaskStore, ShotMasks
from vienna_daily.render.privacy_settings import PrivacySettings
from vienna_daily.render.proof import OUTPUT_FPS as OUTPUT_FPS  # tests patch it here
from vienna_daily.render.proof import Frames, ProofError
from vienna_daily.render.windows import Window, region, shot_windows
from vienna_daily.scenes.analysis import Tools

HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})  # HLG, PQ
ENCODE_TIMEOUT = 600.0  # seconds for an encoder to finish after its last frame
DEFAULT_LUT = "assets/luts/cinematic_grade_w0200.cube"


class ChainError(Exception):
    """The video chain cannot go on (the message says why)."""


class VideoSettings(BaseModel):
    """`video:` in config/render.yaml (optional; these defaults are the lead's decisions)."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    shots_per_section: int = Field(default=6, ge=1, le=100)
    fade_seconds: float = Field(default=0.5, ge=0, le=2)
    lut: str = Field(default=DEFAULT_LUT, min_length=1)

    @property
    def lut_path(self) -> Path:
        path = Path(self.lut)
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_video_settings(path: Path | str | None = None) -> VideoSettings:
    path = Path(path) if path else DEFAULT_RENDER
    data = read_yaml(path, "Render", ChainError)
    try:
        settings = VideoSettings.model_validate(data.get("video") or {})
    except ValidationError as exc:
        raise ChainError(f"{path.name}: video: {exc}") from None
    if not settings.lut_path.is_file():
        raise ChainError(f"{path.name}: video LUT not found: {settings.lut_path}")
    return settings


# ---------------------------------------------------------------------------------- fades


def section_fades(count: int, v: VideoSettings) -> list[tuple[bool, bool]]:
    """(fade in, fade out) of each of `count` shots in a profile's order: only at the borders
    between sections, never at the very start or end."""
    n = v.shots_per_section
    return [(i > 0 and i % n == 0, i < count - 1 and (i + 1) % n == 0) for i in range(count)]


def gain(i: int, total: int, fade: tuple[bool, bool], ramp: int) -> float:
    """The brightness of frame `i` of `total` (0..1): at a faded end a ramp of `ramp` frames
    from black (the first / last frame is black: a true dip)."""
    if ramp <= 0:
        return 1.0
    value = 1.0
    if fade[0]:
        value = min(value, i / ramp)
    if fade[1]:
        value = min(value, (total - 1 - i) / ramp)
    return max(0.0, value)


# -------------------------------------------------------------------------------- privacy


def held(
    frames: Iterator[np.ndarray[Any, Any]],
    detect: Callable[[int, np.ndarray[Any, Any]], list[Rect] | None],
    every: int,
    reach: int,
) -> Iterator[tuple[np.ndarray[Any, Any], list[Rect]]]:
    """Each frame with the areas of every detected frame within `reach` of it (frames 0,
    every, 2 * every ... are detected; `detect` gives None for one that has no areas: a frame
    with no detected frame in reach is refused), streamed: at most `reach` frames are held
    back."""
    waiting: deque[tuple[int, np.ndarray[Any, Any]]] = deque()
    found: dict[int, list[Rect]] = {}

    def ready(j: int) -> tuple[np.ndarray[Any, Any], list[Rect]]:
        near = [found[k] for k in range(j - reach, j + reach + 1) if k in found]
        if not near:
            raise ChainError(f"frame {j} has no detected frame within {reach} frames")
        for k in [k for k in found if k < j - reach]:
            del found[k]
        return waiting.popleft()[1], [r for areas in near for r in areas]

    for i, image in enumerate(frames):
        if i % every == 0 and (areas := detect(i, image)) is not None:
            found[i] = areas
        waiting.append((i, image))
        while waiting and waiting[0][0] + reach <= i:
            yield ready(waiting[0][0])
    while waiting:
        yield ready(waiting[0][0])


@dataclass
class ShotStats:
    shot: str
    frames: int = 0
    detected: int = 0
    found: dict[str, int] = field(default_factory=dict)  # boxes per kind, detected frames


def privacy_frames(
    shot: Shot,
    windows: Sequence[Window],
    frames: Frames,
    masks: ShotMasks | None,
    s: PrivacySettings,
    stats: ShotStats,
) -> Iterator[np.ndarray[Any, Any]]:
    """The shot's region frames, pixelated with the proof's masks, at the output rate
    (`masks` None: the blur is switched off, the frames are passed on as they are)."""
    box = region(windows)
    if box is None:
        raise ChainError(f"shot {shot.id} has no output window")
    x0, y0 = box[0], box[1]
    every, reach = s.detection.every_nth_frame, s.blur.hold_frames

    def detect(i: int, image: np.ndarray[Any, Any]) -> list[Rect] | None:
        assert masks is not None  # only called when the blur is on
        k = i // every
        if k >= len(masks.areas):
            return None  # the proof read one frame less: covered by `reach` or refused
        stats.detected += 1
        return list(masks.areas[k])

    def images() -> Iterator[np.ndarray[Any, Any]]:
        try:
            for _, image in frames(shot, box, 1):
                yield image
        except ProofError as exc:
            raise ChainError(str(exc)) from None

    total = round((shot.end - shot.start) * OUTPUT_FPS)
    if masks is None:
        for image in exactly(images(), total, shot):
            stats.frames += 1
            yield image
        return
    stats.found = masks.found(s, windows)
    for image, areas in held(exactly(images(), total, shot), detect, every, reach):
        own = np.array(image)  # the stream's buffer is read-only
        pixelate(own, [(a - x0, b - y0, c - x0, d - y0) for a, b, c, d in areas], s)
        stats.frames += 1
        yield own


def exactly(
    images: Iterator[np.ndarray[Any, Any]], total: int, shot: Shot
) -> Iterator[np.ndarray[Any, Any]]:
    """Exactly `total` frames (the plan's length): one more from the stream is dropped, one
    short is padded with the last frame (ffmpeg's fps filter rounds at the ends); anything
    else is a shot read only in part and is never rendered."""
    count = 0
    last: np.ndarray[Any, Any] | None = None
    for image in images:
        if count == total:
            break
        last = image
        count += 1
        yield image
    if count == total - 1 and last is not None:
        yield last
    elif count < total:
        raise ChainError(f"shot {shot.id}: only {count} of {total} frames were read from "
                         f"{shot.clip}")  # fmt: skip


def to_output(
    image: np.ndarray[Any, Any], box: tuple[int, int, int, int], window: Window,
    size: tuple[int, int],
) -> np.ndarray[Any, Any]:  # fmt: skip
    """The window's part of a region frame, scaled to the profile's `size` (w, h)."""
    x, y = window.x - box[0], window.y - box[1]
    part = image[y : y + window.h, x : x + window.w]
    smaller = size[0] <= window.w and size[1] <= window.h
    return cv2.resize(part, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_CUBIC)


# -------------------------------------------------------------------------------- encoding


def encoder_args(encoder: Encoder, profile: RenderProfile) -> list[str]:
    """Video-only output options (rate control as the profile says; no audio)."""
    codec = (
        ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", profile.pix_fmt]
        if encoder == "libx264"
        else ["-c:v", "h264_qsv", "-preset", "medium", "-pix_fmt", "nv12"]
    )
    return [
        *codec,
        *("-profile:v", profile.video_profile, "-r", profile.fps, "-fps_mode", "cfr"),
        *("-b:v", profile.video_bitrate, "-maxrate", profile.maxrate, "-bufsize", profile.bufsize),
        # the sources are BT.709 SDR (check_sdr): ffmpeg's default matrix is used both ways
        # (YUV -> BGR when reading, BGR -> YUV here), so the source's YUV values pass through;
        # the output says what they are
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-color_range", "tv"),
        "-an",
    ]


def pick_encoder(tools: Tools, profile: RenderProfile) -> Encoder:
    """The profile's first encoder that works on this machine (a 2-frame trial encode)."""
    tried = []
    for encoder in profile.encoders:
        command = [tools.ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                   f"color=black:s={profile.width}x{profile.height}:r={profile.fps}",
                   "-frames:v", "2", *encoder_args(encoder, profile),
                   "-f", "null", "-"]  # fmt: skip
        try:
            done = tools.run(command, capture_output=True, timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            tried.append(f"{encoder}: {exc}")
            continue
        if done.returncode == 0:
            return encoder
        tail = (done.stderr or b"")[-200:].decode("utf-8", "replace").strip()
        tried.append(f"{encoder}: {tail}")
    raise ChainError(f"no encoder of {profile.name} works here: " + "; ".join(tried))


class Segment:
    """One shot of one profile: raw BGR frames in, an H.264 MP4 out."""

    def __init__(
        self,
        tools: Tools,
        profile: RenderProfile,
        encoder: Encoder,
        path: Path,
        lut: Path,
        overlays: Sequence[tuple[Path, str]],  # (PNG, ffmpeg enable expression)
    ):
        self.path = path
        self.size = (profile.width, profile.height)
        filter_path = _filter_path(lut)
        graph = [f"[0:v]lut3d=file='{filter_path}'[v0]"]
        images: list[str] = []
        for i, (png, enable) in enumerate(overlays):
            graph.append(f"[v{i}][{i + 1}:v]overlay=0:0:shortest=1:enable='{enable}'[v{i + 1}]")
            images += ["-loop", "1", "-framerate", profile.fps, "-i", str(png)]
        # lives as long as the encoder (closed in finish / abort): no context manager fits
        self._errors: IO[bytes] = tempfile.TemporaryFile()  # noqa: SIM115
        try:
            self._process = tools.popen(
                [tools.ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "rawvideo",
                 "-pix_fmt", "bgr24", "-s", f"{profile.width}x{profile.height}",
                 "-r", profile.fps, "-i", "-", *images,
                 "-filter_complex", ";".join(graph), "-map", f"[v{len(overlays)}]",
                 *encoder_args(encoder, profile), str(path)],
                stdin=subprocess.PIPE, stderr=self._errors,
            )  # fmt: skip
        except OSError as exc:
            self._errors.close()
            raise ChainError(f"cannot start encoding {path.name}: {exc}") from exc

    def write(self, frame: np.ndarray[Any, Any]) -> None:
        try:
            self._process.stdin.write(frame.tobytes())
        except OSError:
            self.finish()  # reports ffmpeg's own error
            raise ChainError(f"the encoder of {self.path.name} stopped") from None

    def finish(self) -> None:
        close_error: OSError | None = None
        try:
            if not self._process.stdin.closed:
                self._process.stdin.close()
        except OSError as exc:
            close_error = exc
        try:
            try:
                code = self._process.wait(timeout=ENCODE_TIMEOUT)
            except subprocess.TimeoutExpired:
                try:
                    self._process.kill()
                    self._process.wait()
                except OSError as exc:
                    raise ChainError(
                        f"cannot stop timed-out encoder for {self.path.name}: {exc}"
                    ) from exc
                code = -1
            except OSError as exc:
                raise ChainError(f"cannot wait for encoder {self.path.name}: {exc}") from exc
            self._errors.seek(0)
            tail = self._errors.read()[-300:].decode("utf-8", "replace").strip()
        finally:
            self._errors.close()
        if code != 0:
            raise ChainError(f"encoding {self.path.name} failed (exit {code}): {tail}")
        if close_error is not None:
            raise ChainError(f"closing encoder input for {self.path.name} failed: {close_error}")

    def abort(self) -> None:
        try:
            if not self._process.stdin.closed:
                self._process.stdin.close()
        except OSError:
            pass
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._errors.close()


def quoted(path: Path) -> str:
    """`path` for a single-quoted entry of ffmpeg's concat list (a ' ends the quote)."""
    return path.resolve().as_posix().replace("'", "'\\''")


def _filter_path(path: Path) -> str:
    """Escape a filesystem path for an FFmpeg filter option (not a shell command)."""
    return path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")


@dataclass(frozen=True)
class Caption:
    """One caption picture and when it shows: frames `start` (included) to `end` (not) of the
    joined video."""

    path: Path
    start: int
    end: int


def _caption_times(paths: Sequence[Path], timing: TextTiming, total_frames: int,
                   fps: float) -> list[Caption]:  # fmt: skip
    """The parts in order, sharing each text window of the profile equally: the whole video, or
    its first `head_seconds` and again its last `tail_seconds`."""
    if timing.whole:
        windows = [(0, total_frames)]
    else:
        head = min(round((timing.head_seconds or 0) * fps), total_frames)
        tail = max(total_frames - round((timing.tail_seconds or 0) * fps), head)
        windows = [(0, head), (tail, total_frames)]
    shown = []
    for start, end in windows:
        edges = [start + round((end - start) * i / len(paths)) for i in range(len(paths) + 1)]
        shown += [
            Caption(path, first, last)
            for path, first, last in zip(paths, edges, edges[1:], strict=False)
            if last > first
        ]
    return shown


def _shot_captions(captions: Sequence[Caption], start_frame: int,
                   frames: int) -> list[tuple[Path, str]]:  # fmt: skip
    """The captions seen in a shot of `frames` frames that starts at `start_frame` of the joined
    video, each with its ffmpeg enable expression in the shot's own frame numbers."""
    return [
        (c.path, f"between(n,{max(c.start - start_frame, 0)},{c.end - start_frame - 1})")
        for c in captions
        if c.start < start_frame + frames and c.end > start_frame
    ]


def _profile_captions(
    spec: OverlayText, brand: Brand, profile: RenderProfile, folder: Path
) -> list[Path]:
    """The profile-sized two-line caption PNGs, inside the profile's safe zone, in order."""
    zone = profile.safe_zone
    profile_brand = replace(
        brand,
        canvas_width=profile.width,
        canvas_height=profile.height,
        safe_zone=BrandSafeZone(zone.top, zone.bottom, zone.left, zone.right),
    )
    text = OverlaySpec(
        english=spec.english, persian=spec.persian, title=spec.title, source=spec.source
    )
    return [
        save_png(image, folder / f"{profile.name}-{i:02d}.png")
        for i, image in enumerate(render_captions(text, profile_brand), start=1)
    ]


def frame_count(tools: Tools, path: Path) -> int:
    """The video frames the MP4 at `path` says it holds."""
    try:
        done = tools.run(
            [tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=nb_frames", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, timeout=120, check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        raise ChainError(f"ffprobe timed out counting frames in {path.name}") from exc
    except OSError as exc:
        raise ChainError(f"cannot run ffprobe for {path.name}: {exc}") from exc
    if done.returncode != 0:
        tail = (done.stderr or b"")[-300:].decode("utf-8", "replace").strip()
        raise ChainError(f"cannot count the frames of {path.name}: {tail}")
    try:
        return int((done.stdout or b"").decode().strip())
    except ValueError:
        raise ChainError(f"ffprobe cannot count the frames of {path.name}") from None


def join(tools: Tools, segments: Sequence[Path], target: Path) -> None:
    """The segments one after the other by stream copy (same encoder and settings)."""
    listing = target.with_suffix(".txt")
    try:
        listing.write_text("".join(f"file '{quoted(p)}'\n" for p in segments), encoding="utf-8")
    except OSError as exc:
        raise ChainError(f"cannot write the segment list for {target.name}: {exc}") from exc
    try:
        done = tools.run(
            [tools.ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(target)],
            capture_output=True, timeout=ENCODE_TIMEOUT, check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        raise ChainError(f"joining the segments into {target.name} timed out") from exc
    except OSError as exc:
        raise ChainError(f"cannot run ffmpeg to join {target.name}: {exc}") from exc
    if done.returncode != 0:
        tail = (done.stderr or b"")[-300:].decode("utf-8", "replace").strip()
        raise ChainError(f"joining the segments into {target.name} failed: {tail}")


# ----------------------------------------------------------------------------------- chain


def check_sdr(plan: ShotPlan) -> None:
    used = {s.clip for s in plan.shots}
    for clip in plan.clips:
        if clip.path in used and clip.info.color_transfer in HDR_TRANSFERS:
            raise ChainError(
                f"{Path(clip.path).name} is HDR ({clip.info.color_transfer}): no tone mapping "
                "yet, the source cannot be rendered"
            )


@dataclass(frozen=True)
class ProfileVideo:
    profile: str
    encoder: Encoder
    path: Path  # video only
    frames: int


@dataclass(frozen=True)
class ChainResult:
    videos: dict[str, ProfileVideo]
    shots: list[ShotStats]
    platform_videos: dict[str, dict[str, Path]] = field(default_factory=dict)


def render_videos(
    plan: ShotPlan,
    profiles: Mapping[str, RenderProfile],
    frames: Frames,
    masks: MaskStore | None,
    s: PrivacySettings,
    v: VideoSettings,
    tools: Tools,
    work: Path,
    encoders: Mapping[str, Encoder] | None = None,
    *,
    overlay: OverlayText,
    output_dir: Path,
    brand: Brand | None = None,
    platforms: Sequence[str] | None = None,
) -> ChainResult:
    """Render every profile and create a copy in each configured platform's clip folder."""
    if s.enabled and masks is None:
        raise ChainError("the privacy blur is on, but the render was given no proof masks")
    check_sdr(plan)
    missing = sorted(set(plan.profiles) - set(profiles))
    if missing:
        raise ChainError(f"the plan uses profiles not in render.yaml: {', '.join(missing)}")
    absent = sorted(set(profiles) - set(plan.profiles))
    if absent:
        raise ChainError(f"the plan has no shots for required profiles: {', '.join(absent)}")
    if not v.lut_path.is_file():
        raise ChainError(f"video LUT not found: {v.lut_path}")
    try:
        configured = load_render_platforms()
    except RenderProfileError as exc:
        raise ChainError(f"invalid render output settings: {exc}") from exc
    platforms = tuple(platforms) if platforms is not None else configured
    missing_platforms = sorted(set(platforms) - set(configured))
    if missing_platforms:
        raise ChainError(f"platform not configured in render.yaml: {', '.join(missing_platforms)}")
    clip_id = f"daily_fact_{plan.date}"
    try:
        check_platform_destinations(output_dir, clip_id, platforms)
    except OutputError as exc:
        raise ChainError(str(exc)) from exc
    try:
        selected_brand = brand if brand is not None else load_brand()
        with tempfile.TemporaryDirectory(
            prefix="vienna-daily-overlay-", ignore_cleanup_errors=True
        ) as folder:
            caption_paths = {
                name: _profile_captions(overlay, selected_brand, profiles[name], Path(folder))
                for name in plan.profiles
            }
            result = _render_videos(
                plan, profiles, frames, masks, s, v, tools, work, caption_paths, encoders
            )
            platform_videos = distribute_profile_videos(
                {name: video.path for name, video in result.videos.items()},
                output_dir,
                clip_id,
                platforms,
            )
            return replace(result, platform_videos=platform_videos)
    except OutputError as exc:
        raise ChainError(str(exc)) from exc
    except (BrandError, OverlayError) as exc:
        raise ChainError(f"cannot render the bilingual overlay: {exc}") from exc


def _render_videos(
    plan: ShotPlan,
    profiles: Mapping[str, RenderProfile],
    frames: Frames,
    masks: MaskStore | None,
    s: PrivacySettings,
    v: VideoSettings,
    tools: Tools,
    work: Path,
    caption_paths: Mapping[str, Sequence[Path]],
    encoders: Mapping[str, Encoder] | None,
) -> ChainResult:
    """Render the profile segments with their grade and timeline-aware text overlay."""
    chosen = dict(encoders or {})
    for name in plan.profiles:
        chosen.setdefault(name, pick_encoder(tools, profiles[name]))
    used = {sid for pick in plan.profiles.values() for sid in pick.shots}
    loaded: dict[str, ShotMasks] = {}
    try:  # every shot's masks are checked before anything is encoded
        for shot in plan.shots:
            if masks is not None and shot.id in used:
                total = round((shot.end - shot.start) * OUTPUT_FPS)
                loaded[shot.id] = masks.load(shot, s.detection.every_nth_frame, total)
    except MaskError as exc:
        raise ChainError(str(exc)) from None
    work.mkdir(parents=True, exist_ok=True)
    shot_by_id = {shot.id: shot for shot in plan.shots}
    place: dict[str, dict[str, tuple[int, tuple[bool, bool], int]]] = {}
    total_frames: dict[str, int] = {}
    for name, pick in plan.profiles.items():
        start_frame = 0
        for i, (sid, fade) in enumerate(zip(pick.shots, section_fades(len(pick.shots), v),
                                            strict=True)):  # fmt: skip
            place.setdefault(sid, {})[name] = (i, fade, start_frame)
            shot = shot_by_id[sid]
            start_frame += round((shot.end - shot.start) * OUTPUT_FPS)
        total_frames[name] = start_frame
    captions = {
        name: _caption_times(
            caption_paths[name], profiles[name].text, total_frames[name],
            float(profiles[name].frame_rate),
        )
        for name in plan.profiles
    }  # fmt: skip
    ramp = round(v.fade_seconds / 2 * OUTPUT_FPS)
    segments: dict[str, list[Path | None]] = {n: [None] * len(p.shots)
                                              for n, p in plan.profiles.items()}  # fmt: skip
    counted = dict.fromkeys(plan.profiles, 0)
    stats: list[ShotStats] = []
    for shot in plan.shots:
        uses = place.get(shot.id, {})
        if not uses:
            continue
        windows = shot_windows(plan, shot.id)
        kind = {name: "9:16" if plan.profiles[name].vertical else "16:9" for name in uses}
        window: dict[str, Window] = {}
        for name in uses:
            picked = next((w for w in windows if w.profile == kind[name]), None)
            if picked is None:  # a plan without this shot's window: an error, not StopIteration
                raise ChainError(f"shot {shot.id} has no {kind[name]} window for {name}")
            window[name] = picked
        box = region(windows)
        assert box is not None  # shot_windows gives a window for every profile in use
        total = round((shot.end - shot.start) * OUTPUT_FPS)
        stat = ShotStats(shot.id)
        writers: dict[str, Segment] = {}
        try:
            for name in uses:  # one by one: a failed start stops the ones already started
                writers[name] = Segment(tools, profiles[name], chosen[name],
                                        work / f"{name}-{shot.id}.mp4", v.lut_path,
                                        _shot_captions(captions[name], uses[name][2],
                                                       total))  # fmt: skip
            for i, image in enumerate(privacy_frames(shot, windows, frames,
                                                     loaded[shot.id] if masks is not None else None,
                                                     s, stat)):  # fmt: skip
                for name, writer in writers.items():
                    out = to_output(image, box, window[name], writer.size)
                    g = gain(i, total, uses[name][1], ramp)
                    if g < 1.0:
                        out = cv2.convertScaleAbs(out, alpha=g)
                    writer.write(out)
            for name, writer in writers.items():
                writer.finish()
                segments[name][uses[name][0]] = writer.path
                counted[name] += stat.frames
        except BaseException:
            for writer in writers.values():
                writer.abort()
            raise
        stats.append(stat)
        print(f"{shot.id}: {stat.frames} frames, {stat.detected} detected, "
              f"{', '.join(sorted(uses))}", flush=True)  # fmt: skip
    videos = {}
    for name, parts in segments.items():
        done = [p for p in parts if p is not None]
        if len(done) != len(parts):
            raise ChainError(f"{name}: a shot of its order is not in the plan's shots")
        target = work / f"{name}-video.mp4"
        join(tools, done, target)
        found = frame_count(tools, target)
        if found != counted[name]:
            raise ChainError(f"{target.name} holds {found} frames, {counted[name]} were encoded")
        videos[name] = ProfileVideo(name, chosen[name], target, counted[name])
    return ChainResult(videos, stats)
