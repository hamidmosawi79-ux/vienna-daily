"""scenes.analysis (6b): candidates and raw measures from the proxies, and their cache."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vienna_daily.contracts.clip import ClipRecord, MediaInfo
from vienna_daily.contracts.scenes import UsableArea
from vienna_daily.scenes import analysis
from vienna_daily.scenes.analysis import (
    AnalysisError,
    Candidate,
    ClipMeasures,
    Tools,
    analyse,
    brightness_score,
    candidates,
    exposure_score,
    measure,
    motion_score,
    overexposed,
    sharpness_score,
    shot_loudness,
    windows,
)
from vienna_daily.scenes.settings import Analysis, Exposure, Scoring, load_scenes_settings

ANALYSIS = load_scenes_settings().analysis  # the committed config/scenes.yaml values
WHOLE = UsableArea(top=0, bottom=0, left=0, right=0, rule=None)
DASHBOARD = UsableArea(top=0, bottom=0.29, left=0, right=0, rule="DJI_20261112*")
TOOLS = Tools("ffmpeg", "ffprobe", version="9.1")
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def clip_record(
    proxy: Path, *, duration: float = 8.0, audio: bool = True, **changes: Any
) -> ClipRecord:
    info = MediaInfo(duration=duration, width=3840, height=2160, fps=59.94, codec="hevc",
                     pix_fmt="yuv420p10le", bit_depth=10, color_transfer="bt709",
                     color_primaries="bt709", rotation=-180, has_audio=audio,
                     creation_time="2026-11-12T10:00:00.000000Z")  # fmt: skip
    fields: dict[str, Any] = {
        "path": "D:/footage/DJI_20261112_0010.MP4", "name": "DJI_20261112_0010.MP4",
        "size": 1, "mtime_ns": 1, "fingerprint": "f" * 64, "status": "ok",
        "indexed_at": "2026-12-06T10:00:00+01:00", "info": info,
        "proxy_path": str(proxy), "proxy_bytes": 1, "proxy_status": "ok",
    }  # fmt: skip
    fields.update(changes)
    return ClipRecord(**fields)


def measures(
    samples: list[tuple[float, float, float, float, float]], **changes: Any
) -> ClipMeasures:
    fields: dict[str, Any] = {
        "key": "k", "clip": "D:/footage/a.MP4", "fingerprint": "f", "proxy": "p.mp4",
        "duration": 20.0, "sample_fps": 2.0, "box": (0, 0, 960, 540), "samples": samples,
        "cuts": [], "loudness": None,
        "edges": [[1 / 64] * 64 for _ in samples], "fast": [[0.0] * 64 for _ in samples],
        "faces": [[] for _ in samples],
        "face_confidence": None,
    }  # fmt: skip
    fields.update(changes)
    return ClipMeasures(**fields)


# ------------------------------------------------------------------------------ candidates


def test_windows_split_long_parts_and_never_cross_a_cut() -> None:
    settings = Analysis(sample_fps=2, scene_threshold=0.3, window_seconds=6,
                        window_step_seconds=2, min_shot_seconds=3)  # fmt: skip
    assert windows(10, [], settings) == [(0, 6), (2, 8), (4, 10)]
    # parts: 0-2 (too short, dropped), 2-7 (whole), 7-16 (windows), cuts outside ignored
    assert windows(16, [2, 7, -1, 16, 30], settings) == [(2, 7), (7, 13), (9, 15)]
    assert windows(2.5, [], settings) == []


def test_part_scores() -> None:
    assert sharpness_score(0) == 0 and sharpness_score(analysis.SHARP_LOW) == 0
    assert sharpness_score(analysis.SHARP_FULL) == 1
    assert sharpness_score(10 * analysis.SHARP_FULL) == 1
    assert 0 < sharpness_score(100) < sharpness_score(400) < 1
    assert brightness_score(analysis.BRIGHT_BEST) == 1
    assert brightness_score(0.25) == 0 and brightness_score(0.65) == 0
    assert brightness_score(0.35) == pytest.approx(0.5)
    assert motion_score(0) == 0 and motion_score(0.5) == 0  # parked, shaking
    assert motion_score(0.03) == 1
    assert 0 < motion_score(0.01) < 1 and 0 < motion_score(0.15) < 1


def test_shot_loudness_is_a_gated_power_mean() -> None:
    assert shot_loudness(None, 0, 5) is None  # no audio
    found = [(0.1, -20.0), (0.2, -20.0), (0.3, -float("inf")), (0.4, -120.0), (9.0, -10.0)]
    assert shot_loudness(found, 0, 5) == -20.0  # silence gated out; 9 s is outside
    assert shot_loudness([(0.1, -20.0), (0.2, -30.0)], 0, 5) == -22.6
    assert shot_loudness([(0.1, -120.0)], 0, 5) == analysis.SILENCE_LUFS


def test_candidates_take_medians_inside_each_window() -> None:
    samples = [(t / 2, 100.0 + t, 0.45, 0.0, 0.03) for t in range(40)]  # 20 s at 2 fps
    samples[0] = (0.0, 100.0, 0.45, 0.0, 0.0)  # the first sample has no motion
    found = candidates(measures(samples, cuts=[13.0], loudness=[(1.0, -23.0)]), ANALYSIS)
    assert [(c.start, c.end) for c in found] == [(0, 6), (2, 8), (4, 10), (6, 12), (13, 19)]
    first = found[0]
    assert first.sharpness == 105.5 and first.motion == 0.03  # the first sample's 0 is skipped
    assert first.brightness_score == 1 and first.motion_score == 1
    assert first.audio_lufs == -23.0 and found[-1].audio_lufs == analysis.SILENCE_LUFS


def test_a_window_with_fewer_than_two_samples_is_skipped() -> None:
    assert candidates(measures([(0.0, 1, 0.5, 0, 0)], duration=6.0), ANALYSIS) == []


def test_total_is_the_weighted_mean_minus_the_face_penalty() -> None:
    candidate = Candidate("c", 0, 6, 1, 1, 0, 0, sharpness_score=1.0, brightness_score=0.5,
                          motion_score=0.0, audio_lufs=None)  # fmt: skip
    equal = Scoring(sharpness=1, brightness=1, motion=1, face_penalty=2)
    assert candidate.total(equal) == 0.5
    assert candidate.total(equal, face_penalty=0.75) == 0.0
    assert candidate.total(Scoring(sharpness=0, brightness=0, motion=0, face_penalty=1)) == 0


# -------------------------------------------------------------------------------- measures


def test_measure_on_synthetic_frames() -> None:
    flat = np.full((54, 96), 115, np.uint8)
    board = np.indices((54, 96)).sum(axis=0) % 2 * 255
    found = measure([flat, board.astype(np.uint8), np.zeros((54, 96), np.uint8)], fps=2)
    (t0, sharp0, bright0, clip0, motion0), (t1, sharp1, _, clip1, motion1), last = found.samples
    assert found.faces == [[], [], []]  # gray frames: no face detection
    assert all(len(p) == analysis.PROFILE_BINS and abs(sum(p) - 1) < 1e-3 for p in found.edges)
    assert found.edges[0] == [round(1 / analysis.PROFILE_BINS, 5)] * analysis.PROFILE_BINS
    assert found.fast[0] == [0.0] * analysis.PROFILE_BINS  # no motion before the 2nd sample
    assert found.fast[1] == [1.0] * analysis.PROFILE_BINS  # flat -> board: all changed
    assert (t0, t1, last[0]) == (0.0, 0.5, 1.0)
    assert sharp0 == 0 and round(bright0, 3) == round(115 / 255, 3) and clip0 == 0 and motion0 == 0
    assert sharp1 > 1000 and clip1 == 1.0 and motion1 > 0.3
    assert last[3] == 1.0  # all black: crushed


# ----------------------------------------------------------------------------------- cache


def test_the_cache_key_covers_what_the_measures_depend_on(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    clip = clip_record(proxy)
    key = analysis.cache_key(clip, proxy, ANALYSIS, DASHBOARD, TOOLS)
    assert key == analysis.cache_key(clip, proxy, ANALYSIS, DASHBOARD, TOOLS)
    other = ANALYSIS.model_copy(update={"scene_threshold": 0.4})
    assert analysis.cache_key(clip, proxy, other, DASHBOARD, TOOLS) != key
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS) != key
    window = ANALYSIS.model_copy(update={"window_seconds": 8})  # derived later: same key
    assert analysis.cache_key(clip, proxy, window, DASHBOARD, TOOLS) == key
    proxy.write_bytes(b"rebuilt")
    assert analysis.cache_key(clip, proxy, ANALYSIS, DASHBOARD, TOOLS) != key
    newer = Tools("ffmpeg", "ffprobe", version="9.2")
    assert analysis.cache_key(clip, proxy, ANALYSIS, DASHBOARD, newer) != key


def test_identical_files_in_two_folders_get_their_own_cache(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    first = clip_record(proxy)
    copy = clip_record(proxy, path="E:/copy/DJI_20261112_0010.MP4")  # same fingerprint
    assert analysis.cache_key(first, proxy, ANALYSIS, WHOLE, TOOLS) != analysis.cache_key(
        copy, proxy, ANALYSIS, WHOLE, TOOLS
    )
    assert analysis._cache_file(tmp_path, first) != analysis._cache_file(tmp_path, copy)


def test_saving_retries_while_the_cache_file_is_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = clip_record(tmp_path / "p.mp4")
    real = Path.replace
    failures = iter([True, True])

    def replace(self: Path, target: Any) -> Path:
        if next(failures, False):
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr("time.sleep", lambda s: None)
    saved = analysis.save_cached(tmp_path, clip, measures([], key="k"))
    assert analysis.load_cached(tmp_path, clip, "k") is not None
    assert [p.name for p in tmp_path.iterdir()] == [saved.name]  # no temp file left
    monkeypatch.setattr(
        Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("x"))
    )
    with pytest.raises(PermissionError):
        analysis.save_cached(tmp_path, clip, measures([], key="k2"))
    assert [p.name for p in tmp_path.iterdir()] == [saved.name]


def test_the_cache_key_follows_the_library_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    clip = clip_record(proxy)
    key = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS)
    monkeypatch.setattr(analysis, "versions", lambda: {"opencv": "6.0"})
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS) != key


def test_a_broken_or_outdated_cache_is_ignored(tmp_path: Path) -> None:
    clip = clip_record(tmp_path / "p.mp4")
    saved = analysis.save_cached(tmp_path, clip, measures([], key="old"))
    assert analysis.load_cached(tmp_path, clip, "old") is not None
    assert analysis.load_cached(tmp_path, clip, "new") is None
    saved.write_text("{broken", encoding="utf-8")
    assert analysis.load_cached(tmp_path, clip, "old") is None


# ------------------------------------------------------------------------------ refusals


class Failing:
    def __call__(self, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 1, b"", b"line 1\n\nInvalid data found\n")


def fake_tools(run: Any = None, popen: Any = None) -> Tools:
    return Tools("ffmpeg", "ffprobe", run=run or Failing(), popen=popen or subprocess.Popen)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "error", "info": None}, "not a usable clip"),
        ({"proxy_status": "failed"}, "no valid proxy"),
        ({"proxy_path": ""}, "no valid proxy"),
        ({"proxy_path": "none.mp4"}, "proxy of DJI_20261112_0010.MP4 is missing"),
    ],
)
def test_analyse_refuses_clips_without_a_usable_proxy(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    if changes.get("proxy_path") == "none.mp4":
        changes["proxy_path"] = str(tmp_path / "none.mp4")
    clip = clip_record(tmp_path / "p.mp4", **changes)
    with pytest.raises(AnalysisError, match=message):
        analyse(clip, ANALYSIS, WHOLE, tmp_path, fake_tools())


def test_tool_failures_are_reported_plainly(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    tools = fake_tools()
    with pytest.raises(AnalysisError, match="ffprobe cannot read the size"):
        analysis.proxy_size(proxy, tools)
    with pytest.raises(AnalysisError, match=r"scene detection failed on .*: Invalid data found"):
        analysis.scene_cuts(proxy, 0.3, (0, 0, 96, 54), tools)
    with pytest.raises(AnalysisError, match="loudness measurement failed"):
        analysis.loudness(proxy, tools)
    assert analysis._last_line("") == "no message"


def test_a_tiny_usable_area_is_refused(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")

    def size(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 0, b"20,20\n", b"")

    with pytest.raises(AnalysisError, match=r"usable area of .* is too small"):
        analyse(clip_record(proxy), ANALYSIS, DASHBOARD, tmp_path, fake_tools(run=size))


def test_a_failed_frame_sampling_is_reported(tmp_path: Path) -> None:
    script = (
        "import sys; sys.stdout.buffer.write(bytes(10)); sys.stderr.write('bad proxy'); sys.exit(1)"
    )

    def popen(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    frames = analysis.sampled_frames(tmp_path / "p.mp4", 2, (0, 0, 4, 2), fake_tools(popen=popen))
    with pytest.raises(AnalysisError, match=r"frame sampling failed on .*: bad proxy"):
        list(frames)


# -------------------------------------------------------------------------- real ffmpeg


@pytest.fixture
def proxy_with_a_cut(tmp_path: Path) -> Path:
    """8 s, 960x540: testsrc for 4 s, then colour bars (a hard cut at 4 s), with a tone."""
    path = tmp_path / "proxy.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=960x540:rate=30",
         "-f", "lavfi", "-i", "smptebars=duration=4:size=960x540:rate=30",
         "-f", "lavfi", "-i", "sine=duration=8:frequency=440",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_real_analysis_and_its_cache(proxy_with_a_cut: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    clip = clip_record(proxy_with_a_cut)
    found = analyse(clip, ANALYSIS, DASHBOARD, cache, Tools.find())
    assert found.box == (0, 0, 960, 383)  # the bottom 29 % (dashboard) is left out
    assert found.cuts == [4.0]
    assert len(found.samples) == 16 and found.samples[-1][0] == 7.5
    assert found.samples[8][4] > 0.05  # the cut shows as motion
    assert found.color_range == "tv" and found.exposure is not None
    assert len(found.exposure) == len(found.samples)
    assert all(0 <= c <= 1 and 0 <= b <= 1 for c, b in found.exposure)
    assert 0.2 < found.samples[0][2] < 0.8  # testsrc: mid brightness on the raw luma
    assert found.loudness is not None and -25 < found.loudness[5][1] < -18
    shots = candidates(found, ANALYSIS)
    assert [(c.start, c.end) for c in shots] == [(0, 4), (4, 8)]
    assert all(-25 < (c.audio_lufs or 0) < -18 for c in shots)
    # The second call reads the cache: no tool runs at all.
    real = Tools.find()
    no_tools = Tools("ffmpeg", "ffprobe", run=Failing(), version=real.version)
    again = analyse(clip, ANALYSIS, DASHBOARD, cache, no_tools)
    assert again == found
    no_audio = clip_record(proxy_with_a_cut, audio=False)
    fresh = analyse(no_audio, ANALYSIS, WHOLE, tmp_path / "other", Tools.find())
    assert fresh.loudness is None and fresh.box == (0, 0, 960, 540)


def test_frames_of_an_unexpected_size_are_refused(tmp_path: Path) -> None:
    script = "import sys; sys.stdout.buffer.write(bytes(10))"  # 8-byte frames: 2 bytes left

    def popen(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    frames = analysis.sampled_frames(tmp_path / "p.mp4", 2, (0, 0, 4, 2), fake_tools(popen=popen))
    with pytest.raises(AnalysisError, match="unexpected size"):
        list(frames)


def scripted(script: str) -> Tools:
    def popen(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    return fake_tools(popen=popen)


def test_a_flood_of_ffmpeg_messages_does_not_block() -> None:
    """2 MB of messages (far more than a pipe holds) before the frames: no deadlock."""
    script = (
        "import sys; sys.stderr.write(('bad frame' + chr(10)) * 200000); sys.stderr.flush(); "
        "sys.stdout.buffer.write(bytes(48))"
    )
    frames = list(analysis.sampled_frames(Path("p.mp4"), 2, (0, 0, 4, 2), scripted(script)))
    assert len(frames) == 2


def test_a_hung_ffmpeg_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis, "TIMEOUT", 0.5)
    frames = analysis.sampled_frames(
        Path("p.mp4"), 2, (0, 0, 4, 2), scripted("import time; time.sleep(60)")
    )
    with pytest.raises(AnalysisError, match="timed out after"):
        list(frames)


def test_stopping_early_ends_ffmpeg() -> None:
    script = (
        "import sys, time; sys.stdout.buffer.write(bytes(24)); sys.stdout.flush(); time.sleep(60)"
    )
    started: list[subprocess.Popen[bytes]] = []
    tools = scripted(script)
    real_popen = tools.popen

    def popen(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        started.append(real_popen(command, **kwargs))
        return started[-1]

    frames = analysis.sampled_frames(Path("p.mp4"), 2, (0, 0, 4, 2), fake_tools(popen=popen))
    assert next(frames).shape == (2, 4, 3)
    frames.close()  # e.g. the measuring failed: ffmpeg must not keep running
    assert started[0].poll() is not None


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_a_proxy_that_starts_late_is_measured_from_its_start(
    proxy_with_a_cut: Path, tmp_path: Path
) -> None:
    late = tmp_path / "late.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(proxy_with_a_cut), "-c", "copy",
                    "-output_ts_offset", "1.5", str(late)], check=True)  # fmt: skip
    found = analyse(clip_record(late), ANALYSIS, WHOLE, tmp_path / "c", Tools.find())
    assert found.cuts == [4.0]  # not 5.5: the same clock as the samples
    assert found.samples[0][0] == 0.0 and found.samples[8][4] > 0.05  # the cut at sample 8


def test_profiles_follow_edges_and_fast_motion_and_faces_are_fractions() -> None:
    frame = np.zeros((40, 80, 3), np.uint8)
    frame[:, 60:70] = 255  # a bright bar on the right: its edges
    later = frame.copy()
    later[:, :8] = 200  # something rushing past on the left edge
    boxes = [(8.0, 4.0, 16.0, 20.0)]  # x, y, w, h in pixels
    found = measure([frame, later], fps=2, detect=lambda f: boxes)
    profile = found.edges[0]
    assert max(range(len(profile)), key=profile.__getitem__) >= len(profile) * 0.7
    fast = found.fast[1]
    assert fast[0] == 1.0 and fast[5] == 1.0 and sum(fast[7:]) == 0.0  # the left 8 px only
    assert found.faces[0] == [(0.1, 0.1, 0.2, 0.5)]
    assert found.people is None  # not looked for
    tall = [(40.0, 0.0, 20.0, 40.0)]
    people = measure([frame, later], fps=2, detect_people=lambda f: tall)
    assert people.people == [[(0.5, 0.0, 0.25, 1.0)], [(0.5, 0.0, 0.25, 1.0)]]


def test_candidates_carry_the_largest_face_and_the_mean_profile() -> None:
    samples = [(t / 2, 100.0, 0.45, 0.0, 0.03) for t in range(12)]
    left, right = [1.0] + [0.0] * 63, [0.0] * 63 + [1.0]
    seen = [[(0.0, 0.0, 0.1, 0.2)] if i in (3, 5) else [] for i in range(12)]
    edges = [left if i % 2 else right for i in range(12)]
    fast = [[1.0] * 64 if i == 0 else [0.5] * 64 for i in range(12)]  # sample 0 not counted
    data = measures(samples, duration=6.0, edges=edges, fast=fast, faces=seen)
    (only,) = candidates(data, ANALYSIS)
    assert only.face_share == 0.02  # seen in 2 samples
    assert only.edges[0] == 0.5 and only.edges[-1] == 0.5
    assert only.fast == tuple([0.5] * 64)


def test_the_cache_key_follows_the_face_settings(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    clip = clip_record(proxy)
    faces = load_scenes_settings().faces
    without = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS)
    with_faces = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, faces)
    stricter = faces.model_copy(update={"min_confidence": 0.9})
    assert (
        len(
            {without, with_faces, analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, stricter)}
        )
        == 3
    )


def test_a_face_in_a_single_sample_does_not_count() -> None:
    samples = [(t / 2, 100.0, 0.45, 0.0, 0.03) for t in range(12)]
    data = measures(samples, duration=6.0,
                    faces=[[(0, 0, 0.5, 0.5)] if i == 4 else [] for i in range(12)])  # fmt: skip
    (only,) = candidates(data, ANALYSIS)
    assert only.face_share == 0.0


def test_face_boxes_are_cut_to_the_frame() -> None:
    frame = np.zeros((40, 80, 3), np.uint8)
    found = measure([frame], fps=2, detect=lambda f: [(-8.0, 30.0, 16.0, 20.0)])
    assert found.faces[0] == [(0.0, 0.75, 0.1, 0.25)]


def test_the_cache_needs_one_entry_per_sample() -> None:
    with pytest.raises(ValueError, match="one entry per sample"):
        measures([(0.0, 1.0, 0.5, 0.0, 0.0)], edges=[])


# ------------------------------------------------------------------------------- exposure

EXPOSURE = Exposure()  # margins 4 / 4, penalty from 0.5 %, exclude above 2 % blown, 5 % crushed


def test_levels_follow_the_colour_range() -> None:
    assert analysis.Levels.of("tv") == analysis.Levels(16.0, 235.0)
    assert analysis.Levels.of("") == analysis.Levels(16.0, 235.0)  # untagged: limited
    assert analysis.Levels.of("pc") == analysis.FULL_RANGE


def test_exposure_on_limited_and_full_range_luma() -> None:
    limited = analysis.Levels.of("tv")
    # one row each: 20 (crushed: 16 + 4), 21, 128, 230, 231 (blown: 235 - 4), 253 (super-white)
    plane = np.array([[20, 21, 128, 230, 231, 253]], np.uint8)
    bright, crushed, blown = analysis.exposure_of(plane, limited, EXPOSURE)
    assert crushed == pytest.approx(1 / 6) and blown == pytest.approx(2 / 6)
    assert 0 < bright < 1
    # full range: the same margins scaled by 255/219 (4 -> 4.66): <= 4 crushed, >= 251 blown
    full = np.array([[4, 5, 250, 251]], np.uint8)
    _, crushed, blown = analysis.exposure_of(full, analysis.FULL_RANGE, EXPOSURE)
    assert crushed == 0.25 and blown == 0.25
    black, white = np.full((2, 2), 16, np.uint8), np.full((2, 2), 235, np.uint8)
    assert analysis.exposure_of(black, limited, EXPOSURE)[0] == 0
    assert analysis.exposure_of(white, limited, EXPOSURE)[0] == 1


def test_exposure_score_and_exclusion() -> None:
    assert exposure_score(0.005, 0.005, EXPOSURE) == 1
    assert exposure_score(0.0, 0.0125, EXPOSURE) == pytest.approx(0.5)  # half-way to 2 %
    assert exposure_score(0.0275, 0.0, EXPOSURE) == pytest.approx(0.5)  # half-way to 5 %
    assert exposure_score(0.06, 0.0, EXPOSURE) == 0
    assert not overexposed(0.05, 0.02, EXPOSURE)  # at the limit: still used
    assert overexposed(0.0501, 0, EXPOSURE) and overexposed(0, 0.0201, EXPOSURE)


def test_candidates_use_the_mean_exposure_shares() -> None:
    samples = [(t / 2, 400.0, 0.45, 0.0, 0.03) for t in range(12)]
    glare = [(0.0, 0.3 if i == 4 else 0.0) for i in range(12)]  # one sample: 30 % blown
    (only,) = candidates(measures(samples, duration=6.0, exposure=glare), ANALYSIS, EXPOSURE)
    assert only.blown == 0.025 and only.overexposed and only.exposure_score == 0
    (clean,) = candidates(measures(samples, duration=6.0), ANALYSIS, EXPOSURE)
    assert clean.exposure_score == 1 and not clean.overexposed and clean.crushed == 0


def test_total_counts_the_exposure_weight() -> None:
    candidate = Candidate("c", 0, 6, 1, 1, 0, 0, sharpness_score=1.0, brightness_score=1.0,
                          motion_score=1.0, audio_lufs=None, exposure_score=0.0)  # fmt: skip
    weighted = Scoring(sharpness=1, brightness=1, motion=1, face_penalty=2, exposure=1)
    assert candidate.total(weighted) == 0.75


def test_measure_refuses_luma_that_does_not_match_the_frames() -> None:
    frame = np.full((4, 6), 100, np.uint8)
    with pytest.raises(AnalysisError, match="luma planes do not match"):
        measure([frame, frame], fps=2, luma=[frame])
    with pytest.raises(AnalysisError, match="luma planes do not match"):
        measure([frame], fps=2, luma=[frame, frame])
    with pytest.raises(AnalysisError, match="luma planes do not match"):
        measure([frame], fps=2, luma=[np.zeros((2, 2), np.uint8)])
    found = measure([frame], fps=2, luma=[np.full((4, 6), 16, np.uint8)],
                    levels=analysis.Levels.of("tv"))  # fmt: skip
    assert found.exposure == [(1.0, 0.0)] and found.samples[0][2] == 0  # all crushed black


def test_measures_need_one_exposure_entry_per_sample() -> None:
    with pytest.raises(ValueError, match="exposure must have one entry per sample"):
        measures([(0.0, 1, 0.5, 0, 0)], exposure=[])


def test_the_cache_key_follows_the_exposure_margins(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    clip = clip_record(proxy)
    base = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS)
    wider = Exposure(shadow_margin=8.0)
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, None, wider) != base
    looser = Exposure(exclude_blown=0.05)  # scoring only: the raw measures stay valid
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, None, looser) == base


def test_an_unreadable_colour_range_is_reported(tmp_path: Path) -> None:
    with pytest.raises(AnalysisError, match="cannot read the colour range"):
        analysis.color_range(tmp_path / "p.mp4", fake_tools())


def test_luma_frames_are_gray_planes() -> None:
    script = "import sys; sys.stdout.buffer.write(bytes(range(8)) * 2)"
    frames = list(analysis.sampled_frames(Path("p.mp4"), 2, (0, 0, 4, 2), scripted(script),
                                          luma=True))  # fmt: skip
    assert len(frames) == 2 and frames[0].shape == (2, 4) and frames[0][1, 3] == 7


def test_calibration_spreads_the_total_without_reordering() -> None:
    anchors = [[0.516, 0.3], [0.829, 0.6], [0.902, 0.9]]
    assert analysis.calibrated(0.516, anchors) == pytest.approx(0.3)
    assert analysis.calibrated(0.8655, anchors) == pytest.approx(0.75)
    assert analysis.calibrated(-0.2, anchors) == 0 and analysis.calibrated(1.0, anchors) == 1
    assert analysis.calibrated(0.42, []) == 0.42  # no anchors: the raw mean
    raws = [i / 100 for i in range(101)]
    totals = [analysis.calibrated(r, anchors) for r in raws]
    assert totals == sorted(totals)
    candidate = Candidate("c", 0, 6, 1, 1, 0, 0, sharpness_score=1.0, brightness_score=0.5,
                          motion_score=0.0, audio_lufs=None)  # fmt: skip
    scoring = Scoring(sharpness=1, brightness=1, motion=1, face_penalty=2, calibration=anchors)
    assert candidate.total(scoring) == round(analysis.calibrated(0.5, anchors), 4)


# ------------------------------------------------------------------------------------ sun


def sky(sun_at: tuple[int, int] | None = None, level: int = 180) -> np.ndarray:
    """A 960x420 limited-range frame: sky at `level`, a dark street below, and optionally a
    saturated sun disk (r 12) with a halo fading over about 100 px."""
    frame = np.full((420, 960), level, np.float32)
    frame[260:] = 60
    if sun_at is not None:
        yy, xx = np.mgrid[0:420, 0:960]
        d = np.hypot(yy - sun_at[0], xx - sun_at[1])
        halo = 235 - (235 - level) * np.clip((d - 12) / 100, 0, 1)
        frame = np.maximum(frame, np.where(d < 12, 235, halo))
    return frame.astype(np.uint8)


def test_the_sun_with_a_halo_is_found_and_bright_sky_is_not() -> None:
    tv = analysis.Levels.of("tv")
    assert analysis.sun_in_frame(sky((120, 500)), tv)
    assert not analysis.sun_in_frame(sky(), tv)  # no peak above 0.9
    assert not analysis.sun_in_frame(sky(level=230), tv)  # bright flat sky: no fall-off
    edge = sky()
    edge[:, 600:] = 235  # a white facade: bright, but its ring is dark on one side
    assert not analysis.sun_in_frame(edge, tv)
    assert not analysis.sun_in_frame(sky((5, 500)), tv)  # at the very edge: not counted
    tiny = np.full((20, 30), 235, np.uint8)  # a tiny frame: rings fall outside, no warning
    assert not analysis.sun_in_frame(tiny, tv)


def test_measure_flags_the_sun_per_sample() -> None:
    planes = [sky((120, 500)), sky()]
    frames = [p.copy() for p in planes]
    found = measure(frames, fps=2, luma=planes, levels=analysis.Levels.of("tv"))
    assert found.sun == [1, 0]


def test_candidates_carry_the_sun_share_and_it_counts_against_the_total() -> None:
    samples = [(t / 2, 400.0, 0.45, 0.0, 0.03) for t in range(12)]
    suns = [1 if i < 6 else 0 for i in range(12)]
    (only,) = candidates(measures(samples, duration=6.0, sun=suns), ANALYSIS)
    assert only.sun_share == 0.5
    weights = Scoring(sharpness=1, brightness=1, motion=1, face_penalty=2, sun_penalty=2)
    clean = only.__class__(**{**only.__dict__, "sun_share": 0.0})
    assert only.total(weights) == pytest.approx(clean.total(weights) - 2 * 0.5 / 3, abs=1e-4)
    with pytest.raises(ValueError, match="sun must have one entry per sample"):
        measures([(0.0, 1, 0.5, 0, 0)], sun=[])


# ----------------------------------------------------------------------------------- looks


def test_look_hash_and_distance() -> None:
    frame = np.tile(np.linspace(16, 235, 160, dtype=np.float32), (90, 1)).astype(np.uint8)
    same = analysis.look_hash(frame)
    assert len(same) == 64 and analysis.look_distance(same, analysis.look_hash(frame)) == 0.0
    noisy = np.random.default_rng(7).integers(16, 236, (90, 160)).astype(np.uint8)
    far = analysis.look_distance(same, analysis.look_hash(noisy))
    assert 0.3 < far < 0.7
    assert analysis.look_distance("0" * 64, "f" * 64) == 1.0


def test_measure_and_candidates_carry_the_looks() -> None:
    planes = [sky(), sky((120, 500))]
    found = measure([p.copy() for p in planes], fps=2, luma=planes, levels=analysis.Levels.of("tv"))
    assert found.looks == [analysis.look_hash(p) for p in planes]
    samples = [(t / 2, 400.0, 0.45, 0.0, 0.03) for t in range(12)]
    looks = [f"{i:064x}" for i in range(12)]
    (only,) = candidates(measures(samples, duration=6.0, looks=looks), ANALYSIS)
    assert only.looks == (looks[0], looks[6], looks[11])
    with pytest.raises(ValueError, match="looks must have one entry per sample"):
        measures([(0.0, 1, 0.5, 0, 0)], looks=[])


def test_people_must_have_one_entry_per_sample() -> None:
    samples = [(0.0, 100.0, 0.45, 0.0, 0.0), (0.5, 100.0, 0.45, 0.0, 0.03)]
    with pytest.raises(ValueError, match="people must have one entry per sample"):
        measures(samples, people=[[]])


def test_candidates_carry_the_second_tallest_person() -> None:
    samples = [(i / 2, 100.0, 0.45, 0.0, 0.03) for i in range(40)]
    people = [[(0.1, 0.1, 0.1, 0.2)] for _ in samples]
    people[3] = [(0.1, 0.1, 0.2, 0.9)]  # one sample alone: a detector glitch does not count
    people[4] = [(0.1, 0.1, 0.2, 0.5), (0.5, 0.1, 0.1, 0.3)]
    found = candidates(measures(samples, people=people), ANALYSIS)
    assert found[0].person_share == 0.5
    assert candidates(measures(samples), ANALYSIS)[0].person_share == 0.0


def test_the_cache_key_covers_people(tmp_path: Path) -> None:
    proxy = tmp_path / "p.mp4"
    proxy.write_bytes(b"x")
    clip = clip_record(proxy)
    people = load_scenes_settings().people
    base = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS)
    with_people = analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, people=people)
    assert with_people != base
    stricter = people.model_copy(update={"min_confidence": 0.7})
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, people=stricter) != with_people
    closer = people.model_copy(update={"close_px": 100.0})  # framing only: the same measures
    assert analysis.cache_key(clip, proxy, ANALYSIS, WHOLE, TOOLS, people=closer) == with_people


def test_real_analysis_looks_for_people(proxy_with_a_cut: Path, tmp_path: Path) -> None:
    people = load_scenes_settings().people
    found = analyse(
        clip_record(proxy_with_a_cut), ANALYSIS, WHOLE, tmp_path, Tools.find(), people=people
    )
    assert found.people is not None and len(found.people) == len(found.samples)
