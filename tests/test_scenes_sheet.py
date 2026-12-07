"""scenes.sheet and scenes.preview (6e): the contact sheet, the offset report, the test crop."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from test_scenes_plan import CLIPS, clip, make

from vienna_daily.contracts.scenes import CropWindow, ShotPlan
from vienna_daily.ingest.index import fingerprint
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.preview import crop_preview
from vienna_daily.scenes.sheet import (
    CYAN,
    GREEN,
    TILE_W,
    contact_sheet,
    grab_frame,
    offset,
    offset_report,
    proxy_frames,
    tile,
    write_png,
)

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
PLAN = make(CLIPS)


def grey(clip_path: str, seconds: float) -> np.ndarray:
    return np.full((540, 960, 3), 90, np.uint8)


def moved(plan: ShotPlan, shot_id: str, x: int) -> ShotPlan:
    shots = tuple(
        s.model_copy(update={"crop_16x9": s.crop_16x9.model_copy(update={"x": x})})
        if s.id == shot_id else s
        for s in plan.shots
    )  # fmt: skip
    return plan.model_copy(update={"shots": shots})


def test_offsets_are_fractions_of_the_usable_width() -> None:
    clips = {c.path: c for c in PLAN.clips}
    shot = PLAN.shots[0]
    window = CropWindow(x=0, y=0, width=1920, height=1080, upscale=0.5625)
    assert offset(window, clips[shot.clip]) == -0.25  # centre 960 vs 1920, of 3840
    assert offset(window.model_copy(update={"x": 960}), clips[shot.clip]) == 0.0


def test_the_offset_report_counts_centred_and_shifted() -> None:
    (wide, tall) = offset_report(PLAN)
    assert wide.startswith(f"16:9 windows: {len(PLAN.profiles['long_16x9'].shots)}; centred ")
    assert "shifted 0 (left 0, right 0)" in wide and wide.endswith("; none")  # flat detail
    assert tall.startswith(f"9:16 windows: {len(PLAN.profiles['vertical_9x16'].shots)};")
    first = next(s.id for s in PLAN.shots if "20261112" in s.clip)  # 2726 wide of 3840
    shifted = offset_report(moved(PLAN, first, 0))[0]  # at x=0
    assert "shifted 1 (left 1, right 0)" in shifted and "10-25%: 1" in shifted
    assert f"largest 15% left ({first})" in shifted  # (1363 - 1920) / 3840 = -14.5 %
    only_wide = PLAN.model_copy(update={"profiles": {"long_16x9": PLAN.profiles["long_16x9"]}})
    assert len(offset_report(only_wide)) == 1  # no vertical windows: no 9:16 line


def test_bands_of_the_offset_report() -> None:
    no_rule = next(c for c in PLAN.clips if c.usable_area.rule is None)
    shot = next(s for s in PLAN.shots if s.clip == no_rule.path)
    # the whole frame is 3840 wide and the 16:9 window too: make it narrower to move it
    narrow = shot.crop_16x9.model_copy(update={"width": 1920, "height": 1080, "x": 1920 + 960})
    plan = PLAN.model_copy(update={"shots": tuple(
        s.model_copy(update={"crop_16x9": narrow}) if s.id == shot.id else s for s in PLAN.shots
    )})  # fmt: skip
    line = offset_report(plan)[0]
    assert ">25%: 1" in line and f"largest 50% right ({shot.id})" in line


def test_a_tile_shows_the_windows() -> None:
    clips = {c.path: c for c in PLAN.clips}
    shot = next(s for s in PLAN.shots if s.crop_9x16 is not None and "20261112" in s.clip)
    image = tile(shot, clips[shot.clip], grey(shot.clip, 0), shot.profiles, True)
    assert image.shape[1] == TILE_W
    scale = TILE_W / 3840
    left = round(shot.crop_16x9.x * scale)
    assert tuple(image[50, left]) == GREEN
    tall = shot.crop_9x16
    assert tall is not None
    assert tuple(image[50, round(tall.x * scale) + 1]) == CYAN
    below = round(1534 * scale) + 3  # under the dashboard line: darkened
    assert image[below, 5].mean() < 90


def test_the_sheet_and_its_png(tmp_path: Path) -> None:
    warned = PLAN.model_copy(update={"warnings": ("unused footage left: 4.0 plans (below 7)",)})
    faced = warned.model_copy(update={"shots": tuple(
        s.model_copy(update={"face_closeup": True}) for s in warned.shots
    )})  # fmt: skip
    sheet = contact_sheet(faced, grey)
    rows = -(-len(PLAN.profiles["long_16x9"].shots) // 4)
    assert sheet.shape[1] == 4 * TILE_W + 5 * 8 and sheet.shape[0] > rows * 270
    target = tmp_path / "out" / "plan.png"
    write_png(target, sheet)
    written = cv2.imread(str(target))
    assert written is not None and written.shape == sheet.shape
    assert [p.name for p in target.parent.iterdir()] == ["plan.png"]
    with pytest.raises(AnalysisError, match="cannot encode"):
        write_png(tmp_path / "bad.png", np.zeros((0, 0, 3), np.uint8))


class Failing:
    def __call__(self, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args, 1, b"", b"Invalid data found")


def test_grab_frame_errors() -> None:
    with pytest.raises(AnalysisError, match=r"no frame at 1.0 s"):
        grab_frame(Path("p.mp4"), 1.0, Tools("ffmpeg", "ffprobe", run=Failing()))


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_grab_frame_from_a_real_proxy(tmp_path: Path) -> None:
    proxy = tmp_path / "proxy.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=duration=2:size=960x540:rate=30", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(proxy)], check=True)  # fmt: skip
    frame_at = proxy_frames({"D:/footage/a.MP4": proxy}, Tools.find())
    assert frame_at("D:/footage/a.MP4", 1.0).shape == (540, 960, 3)


# ------------------------------------------------------------------------------ test crop


def with_source(plan: ShotPlan, source: Path, transfer: str = "bt709") -> tuple[ShotPlan, str]:
    """`plan` with its first dashboard-clip 9:16 shot's clip pointing at `source`."""
    shot = next(s for s in plan.shots if s.crop_9x16 is not None and "20261112" in s.clip)
    clips = tuple(
        c.model_copy(update={
            "path": str(source),
            "fingerprint": fingerprint(source, source.stat().st_size),
            "info": c.info.model_copy(update={"color_transfer": transfer}),
        }) if c.path == shot.clip else c
        for c in plan.clips
    )  # fmt: skip
    shots = tuple(
        s.model_copy(update={"clip": str(source), "start": 0.0, "end": 1.0})
        if s.clip == shot.clip else s
        for s in plan.shots
    )  # fmt: skip
    return plan.model_copy(update={"clips": clips, "shots": shots}), shot.id


def test_test_crop_refusals(tmp_path: Path) -> None:
    tools = Tools("ffmpeg", "ffprobe", run=Failing())
    with pytest.raises(AnalysisError, match="has no shot s999"):
        crop_preview(PLAN, "s999", tmp_path, "p", tools)
    shot = PLAN.shots[0].model_copy(update={"crop_9x16": None})
    no_tall = PLAN.model_copy(update={"shots": (shot, *PLAN.shots[1:])})
    with pytest.raises(AnalysisError, match="has no 9:16 window"):
        crop_preview(no_tall, shot.id, tmp_path, "p", tools)
    first = next(s for s in PLAN.shots if s.crop_9x16 is not None)
    with pytest.raises(AnalysisError, match="is not available"):
        crop_preview(PLAN, first.id, tmp_path, "p", tools)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x" * 100)
    plan, sid = with_source(PLAN, source)
    source.write_bytes(b"y" * 100)
    with pytest.raises(AnalysisError, match="changed since the plan was made"):
        crop_preview(plan, sid, tmp_path, "p", tools)
    plan, sid = with_source(PLAN, source)
    (tmp_path / f"p-{sid}-9x16.mp4").write_bytes(b"old")
    with pytest.raises(AnalysisError, match="already exists"):
        crop_preview(plan, sid, tmp_path, "p", tools)
    (tmp_path / f"p-{sid}-9x16.mp4").unlink()
    with pytest.raises(AnalysisError, match="test crop failed: Invalid data found"):
        crop_preview(plan, sid, tmp_path / "out", "p", tools)
    assert not (tmp_path / "out" / f"p-{sid}-9x16.mp4").exists()


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_a_real_test_crop_at_the_real_upscale(tmp_path: Path) -> None:
    source = tmp_path / "DJI_20261112_0010.MP4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=duration=1:size=3840x2160:rate=30", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(source)],
                   check=True)  # fmt: skip
    dashboard = make([clip("DJI_20261112_0010.MP4"), clip("DJI_20261112_0011.MP4"),
                      clip("DJI_20261112_0013.MP4"), clip("DJI_20261112_0014.MP4"),
                      clip("DJI_20250101_0012.MP4")])  # fmt: skip
    plan, sid = with_source(dashboard, source, transfer="arib-std-b67")
    out, notes = crop_preview(plan, sid, tmp_path / "crops", "plan", Tools.find(), seconds=1)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "json", str(out)],
                           capture_output=True, check=True)  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (1080, 1920)
    assert "upscaled 1.25x to 1080x1920 (lanczos)" in notes[0]
    assert notes[1].startswith("HDR source (arib-std-b67): not tone-mapped")


class Hanging:
    def __init__(self, leave: Path | None = None) -> None:
        self.leave = leave

    def __call__(self, command: list[str], **kwargs: Any) -> Any:
        if self.leave is not None:
            self.leave.write_bytes(b"partial")
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))


def test_hung_ffmpeg_is_an_error_and_leaves_no_partial_crop(tmp_path: Path) -> None:
    with pytest.raises(AnalysisError, match="timed out"):
        grab_frame(Path("p.mp4"), 1.0, Tools("ffmpeg", "ffprobe", run=Hanging()))
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x" * 100)
    plan, sid = with_source(PLAN, source)
    target = tmp_path / "out" / f"p-{sid}-9x16.mp4"
    (tmp_path / "out").mkdir()
    with pytest.raises(AnalysisError, match="the test crop timed out"):
        crop_preview(
            plan, sid, tmp_path / "out", "p", Tools("ffmpeg", "ffprobe", run=Hanging(target))
        )
    assert not target.exists()


def test_plans_without_a_profile_are_errors_not_tracebacks() -> None:
    no_tall = PLAN.model_copy(update={"profiles": {"long_16x9": PLAN.profiles["long_16x9"]}})
    sid = next(s.id for s in PLAN.shots if s.crop_9x16 is not None)
    with pytest.raises(AnalysisError, match="has no vertical profile"):
        crop_preview(no_tall, sid, Path(), "p", Tools("ffmpeg", "ffprobe", run=Failing()))
    no_wide = PLAN.model_copy(
        update={"profiles": {"vertical_9x16": PLAN.profiles["vertical_9x16"]}}
    )
    with pytest.raises(AnalysisError, match="no horizontal shots to show"):
        contact_sheet(no_wide, grey)


def test_notes_wrap_and_end_in_dots_when_too_long() -> None:
    from vienna_daily.scenes.sheet import wrap

    short = wrap("no usable-area rule; exposure: 198 of 550 excluded", 468)
    assert short == ["no usable-area rule; exposure: 198 of 550 excluded"]
    lines = wrap(" ".join(["word"] * 40), 120)
    assert len(lines) == 2 and lines[-1].endswith("...")
    assert wrap("", 100) == []
    assert wrap("x" * 80, 60, lines=1)[0].endswith("...")  # one long word
