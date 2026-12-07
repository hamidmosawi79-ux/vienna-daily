"""The dashboard measure: a static band at the bottom, found in the mean of moving frames."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vienna_daily.scenes import usable
from vienna_daily.scenes.analysis import AnalysisError

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def drive(edge_row: int, frames: int = 12, height: int = 100, width: int = 160) -> list[np.ndarray]:
    """Random moving scenery above a still dark dashboard whose top edge is at `edge_row`."""
    rng = np.random.default_rng(7)
    out = []
    for _ in range(frames):
        frame = rng.integers(60, 200, (height, width), dtype=np.uint8)
        frame[edge_row:] = 30
        out.append(frame)
    return out


def test_the_band_is_found_with_its_margin() -> None:
    band = usable.bottom_band(usable.mean_frame(drive(78)))
    assert band == pytest.approx(0.22 + usable.MARGIN, abs=0.011)  # rows 78..99 of 100


def test_a_still_scene_reads_taller_and_the_session_takes_the_largest_rounded_up() -> None:
    still = drive(78)
    for frame in still:
        frame[40:42] = 250  # a sharp static scene edge higher up (a parked car's view)
        frame[42:78] = 120
    parked = usable.bottom_band(usable.mean_frame(still))
    moving = usable.bottom_band(usable.mean_frame(drive(78)))
    assert parked >= moving
    assert usable.session([0.21, 0.214, 0.216]) == 0.22
    assert usable.session([0.27]) == 0.27
    with pytest.raises(ValueError, match="no bands"):
        usable.session([])


def test_too_few_frames_are_refused() -> None:
    with pytest.raises(AnalysisError, match="at least 5 frames, got 2"):
        usable.mean_frame(drive(78, frames=2))
    with pytest.raises(AnalysisError, match="got 0"):
        usable.mean_frame([])


@pytest.fixture
def dashboard_proxy(tmp_path: Path) -> Path:
    """12 s of moving test pattern with a black bar over the bottom 25 % (a dashboard)."""
    path = tmp_path / "dash.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=duration=12:size=320x180:rate=10",
         "-vf", "drawbox=x=0:y=135:w=320:h=45:color=black:t=fill,"
                "scroll=horizontal=0.01:vertical=0,drawbox=x=0:y=135:w=320:h=45:color=black:t=fill",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not available")
def test_cli_on_a_real_proxy(
    dashboard_proxy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    short = tmp_path / "short.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=1:size=320x180:rate=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(short)],
        check=True,
    )  # fmt: skip
    assert usable.main([str(dashboard_proxy), str(short), "--fps", "1"]) == 0
    out = capsys.readouterr().out
    assert "short.mp4: not measured" in out
    band = float(out.split("session: bottom ")[1].split()[0])
    assert 0.24 <= band <= 0.28  # 45 of 180 rows + the margin
    assert usable.main([str(short)]) == 1
