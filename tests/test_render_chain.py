"""Stage 7c: the video chain (render/chain.py)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_scenes_plan import CLIPS, PROFILES, make

from vienna_daily.contracts.scenes import Shot, ShotPlan
from vienna_daily.render import chain
from vienna_daily.render.chain import (
    ChainError,
    Segment,
    VideoSettings,
    encoder_args,
    gain,
    held,
    join,
    load_video_settings,
    pick_encoder,
    render_videos,
    section_fades,
)
from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.proof import ProofError
from vienna_daily.render.windows import shot_windows
from vienna_daily.scenes.analysis import Tools

S = load_privacy_settings()
WIDE, TALL = PROFILES["long_16x9"], PROFILES["vertical_9x16"]


@pytest.fixture(scope="module")
def plan() -> ShotPlan:
    return make(CLIPS)


class FakeDetectors:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image: np.ndarray[Any, Any]) -> list[Box]:
        self.calls += 1
        return [Box("face", 200, 200, 80, 80, 0.9)]


def synthetic(missing: int = 0) -> Any:
    def frames(
        shot: Shot, box: tuple[int, int, int, int], fps: float
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        w, h = box[2] - box[0], box[3] - box[1]
        count = round((shot.end - shot.start) * fps) - missing
        for i in range(count):
            image = np.full((h, w, 3), 128, np.uint8)
            image[::7, :, 1] = 255  # detail the pixelation must flatten
            image.flags.writeable = False  # as the ffmpeg stream gives it
            yield i / fps, image

    return frames


# --------------------------------------------------------------------------------- settings


def test_the_committed_video_settings() -> None:
    assert load_video_settings() == VideoSettings(shots_per_section=6, fade_seconds=0.5)


def test_bad_video_settings_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "render.yaml"
    path.write_text("profiles: {}\nvideo: {shots_per_section: 0}\n", encoding="utf-8")
    with pytest.raises(ChainError, match="shots_per_section"):
        load_video_settings(path)
    path.write_text("profiles: {}\n", encoding="utf-8")
    assert load_video_settings(path) == VideoSettings()


# ------------------------------------------------------------------------------------ fades


def test_fades_only_between_sections() -> None:
    fades = section_fades(13, VideoSettings(shots_per_section=6))
    assert [i for i, f in enumerate(fades) if f[1]] == [5, 11]
    assert [i for i, f in enumerate(fades) if f[0]] == [6, 12]
    assert section_fades(6, VideoSettings(shots_per_section=6)) == [(False, False)] * 6


def test_gain_ramps_at_faded_ends() -> None:
    assert [gain(i, 10, (True, False), 3) for i in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert [gain(i, 10, (False, True), 3) for i in range(6, 10)] == [1.0, 0.75, 0.5, 0.25]
    assert gain(0, 10, (True, True), 0) == 1.0  # no fade length
    assert gain(5, 10, (False, False), 3) == 1.0


# ---------------------------------------------------------------------------------- privacy


def test_held_gives_each_frame_its_neighbours_areas() -> None:
    images = (np.full((2, 2), i) for i in range(7))
    out = list(held(images, lambda img: [(int(img[0, 0]),) * 4], every=2, reach=1))
    assert [int(img[0, 0]) for img, _ in out] == list(range(7))
    assert [sorted(r[0] for r in areas) for _, areas in out] == [
        [0], [0, 2], [2], [2, 4], [4], [4, 6], [6],
    ]  # fmt: skip


def test_held_refuses_a_frame_out_of_reach() -> None:
    with pytest.raises(ChainError, match="no detected frame within 0 frames"):
        list(held((np.zeros((1, 1)) for _ in range(3)), lambda img: [], every=2, reach=0))


def test_a_stream_error_is_a_chain_error(plan: ShotPlan) -> None:
    def broken(shot: Shot, box: Any, fps: float) -> Iterator[Any]:
        raise ProofError("ffmpeg stopped (exit 1)")
        yield  # a generator

    shot = plan.shots[0]
    stats = chain.ShotStats(shot.id)
    windows = shot_windows(plan, shot.id)
    with pytest.raises(ChainError, match="ffmpeg stopped"):
        list(chain.privacy_frames(shot, windows, broken, FakeDetectors(), S,  # type: ignore[arg-type]
                                  (3840, 2160), stats))  # fmt: skip
    with pytest.raises(ChainError, match="has no output window"):
        list(chain.privacy_frames(shot, [], broken, FakeDetectors(), S,  # type: ignore[arg-type]
                                  (3840, 2160), stats))  # fmt: skip


# --------------------------------------------------------------------------------- encoding


def test_encoder_args_follow_the_profile() -> None:
    x264 = encoder_args("libx264", WIDE)
    assert x264[:2] == ["-c:v", "libx264"] and "yuv420p" in x264 and "-an" in x264
    assert x264[x264.index("-b:v") + 1] == WIDE.video_bitrate
    qsv = encoder_args("h264_qsv", TALL)
    assert qsv[:2] == ["-c:v", "h264_qsv"] and "nv12" in qsv and "30000/1001" in qsv


def test_the_first_working_encoder_is_picked() -> None:
    calls: list[str] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        encoder = command[command.index("-c:v") + 1]
        calls.append(encoder)
        if encoder == "h264_qsv":
            return SimpleNamespace(returncode=1, stderr=b"no Quick Sync device")
        return SimpleNamespace(returncode=0, stderr=b"")

    assert pick_encoder(Tools("ffmpeg", "ffprobe", run=run), WIDE) == "libx264"
    assert calls == ["h264_qsv", "libx264"]


def test_no_working_encoder_is_an_error() -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        if "h264_qsv" in command:
            raise subprocess.TimeoutExpired(command, 120)
        return SimpleNamespace(returncode=1, stderr=b"unknown encoder")

    with pytest.raises(ChainError, match=r"h264_qsv: .*timed out.*libx264: unknown encoder"):
        pick_encoder(Tools("ffmpeg", "ffprobe", run=run), WIDE)


class DeadEncoder:
    """An ffmpeg that exits at once with an error."""

    def __init__(self, command: list[str], stdin: Any, stderr: Any) -> None:
        stderr.write(b"Invalid argument")
        self.stdin = SimpleNamespace(closed=False, write=self._write, close=self._close)
        self.returncode: int | None = None

    def _write(self, data: bytes) -> None:
        raise BrokenPipeError

    def _close(self) -> None:
        self.stdin.closed = True

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 1
        return 1

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


def test_a_dead_encoder_is_reported(tmp_path: Path) -> None:
    tools = Tools("ffmpeg", "ffprobe", popen=DeadEncoder)
    segment = Segment(tools, WIDE, "libx264", tmp_path / "s.mp4")
    with pytest.raises(ChainError, match=r"encoding s\.mp4 failed \(exit 1\): Invalid argument"):
        segment.write(np.zeros((2, 2, 3), np.uint8))


def test_a_hung_encoder_is_killed(tmp_path: Path) -> None:
    class Hung(DeadEncoder):
        def wait(self, timeout: float | None = None) -> int:
            if timeout is not None and self.returncode is None:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return self.returncode or 0

    segment = Segment(Tools("ffmpeg", "ffprobe", popen=Hung), WIDE, "libx264", tmp_path / "s.mp4")
    with pytest.raises(ChainError, match=r"failed \(exit -1\)"):
        segment.finish()


def test_a_failed_join_is_reported(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stderr=b"Impossible to open")

    with pytest.raises(ChainError, match=r"joining the segments into v\.mp4 failed: Impossible"):
        join(Tools("ffmpeg", "ffprobe", run=run), [tmp_path / "a.mp4"], tmp_path / "v.mp4")
    assert "a.mp4'" in (tmp_path / "v.txt").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------ chain


def test_hdr_sources_are_refused(plan: ShotPlan) -> None:
    clip = plan.clips[0]
    info = clip.info.model_copy(update={"color_transfer": "arib-std-b67"})
    hdr = plan.model_copy(update={"clips": (clip.model_copy(update={"info": info}),
                                            *plan.clips[1:])})  # fmt: skip
    with pytest.raises(ChainError, match="is HDR \\(arib-std-b67\\): no tone mapping"):
        render_videos(hdr, PROFILES, synthetic(), FakeDetectors(), S,  # type: ignore[arg-type]
                      VideoSettings(), Tools.find(), Path("unused"))  # fmt: skip


def test_a_profile_missing_from_render_yaml_is_refused(plan: ShotPlan) -> None:
    with pytest.raises(ChainError, match=r"profiles not in render\.yaml: vertical_9x16"):
        render_videos(plan, {"long_16x9": WIDE}, synthetic(), FakeDetectors(),  # type: ignore[arg-type]
                      S, VideoSettings(), Tools.find(), Path("unused"))  # fmt: skip


def test_a_shot_read_only_in_part_is_never_rendered(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)
    with pytest.raises(ChainError, match=r"shot s\d{3}: only 6 of about 12 frames"):
        render_videos(plan, PROFILES, synthetic(missing=6), FakeDetectors(), S,  # type: ignore[arg-type]
                      VideoSettings(), Tools.find(), tmp_path,
                      {"long_16x9": "libx264", "vertical_9x16": "libx264"})  # fmt: skip
    assert not list(tmp_path.glob("*-video.mp4"))


def test_the_chain_end_to_end(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)  # 12 frames a shot: a fast test
    detectors = FakeDetectors()
    v = VideoSettings(shots_per_section=6, fade_seconds=2.0)  # a 2-frame ramp at 2 fps
    tools = Tools.find()
    encoders: Any = {"long_16x9": "libx264", "vertical_9x16": "libx264"}
    result = render_videos(plan, PROFILES, synthetic(), detectors, S, v, tools,  # type: ignore[arg-type]
                           tmp_path, encoders)  # fmt: skip
    every = S.detection.every_nth_frame
    assert len(result.shots) == len(plan.shots)  # every shot detected once, for both profiles
    assert all(s.frames == 12 and s.detected == 12 // every for s in result.shots)
    assert detectors.calls == sum(s.detected for s in result.shots)
    assert result.shots[0].found == {"face": 12 // every}
    for name, pick in plan.profiles.items():
        video = result.videos[name]
        assert video.encoder == "libx264" and video.frames == 12 * len(pick.shots)
        probe = subprocess.run(
            [tools.ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames,width,height", "-of", "json",
             str(video.path)], capture_output=True, check=True,
        )  # fmt: skip
        stream = json.loads(probe.stdout)["streams"][0]
        profile = PROFILES[name]
        assert (stream["width"], stream["height"]) == (profile.width, profile.height)
        assert int(stream["nb_read_frames"]) == video.frames
