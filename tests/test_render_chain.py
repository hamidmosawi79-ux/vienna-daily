"""Stage 7c: the video chain (render/chain.py)."""

from __future__ import annotations

import functools
import json
import math
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from test_scenes_plan import CLIPS, PROFILES, make

from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.contracts.scenes import Shot, ShotPlan
from vienna_daily.overlay.brand import load_brand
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
from vienna_daily.render.masks import hold
from vienna_daily.render.privacy_masks import MaskStore, shot_masks, write_all
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.proof import ProofError
from vienna_daily.render.windows import Window, region, shot_windows
from vienna_daily.scenes.analysis import Tools

S = load_privacy_settings()
WIDE, TALL = PROFILES["long_16x9"], PROFILES["vertical_9x16"]
OVERLAY = OverlayText(
    title="Vienna fact",
    english="Vienna's trams carry many passengers each year.",
    persian="ترامواهای وین هر سال مسافران زیادی را جابه‌جا می‌کنند.",
    source="Source: wien.gv.at",
)


@pytest.fixture(scope="module")
def plan() -> ShotPlan:
    return make(CLIPS)


KEY: dict[str, Any] = {"plan_sha256": "ab" * 32, "grid": {"every_nth_frame": 2}}
NOWHERE = MaskStore(Path("unused"), KEY)  # for refusals before any mask is read


def store(plan: ShotPlan, folder: Path, short: int = 0) -> MaskStore:
    """Proof masks of every shot: a face at (200, 200, 80, 80) of the region, every frame
    (`short`: that many detected frames fewer)."""
    every = S.detection.every_nth_frame
    masks = []
    for shot in plan.shots:
        box = region(shot_windows(plan, shot.id))
        assert box is not None
        x, y = box[0] + 200, box[1] + 200
        n = math.ceil(round((shot.end - shot.start) * chain.OUTPUT_FPS) / every) - short
        face = Box("face", x, y, 80, 80, 0.9)
        masks.append(shot_masks(KEY, shot, [[face]] * n, [[(x, y, x + 80, y + 80)]] * n))
    write_all(folder, masks)
    return MaskStore(folder, KEY)


def synthetic(missing: int = 0) -> Any:
    """A stream of `round(seconds * fps) - missing` frames (negative: more than planned)."""

    def frames(
        shot: Shot, box: tuple[int, int, int, int], every: int
    ) -> Iterator[tuple[float, np.ndarray[Any, Any]]]:
        assert every == 1  # the render reads every frame of the grid
        fps = chain.OUTPUT_FPS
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
    settings = load_video_settings()
    assert settings == VideoSettings(shots_per_section=6, fade_seconds=0.5)
    assert settings.lut == chain.DEFAULT_LUT
    assert settings.lut_path.is_file()


def test_bad_video_settings_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "render.yaml"
    path.write_text("profiles: {}\nvideo: {shots_per_section: 0}\n", encoding="utf-8")
    with pytest.raises(ChainError, match="shots_per_section"):
        load_video_settings(path)
    path.write_text("profiles: {}\n", encoding="utf-8")
    assert load_video_settings(path) == VideoSettings()
    path.write_text("profiles: {}\nvideo: {lut: missing.cube}\n", encoding="utf-8")
    with pytest.raises(ChainError, match="video LUT not found"):
        load_video_settings(path)


# ------------------------------------------------------------------------------------ fades


def test_fades_only_between_sections() -> None:
    fades = section_fades(13, VideoSettings(shots_per_section=6))
    assert [i for i, f in enumerate(fades) if f[1]] == [5, 11]
    assert [i for i, f in enumerate(fades) if f[0]] == [6, 12]
    assert section_fades(6, VideoSettings(shots_per_section=6)) == [(False, False)] * 6


def test_gain_ramps_at_faded_ends() -> None:
    third = pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    assert [gain(i, 10, (True, False), 3) for i in range(4)] == third  # from black
    assert [gain(i, 10, (False, True), 3) for i in range(9, 5, -1)] == third  # to black
    assert gain(10, 10, (False, True), 3) == 0.0  # never negative
    assert gain(0, 10, (True, True), 0) == 1.0  # no fade length
    assert gain(5, 10, (False, False), 3) == 1.0


def test_captions_share_each_text_window() -> None:
    parts = [Path("1.png"), Path("2.png"), Path("3.png")]
    shown = chain._caption_times(parts, WIDE.text, 9000, 30.0)  # first 30 s, last 20 s
    assert [(c.path.name, c.start, c.end) for c in shown] == [
        ("1.png", 0, 300), ("2.png", 300, 600), ("3.png", 600, 900),
        ("1.png", 8400, 8600), ("2.png", 8600, 8800), ("3.png", 8800, 9000),
    ]  # fmt: skip
    whole = chain._caption_times(parts, TALL.text, 1000, 30.0)
    assert [(c.start, c.end) for c in whole] == [(0, 333), (333, 667), (667, 1000)]


def test_caption_windows_never_overlap_in_a_short_video() -> None:
    shown = chain._caption_times([Path("1.png")], WIDE.text, 1200, 30.0)  # 40 s < 30 s + 20 s
    assert [(c.start, c.end) for c in shown] == [(0, 900), (900, 1200)]
    assert len(chain._caption_times([Path("1.png")], WIDE.text, 600, 30.0)) == 1


def test_shots_show_exactly_one_caption_per_frame() -> None:
    captions = chain._caption_times([Path(f"{i}.png") for i in range(5)], TALL.text, 1620, 29.97)
    seen = []
    for start in range(0, 1620, 180):
        frames: dict[int, str] = {}
        for path, enable in chain._shot_captions(captions, start, 180):
            first, last = (int(x) for x in enable[len("between(n,") : -1].split(","))
            for n in range(first, min(last, 179) + 1):
                assert n not in frames
                frames[n] = path.name
        assert len(frames) == 180
        seen += [frames[n] for n in range(180)]
    assert seen == sorted(seen)
    assert set(seen) == {f"{i}.png" for i in range(5)}


def test_a_shot_outside_the_text_windows_has_no_caption() -> None:
    captions = chain._caption_times([Path("1.png")], WIDE.text, 5400, 29.97)
    assert chain._shot_captions(captions, 1800, 180) == []


def test_a_segment_composites_its_captions_in_turn(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def popen(command: list[str], **kwargs: Any) -> DeadEncoder:
        commands.append(command)
        return DeadEncoder(command, **kwargs)

    for overlays in ([(Path("a.png"), "A"), (Path("b.png"), "B")], []):
        Segment(Tools("ffmpeg", "ffprobe", popen=popen), WIDE, "libx264", tmp_path / "s.mp4",
                Path(chain.DEFAULT_LUT), overlays)  # fmt: skip
    two, none = (c[c.index("-filter_complex") + 1] for c in commands)
    assert "[v0][1:v]overlay=0:0:shortest=1:enable='A'[v1]" in two
    assert "[v1][2:v]overlay=0:0:shortest=1:enable='B'[v2]" in two
    assert commands[0][commands[0].index("-map") + 1] == "[v2]"
    assert "overlay" not in none
    assert commands[1][commands[1].index("-map") + 1] == "[v0]"


def test_real_ffmpeg_changes_the_caption_at_the_exact_frame(tmp_path: Path) -> None:
    tools = Tools.find()
    profile = WIDE.model_copy(update={"width": 320, "height": 180})
    colors = {"red": (255, 0, 0, 255), "blue": (0, 0, 255, 255)}
    for name, color in colors.items():
        Image.new("RGBA", (320, 180), color).save(tmp_path / f"{name}.png")
    captions = [chain.Caption(tmp_path / "red.png", 0, 14),
                chain.Caption(tmp_path / "blue.png", 14, 20)]  # fmt: skip
    target = tmp_path / "s.mp4"
    segment = Segment(tools, profile, "libx264", target, load_video_settings().lut_path,
                      chain._shot_captions(captions, 10, 12))  # fmt: skip
    for _ in range(12):
        segment.write(np.full((180, 320, 3), 128, np.uint8))
    segment.finish()
    raw = subprocess.run(
        [tools.ffmpeg, "-v", "error", "-i", str(target), "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-"], capture_output=True, check=True,
    ).stdout  # fmt: skip
    video = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3)
    red, blue = video[:, 90, 160, 0] > 200, video[:, 90, 160, 2] > 200
    assert [("R" if r else "B" if b else "-") for r, b in zip(red, blue, strict=True)] == list(
        "RRRRBBBBBB--"
    )


def test_profile_captions_use_output_size_and_safe_zone(tmp_path: Path) -> None:
    for profile in (WIDE, TALL):
        paths = chain._profile_captions(OVERLAY, load_brand(), profile, tmp_path)
        assert paths
        zone = profile.safe_zone
        for path in paths:
            with Image.open(path) as image:
                assert image.size == (profile.width, profile.height)
                box = image.getchannel("A").getbbox()
            assert box is not None
            assert box[0] >= zone.left
            assert box[2] <= profile.width - zone.right
            assert box[1] >= zone.top
            assert box[3] <= profile.height - zone.bottom


# ---------------------------------------------------------------------------------- privacy


def test_held_gives_each_frame_its_neighbours_areas() -> None:
    images = (np.full((2, 2), i) for i in range(7))
    out = list(held(images, lambda i, img: [(int(img[0, 0]),) * 4], every=2, reach=1))
    assert [int(img[0, 0]) for img, _ in out] == list(range(7))
    assert [sorted(r[0] for r in areas) for _, areas in out] == [
        [0], [0, 2], [2], [2, 4], [4], [4, 6], [6],
    ]  # fmt: skip


def test_held_refuses_a_frame_out_of_reach() -> None:
    with pytest.raises(ChainError, match="no detected frame within 0 frames"):
        list(held((np.zeros((1, 1)) for _ in range(3)), lambda i, img: [], every=2, reach=0))
    with pytest.raises(ChainError, match="frame 2 has no detected frame within 1 frames"):
        list(held((np.zeros((1, 1)) for _ in range(5)),
                  lambda i, img: [] if i == 0 else None, every=2, reach=1))  # fmt: skip


def test_a_stream_error_is_a_chain_error(plan: ShotPlan, tmp_path: Path) -> None:
    def broken(shot: Shot, box: Any, every: int) -> Iterator[Any]:
        raise ProofError("ffmpeg stopped (exit 1)")
        yield  # a generator

    shot = plan.shots[0]
    stats = chain.ShotStats(shot.id)
    windows = shot_windows(plan, shot.id)
    masks = store(plan, tmp_path).load(shot, 2, round(shot.seconds * chain.OUTPUT_FPS))
    with pytest.raises(ChainError, match="ffmpeg stopped"):
        list(chain.privacy_frames(shot, windows, broken, masks, S, stats))
    with pytest.raises(ChainError, match="has no output window"):
        list(chain.privacy_frames(shot, [], broken, masks, S, stats))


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
    segment = Segment(
        tools,
        WIDE,
        "libx264",
        tmp_path / "s.mp4",
        Path(chain.DEFAULT_LUT),
        [(tmp_path / "overlay.png", "1")],
    )
    with pytest.raises(ChainError, match=r"encoding s\.mp4 failed \(exit 1\): Invalid argument"):
        segment.write(np.zeros((2, 2, 3), np.uint8))


def test_a_missing_encoder_executable_is_a_chain_error(tmp_path: Path) -> None:
    def missing_executable(command: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError("ffmpeg is unavailable")

    tools = Tools("ffmpeg", "ffprobe", popen=missing_executable)
    with pytest.raises(ChainError, match=r"cannot start encoding s\.mp4: ffmpeg is unavailable"):
        Segment(
            tools,
            WIDE,
            "libx264",
            tmp_path / "s.mp4",
            Path(chain.DEFAULT_LUT),
            [(tmp_path / "overlay.png", "1")],
        )


def test_a_broken_encoder_input_close_reports_the_ffmpeg_failure(tmp_path: Path) -> None:
    class BrokenInput(DeadEncoder):
        def _close(self) -> None:
            raise BrokenPipeError("input pipe closed")

    segment = Segment(
        Tools("ffmpeg", "ffprobe", popen=BrokenInput),
        WIDE,
        "libx264",
        tmp_path / "s.mp4",
        Path(chain.DEFAULT_LUT),
        [(tmp_path / "overlay.png", "1")],
    )
    with pytest.raises(ChainError, match=r"encoding s\.mp4 failed \(exit 1\): Invalid argument"):
        segment.finish()


def test_a_hung_encoder_is_killed(tmp_path: Path) -> None:
    class Hung(DeadEncoder):
        def wait(self, timeout: float | None = None) -> int:
            if timeout is not None and self.returncode is None:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return self.returncode or 0

    segment = Segment(
        Tools("ffmpeg", "ffprobe", popen=Hung),
        WIDE,
        "libx264",
        tmp_path / "s.mp4",
        Path(chain.DEFAULT_LUT),
        [(tmp_path / "overlay.png", "1")],
    )
    with pytest.raises(ChainError, match=r"failed \(exit -1\)"):
        segment.finish()


def test_aborted_encoder_closes_input_before_kill(tmp_path: Path) -> None:
    class Hung(DeadEncoder):
        def wait(self, timeout: float | None = None) -> int:
            return 0

    segment = Segment(
        Tools("ffmpeg", "ffprobe", popen=Hung),
        WIDE,
        "libx264",
        tmp_path / "s.mp4",
        Path(chain.DEFAULT_LUT),
        [(tmp_path / "overlay.png", "1")],
    )
    segment.abort()
    assert segment._process.stdin.closed


def test_segment_grades_before_compositing_the_bilingual_overlay(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def popen(command: list[str], **kwargs: Any) -> DeadEncoder:
        commands.append(command)
        return DeadEncoder(command, **kwargs)

    Segment(
        Tools("ffmpeg", "ffprobe", popen=popen),
        WIDE,
        "libx264",
        tmp_path / "s.mp4",
        Path(chain.DEFAULT_LUT),
        [(tmp_path / "overlay.png", "lt(t,30)")],
    )
    graph = commands[0][commands[0].index("-filter_complex") + 1]
    assert graph.index("lut3d=") < graph.index("overlay=")
    assert "enable='lt(t,30)'" in graph
    assert "[v1]" in commands[0]


def test_a_failed_join_is_reported(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stderr=b"Impossible to open")

    with pytest.raises(ChainError, match=r"joining the segments into v\.mp4 failed: Impossible"):
        join(Tools("ffmpeg", "ffprobe", run=run), [tmp_path / "a.mp4"], tmp_path / "v.mp4")
    assert "a.mp4'" in (tmp_path / "v.txt").read_text(encoding="utf-8")


def test_a_missing_ffmpeg_for_join_is_a_chain_error(tmp_path: Path) -> None:
    def missing_executable(command: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError("ffmpeg is unavailable")

    with pytest.raises(
        ChainError, match=r"cannot run ffmpeg to join v\.mp4: ffmpeg is unavailable"
    ):
        join(
            Tools("ffmpeg", "ffprobe", run=missing_executable),
            [tmp_path / "a.mp4"],
            tmp_path / "v.mp4",
        )


# ------------------------------------------------------------------------------------ chain


def test_hdr_sources_are_refused(plan: ShotPlan) -> None:
    clip = plan.clips[0]
    info = clip.info.model_copy(update={"color_transfer": "arib-std-b67"})
    hdr = plan.model_copy(update={"clips": (clip.model_copy(update={"info": info}),
                                            *plan.clips[1:])})  # fmt: skip
    with pytest.raises(ChainError, match="is HDR \\(arib-std-b67\\): no tone mapping"):
        render_videos(hdr, PROFILES, synthetic(), NOWHERE, S,
                      VideoSettings(), Tools.find(), Path("unused"), overlay=OVERLAY,
                      output_dir=Path("unused"))  # fmt: skip


def test_a_profile_missing_from_render_yaml_is_refused(plan: ShotPlan) -> None:
    with pytest.raises(ChainError, match=r"profiles not in render\.yaml: vertical_9x16"):
        render_videos(plan, {"long_16x9": WIDE}, synthetic(), NOWHERE,
                      S, VideoSettings(), Tools.find(), Path("unused"),
                      overlay=OVERLAY, output_dir=Path("unused"))  # fmt: skip


def test_a_plan_without_every_profile_is_refused(plan: ShotPlan, tmp_path: Path) -> None:
    partial = plan.model_copy(update={"profiles": {"long_16x9": plan.profiles["long_16x9"]}})
    with pytest.raises(ChainError, match="no shots for required profiles: vertical_9x16"):
        render_videos(
            partial,
            PROFILES,
            synthetic(),
            NOWHERE,
            S,
            VideoSettings(),
            Tools.find(),
            tmp_path / "work",
            overlay=OVERLAY,
            output_dir=tmp_path / "platforms",
        )
    assert not (tmp_path / "platforms").exists()


def test_a_shot_read_only_in_part_is_never_rendered(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)
    with pytest.raises(ChainError, match=r"shot s\d{3}: only 6 of 12 frames were read"):
        render_videos(plan, PROFILES, synthetic(missing=6), store(plan, tmp_path / "m"), S,
                      VideoSettings(), Tools.find(), tmp_path,
                      {"long_16x9": "libx264", "vertical_9x16": "libx264"},
                      overlay=OVERLAY, output_dir=tmp_path / "platforms")  # fmt: skip
    assert not list(tmp_path.glob("*-video.mp4"))


def test_a_shot_without_its_window_is_a_chain_error(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of 2026-12-08: a missing 9:16 window raised a bare StopIteration."""
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)
    wide_only = [w for w in shot_windows(plan, plan.shots[0].id) if w.profile == "16:9"]
    monkeypatch.setattr(chain, "shot_windows", lambda _plan, _id: wide_only)
    with pytest.raises(ChainError, match=r"shot s\d{3} has no 9:16 window for vertical_9x16"):
        render_videos(plan, PROFILES, synthetic(), store(plan, tmp_path / "m"), S,
                      VideoSettings(), Tools.find(), tmp_path,
                      {"long_16x9": "libx264", "vertical_9x16": "libx264"},
                      overlay=OVERLAY, output_dir=tmp_path / "platforms")  # fmt: skip


def test_the_chain_end_to_end(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)  # 12 frames a shot: a fast test
    masks = store(plan, tmp_path / "masks")
    v = VideoSettings(shots_per_section=6, fade_seconds=2.0)  # a 2-frame ramp at 2 fps
    tools = Tools.find()
    encoders: Any = {"long_16x9": "libx264", "vertical_9x16": "libx264"}
    result = render_videos(plan, PROFILES, synthetic(), masks, S, v, tools, tmp_path,
                           encoders, overlay=OVERLAY,
                           output_dir=tmp_path / "platforms")  # fmt: skip
    every = S.detection.every_nth_frame
    assert len(result.shots) == len(plan.shots)  # every shot detected once, for both profiles
    assert all(s.frames == 12 and s.detected == 12 // every for s in result.shots)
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
    assert set(result.platform_videos) == {"youtube", "instagram", "tiktok", "facebook"}
    for platform, output_videos in result.platform_videos.items():
        assert set(output_videos) == set(PROFILES)
        for profile_name, path in output_videos.items():
            assert path == (
                tmp_path
                / "platforms"
                / platform
                / f"daily_fact_{plan.date}"
                / f"{profile_name}.mp4"
            )
            assert path.read_bytes() == result.videos[profile_name].path.read_bytes()


def area_of(areas: list[list[tuple[int, int, int, int]]], i: int, img: np.ndarray[Any, Any]) -> Any:
    return areas[int(img[0, 0])]


def test_held_matches_masks_hold_on_random_inputs() -> None:
    rng = random.Random(7)
    for _ in range(200):
        count, every = rng.randint(1, 30), rng.randint(1, 4)
        reach = rng.randint(every - 1, every + 2)
        areas: list[list[tuple[int, int, int, int]]] = [
            [(i, rng.randint(0, 9), i + 1, 10)] for i in range(count)
        ]
        detect = functools.partial(area_of, areas)
        streamed = list(held((np.full((1, 1), i) for i in range(count)), detect, every, reach))
        planned = hold([areas[i] if i % every == 0 else None for i in range(count)], reach)
        assert [sorted(a) for _, a in streamed] == [sorted(a) for a in planned]


def test_a_shot_gets_exactly_its_planned_frames() -> None:
    shot = SimpleNamespace(id="s001", clip="c.MP4")
    frames = [np.full((1, 1), i) for i in range(5)]
    assert [int(f[0, 0]) for f in chain.exactly(iter(frames), 4, shot)] == [0, 1, 2, 3]  # type: ignore[arg-type]
    padded = [int(f[0, 0]) for f in chain.exactly(iter(frames), 6, shot)]  # type: ignore[arg-type]
    assert padded == [0, 1, 2, 3, 4, 4]  # one short: the last frame again
    with pytest.raises(ChainError, match="only 5 of 7 frames"):
        list(chain.exactly(iter(frames), 7, shot))  # type: ignore[arg-type]


def test_pixelation_lands_where_the_face_is_with_a_region_offset(plan: ShotPlan) -> None:
    shot = plan.shots[0]
    window = Window("16:9", 400, 300, 1920, 1080, 1.0)  # the region starts at (400, 300)
    stats = chain.ShotStats(shot.id)
    found = Box("face", 600, 500, 80, 80, 0.9)  # source pixels
    masks = shot_masks(KEY, shot, [[found]], [[(600, 500, 680, 580)]])
    out = next(chain.privacy_frames(shot, [window], synthetic(), masks, S, stats))
    face = out[200:280, 200:280, 1]  # the detector's box, in region pixels
    assert face.std() < out[600:680, 600:680, 1].std()  # flattened there, detail elsewhere
    assert out.shape == (1080, 1920, 3) and stats.found["face"] == stats.detected >= 1


def test_concat_entries_quote_apostrophes() -> None:
    assert chain.quoted(Path("C:/a/O'Brien/x.mp4")).endswith("/O'\\''Brien/x.mp4")


def test_an_uncountable_video_is_an_error(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stdout=b"N/A", stderr=b"")

    with pytest.raises(ChainError, match=r"cannot count the frames of v\.mp4"):
        chain.frame_count(Tools("ffmpeg", "ffprobe", run=run), tmp_path / "v.mp4")


def test_a_failed_ffprobe_cannot_return_a_frame_count(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stdout=b"12", stderr=b"probe failed")

    with pytest.raises(ChainError, match=r"cannot count the frames of v\.mp4: probe failed"):
        chain.frame_count(Tools("ffmpeg", "ffprobe", run=run), tmp_path / "v.mp4")


def test_a_joined_video_with_missing_frames_is_refused(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)
    monkeypatch.setattr(chain, "frame_count", lambda tools, path: 1)
    encoders: Any = {"long_16x9": "libx264", "vertical_9x16": "libx264"}
    with pytest.raises(ChainError, match=r"long_16x9-video\.mp4 holds 1 frames, 360 were encoded"):
        render_videos(plan, PROFILES, synthetic(missing=-1), store(plan, tmp_path / "m"), S,
                      VideoSettings(), Tools.find(), tmp_path, encoders,
                      overlay=OVERLAY, output_dir=tmp_path / "platforms")  # fmt: skip


def test_the_render_refuses_masks_that_do_not_fit(
    plan: ShotPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chain, "OUTPUT_FPS", 2.0)
    encoders: Any = {"long_16x9": "libx264", "vertical_9x16": "libx264"}

    def render(masks: MaskStore) -> None:
        render_videos(plan, PROFILES, synthetic(), masks, S, VideoSettings(), Tools.find(),
                      tmp_path / "out", encoders, overlay=OVERLAY,
                      output_dir=tmp_path / "platforms")  # fmt: skip

    good = store(plan, tmp_path / "masks")
    (good.folder / f"{plan.shots[-1].id}.json").unlink()
    with pytest.raises(ChainError, match=rf"no proof masks for shot {plan.shots[-1].id}"):
        render(good)
    assert not (tmp_path / "out").exists()  # refused before anything was encoded
    other = MaskStore(good.folder, {**KEY, "plan_sha256": "cd" * 32})
    with pytest.raises(ChainError, match="made for another plan_sha256"):
        render(other)
    with pytest.raises(ChainError, match="hold 4 detected frames, the shot needs 6"):
        render(store(plan, tmp_path / "short", short=2))
    with pytest.raises(ChainError, match="hold 5 detected frames, the shot needs 6"):
        render(store(plan, tmp_path / "one", short=1))  # even one fewer


def test_with_the_blur_off_every_frame_passes_unchanged(plan: ShotPlan) -> None:
    shot = plan.shots[0]
    windows = shot_windows(plan, shot.id)
    stats = chain.ShotStats(shot.id)
    total = round((shot.end - shot.start) * chain.OUTPUT_FPS)
    count = 0
    for image in chain.privacy_frames(shot, windows, synthetic(missing=1), None, S, stats):
        count += 1
        if count in (1, total):
            assert (image[::7, :, 1] == 255).all() and (image[1::7] == 128).all()
    assert count == stats.frames == total  # one short frame is still padded
    assert stats.detected == 0 and stats.found == {}


def test_no_masks_are_refused_while_the_blur_is_on(plan: ShotPlan, tmp_path: Path) -> None:
    on = S.model_copy(update={"enabled": True})
    with pytest.raises(ChainError, match="no proof masks"):
        render_videos(plan, PROFILES, synthetic(), None, on, VideoSettings(), Tools.find(),
                      tmp_path, overlay=OVERLAY, output_dir=tmp_path / "out")  # fmt: skip
