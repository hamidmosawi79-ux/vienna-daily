"""scenes.framing (6c): the face penalty and the 16:9 / 9:16 crop windows."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from vienna_daily.contracts.clip import MediaInfo
from vienna_daily.contracts.scenes import UsableArea
from vienna_daily.scenes.analysis import Candidate, Tools, analyse, candidates
from vienna_daily.scenes.framing import (
    EXCLUDED_16X9,
    EXCLUDED_FACE,
    EXCLUDED_PERSON,
    face_penalty,
    frame,
    person_penalty,
    place,
    upright_size,
)
from vienna_daily.scenes.settings import load_scenes_settings

SETTINGS = load_scenes_settings()  # the committed config/scenes.yaml
FACES = SETTINGS.faces
PEOPLE = SETTINGS.people.model_copy(update={"close_px": 360.0, "exclude_px": 720.0})
# the placement mechanism is tested at centre bias 0.5; the committed value is checked below
CROP = SETTINGS.crop.model_copy(update={"center_bias": 0.5})
MAX_UP = CROP.max_upscale_9x16
DASHBOARD = SETTINGS.usable_area_for("DJI_20261112_0010.MP4")
WHOLE = SETTINGS.usable_area_for("DJI_20250101_0009.MP4")


def info(width: int = 3840, height: int = 2160, rotation: int = -180) -> MediaInfo:
    return MediaInfo(duration=60, width=width, height=height, fps=59.94, codec="hevc",
                     pix_fmt="yuv420p10le", bit_depth=10, color_transfer="bt709",
                     color_primaries="bt709", rotation=rotation, has_audio=True,
                     creation_time="2026-11-12T10:00:00.000000Z")  # fmt: skip


def candidate(
    energy: tuple[float, ...] = (), face_share: float = 0.0, person_share: float = 0.0
) -> Candidate:
    return Candidate("D:/footage/DJI_20261112_0010.MP4", 0, 6, 100, 0.45, 0, 0.03, 1, 1, 1,
                     None, face_share=face_share, person_share=person_share,
                     edges=energy)  # fmt: skip


def test_the_committed_rules() -> None:
    assert DASHBOARD.bottom == 0.29 and DASHBOARD.rule == "DJI_20261112*"
    assert WHOLE.rule is None and MAX_UP == 1.26


def test_upright_size() -> None:
    assert upright_size(info()) == (3840, 2160)
    assert upright_size(info(rotation=90)) == (2160, 3840)
    assert upright_size(info(rotation=-90)) == (2160, 3840)


def test_face_penalty_steps() -> None:
    assert face_penalty(0.0, FACES) == (0.0, False, False)
    assert face_penalty(FACES.closeup_area, FACES) == (0.0, False, False)
    penalty, closeup, excluded = face_penalty(0.05, FACES)  # half way from 0.02 to 0.08
    assert penalty == 0.5 and closeup and not excluded
    assert face_penalty(FACES.exclude_area, FACES) == (1.0, True, True)


def test_place_centres_uniform_detail() -> None:
    assert place((), (), 0.25, CROP) == pytest.approx(0.375)  # no profile: centred
    assert place(tuple([1 / 64] * 64), (), 0.25, CROP) == pytest.approx(0.375)
    assert place((1.0,), (), 1.0, CROP) == 0.0 and place((1.0,), (), 1.2, CROP) == 0.0


def test_place_moves_only_for_clearly_more_detail() -> None:
    right = tuple([0.0] * 48 + [1 / 16] * 16)  # all detail in the right quarter
    assert place(right, (), 0.25, CROP) == pytest.approx(0.75)
    left = tuple([1 / 16] * 16 + [0.0] * 48)
    assert place(left, (), 0.25, CROP) == pytest.approx(0.0)
    slightly = tuple([0.55 / 32] * 32 + [0.45 / 32] * 32)  # 55 % left, 45 % right
    assert place(slightly, (), 0.25, CROP) == pytest.approx(0.375)  # stays centred


def test_fast_motion_at_the_side_keeps_the_window_centred() -> None:
    edges = tuple([0.5 / 48] * 48 + [0.5 / 16] * 16)  # the right quarter holds half the edges
    assert place(edges, (), 0.25, CROP) == pytest.approx(0.75)  # detail alone would move it
    rushing = tuple([0.0] * 48 + [0.8] * 16)  # ... but it is roadside motion (blur)
    assert place(edges, rushing, 0.25, CROP) == pytest.approx(0.375)
    no_bias = CROP.model_copy(update={"center_bias": 0.0, "fast_motion_penalty": 0.0})
    assert place(edges, rushing, 0.25, no_bias) == pytest.approx(0.75)


@pytest.mark.parametrize("width", [0.71, 0.2245])  # the 16:9 and 9:16 windows above a dashboard
def test_both_windows_weigh_motion_alike(width: float) -> None:
    centred = (1 - width) / 2
    detail_left = tuple([0.7 / 32] * 32 + [0.3 / 32] * 32)  # 70 % of the detail on the left
    slow = tuple([0.1] * 32 + [0.0] * 32)  # a little fast motion there
    assert place(detail_left, slow, width, CROP) < centred - 0.05  # both move left
    rushing = tuple([1.0] * 32 + [0.0] * 32)  # the left side is all roadside motion
    assert place(detail_left, rushing, width, CROP) >= centred  # neither moves left


def test_4k_with_the_dashboard_rule() -> None:
    framing = frame(candidate(tuple([0.0] * 48 + [1 / 16] * 16)), info(), DASHBOARD, FACES, CROP)
    wide, tall = framing.crop_16x9, framing.crop_9x16
    assert wide is not None and tall is not None and framing.excluded == ""
    # above the dashboard: 2160 * 0.71 = 1534 rows
    assert (wide.width, wide.height, wide.y, wide.upscale) == (2726, 1534, 0, 0.704)
    assert (tall.width, tall.height, tall.y, tall.upscale) == (862, 1534, 0, 1.2516)
    assert tall.upscale > 1.0  # flagged in the plan and on the contact sheet
    assert tall.x + tall.width <= 3840 and tall.x >= 2880 - 2  # where the energy is
    assert wide.x + wide.width <= 3840 and wide.x % 2 == 0 and tall.x % 2 == 0


def test_4k_without_a_rule_uses_the_whole_frame() -> None:
    framing = frame(candidate(), info(), WHOLE, FACES, CROP)
    assert framing.crop_16x9 is not None and framing.crop_9x16 is not None
    assert (framing.crop_16x9.width, framing.crop_16x9.height) == (3840, 2160)
    assert framing.crop_16x9.upscale == 0.5
    assert (framing.crop_9x16.width, framing.crop_9x16.height) == (1214, 2160)
    assert framing.crop_9x16.x == 1312  # no profile: centred (1313, rounded to even)
    assert framing.crop_9x16.upscale == 0.8889


def test_1080p_is_16x9_only_and_never_upscaled() -> None:
    framing = frame(candidate(), info(1920, 1080, 0), WHOLE, FACES, CROP)
    assert framing.crop_16x9 is not None and framing.crop_16x9.upscale == 1.0
    assert framing.crop_9x16 is None and framing.excluded == ""


def test_a_usable_area_below_1080_rows_cannot_be_16x9() -> None:
    framing = frame(candidate(), info(1920, 1080, 0), DASHBOARD, FACES, CROP)
    assert framing.crop_16x9 is None and framing.crop_9x16 is None
    assert framing.excluded == EXCLUDED_16X9


def test_a_narrow_usable_area_uses_its_full_width() -> None:
    narrow = UsableArea(top=0, bottom=0, left=0.2, right=0.2, rule="narrow*")
    framing = frame(candidate(), info(), narrow, FACES, CROP)
    wide = framing.crop_16x9
    assert wide is not None and (wide.width, wide.height) == (2304, 1296)
    assert (wide.x, wide.y, wide.upscale) == (768, 432, 0.8333)  # centred vertically
    assert framing.crop_9x16 is not None and framing.crop_9x16.height == 2160


def test_a_too_narrow_usable_area_cannot_be_16x9() -> None:
    narrow = UsableArea(top=0, bottom=0, left=0.3, right=0.3, rule="narrow*")
    framing = frame(candidate(), info(), narrow, FACES, CROP)  # 1536 x 864: 1.25x
    assert framing.excluded == EXCLUDED_16X9 and framing.crop_16x9 is None


def test_faces_penalise_or_exclude() -> None:
    near = frame(candidate(face_share=0.05), info(), WHOLE, FACES, CROP)
    assert near.face_closeup and near.face_penalty == 0.5 and near.excluded == ""
    close = frame(candidate(face_share=0.2), info(), WHOLE, FACES, CROP)
    assert close.excluded == EXCLUDED_FACE and close.crop_16x9 is not None


def test_a_portrait_source_is_framed_upright() -> None:
    framing = frame(candidate(), info(3840, 2160, 90), WHOLE, FACES, CROP)
    assert framing.crop_9x16 is not None and framing.crop_9x16.height == 3840
    assert framing.crop_16x9 is not None and framing.crop_16x9.width == 2160


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not available",
)
def test_real_faces_pass_and_framing(tmp_path: Path) -> None:
    """The real YuNet runs on every sampled frame (no faces in a test pattern)."""
    from test_scenes_analysis import ANALYSIS, clip_record

    proxy = tmp_path / "proxy.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=4:size=960x540:rate=30", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(proxy)], check=True)  # fmt: skip
    clip = clip_record(proxy, duration=4.0, audio=False)
    found = analyse(clip, ANALYSIS, DASHBOARD, tmp_path / "cache", Tools.find(), FACES)
    assert found.face_confidence == FACES.min_confidence
    assert len(found.faces) == len(found.samples) == 8 and not any(found.faces)
    (shot,) = candidates(found, ANALYSIS)
    framing = frame(shot, clip.info or info(), DASHBOARD, FACES, CROP)
    assert framing.crop_9x16 is not None and framing.crop_9x16.upscale == 1.2516


def test_a_small_source_with_a_dashboard_is_excluded_not_a_crash() -> None:
    framing = frame(candidate(), info(1280, 720, 0), DASHBOARD, FACES, CROP)  # 511 rows
    assert framing.excluded == EXCLUDED_16X9 and framing.crop_16x9 is None


def test_odd_usable_edges_give_even_offsets() -> None:
    odd = UsableArea(top=0.0005, bottom=0.0, left=0.0003, right=0.0, rule="odd*")
    framing = frame(candidate(tuple([0.0] * 63 + [1.0])), info(), odd, FACES, CROP)
    for window in (framing.crop_16x9, framing.crop_9x16):
        assert window is not None
        assert window.x % 2 == 0 and window.y % 2 == 0 and window.width % 2 == 0
        assert window.height % 2 == 0 and window.x + window.width <= 3840
        assert window.y + window.height <= 2160 and window.x >= 1 and window.y >= 1


def test_the_committed_centre_bias_keeps_a_one_sided_detail_window_centred() -> None:
    assert SETTINGS.crop.center_bias == 1.0
    edges = tuple([0.5 / 48] * 48 + [0.5 / 16] * 16)  # the right quarter holds half the edges
    assert place(edges, (), 0.25, SETTINGS.crop) == pytest.approx(0.375)  # 0.5 moved it


def test_person_penalty_steps() -> None:
    assert person_penalty(100.0, PEOPLE) == (0.0, False)
    assert person_penalty(360.0, PEOPLE) == (0.0, False)
    assert person_penalty(540.0, PEOPLE) == (0.5, False)
    assert person_penalty(720.0, PEOPLE) == (1.0, True)


def test_people_close_to_the_camera_are_penalised_or_excluded() -> None:
    # 4K, whole frame: the 9:16 window (2160 rows -> 1920) is the larger scale, 0.889
    far = frame(candidate(person_share=0.1), info(), WHOLE, FACES, CROP, people=PEOPLE)
    assert far.person_px == 192.0 and far.person_penalty == 0.0 and far.excluded == ""
    near = frame(candidate(person_share=0.28125), info(), WHOLE, FACES, CROP, people=PEOPLE)
    assert near.person_px == 540.0 and near.person_penalty == 0.5 and near.excluded == ""
    close = frame(candidate(person_share=0.4), info(), WHOLE, FACES, CROP, people=PEOPLE)
    assert close.excluded == EXCLUDED_PERSON and close.crop_16x9 is not None
    unchecked = frame(candidate(person_share=0.9), info(), WHOLE, FACES, CROP)
    assert unchecked.excluded == "" and unchecked.person_penalty == 0.0


def test_a_16x9_only_source_uses_the_16x9_scale_for_people() -> None:
    # 1080p: no 9:16 window, the 16:9 scale is 1.0
    near = frame(candidate(person_share=0.5), info(1920, 1080), WHOLE, FACES, CROP, people=PEOPLE)
    assert near.crop_9x16 is None and near.person_px == 540.0 and near.person_penalty == 0.5


def test_the_person_penalty_lowers_the_total() -> None:
    scoring = SETTINGS.scoring
    c = candidate()
    assert c.total(scoring, 0.0, 0.5) < c.total(scoring) or c.total(scoring) == 0.0
    assert scoring.person_penalty > 0
