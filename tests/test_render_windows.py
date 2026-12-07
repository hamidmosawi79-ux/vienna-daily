"""Stage 7b: the output windows of a check frame (where it reaches a video, at what scale)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_render_inputs import a_plan

from vienna_daily.render.windows import (
    Window,
    WindowError,
    centred,
    clip_windows,
    frame_windows,
    output_sizes,
    region,
    shot_windows,
)


def test_a_window_clips_boxes_to_its_part() -> None:
    w = Window("16:9", 100, 100, 200, 100, 0.5)
    assert w.clip((50, 120, 100, 20)) == (100, 120, 50, 20)
    assert w.clip((0, 0, 50, 50)) is None


def test_plan_shots_use_the_windows_of_their_profiles(tmp_path: Path) -> None:
    plan = a_plan(tmp_path)
    assert output_sizes(plan) == {"16:9": (1920, 1080), "9:16": (1080, 1920)}
    for shot in plan.shots:
        found = shot_windows(plan, shot.id)
        vertical = any(plan.profiles[p].vertical for p in shot.profiles)
        assert [w.profile for w in found] == (["16:9", "9:16"] if vertical else ["16:9"])
        wide = found[0]
        assert (wide.x, wide.w) == (shot.crop_16x9.x, shot.crop_16x9.width)
        assert wide.scale == pytest.approx(1080 / shot.crop_16x9.height)
        assert frame_windows(plan, shot.id, shot.clip, 1.26) == found
    with pytest.raises(WindowError, match="shot s999 is not in the plan"):
        shot_windows(plan, "s999")


def test_extra_frames_use_the_centred_windows_the_planner_would_make(tmp_path: Path) -> None:
    uhd = centred((0, 0, 3840, 1684), "16:9", (1920, 1080), 1.0)
    assert uhd == Window("16:9", 422, 0, 2994, 1684, 1080 / 1684)  # as the real plan: 2994 wide
    tall = centred((0, 0, 3840, 1684), "9:16", (1080, 1920), 1.26)
    assert tall is not None and (tall.w, tall.h, tall.x) == (946, 1684, 1446)
    assert centred((0, 0, 1920, 1080), "9:16", (1080, 1920), 1.26) is None  # 1.78x: too much
    assert centred((0, 0, 1080, 1920), "16:9", (1920, 1080), 1.0) is None  # portrait: 16:9 never
    portrait = centred((0, 0, 1080, 1920), "9:16", (1080, 1920), 1.26)
    assert portrait == Window("9:16", 0, 0, 1080, 1920, 1.0)
    plan = a_plan(tmp_path)
    clip = plan.clips[0]
    assert frame_windows(plan, "", clip.path, 1.26) == clip_windows(plan, clip, 1.26)
    with pytest.raises(WindowError, match="is not a clip of the plan"):
        frame_windows(plan, "", "elsewhere.MP4", 1.26)


def test_the_largest_output_of_an_orientation_sets_its_scale(tmp_path: Path) -> None:
    plan = a_plan(tmp_path)
    name, pick = next((n, p) for n, p in plan.profiles.items() if not p.vertical)
    uhd = pick.model_copy(update={"width": 3840, "height": 2160})
    more = plan.model_copy(update={"profiles": {**plan.profiles, "uhd": uhd}})
    assert output_sizes(more)["16:9"] == (3840, 2160)
    assert output_sizes(more.model_copy(update={"profiles": {"uhd": uhd, name: pick}}))["16:9"] == (
        3840,
        2160,
    )


def test_the_region_holds_every_window() -> None:
    assert region([]) is None
    windows = [Window("16:9", 400, 0, 3000, 1684, 0.64), Window("9:16", 1400, 0, 946, 1684, 1.1)]
    assert region(windows) == (400, 0, 3400, 1684)
