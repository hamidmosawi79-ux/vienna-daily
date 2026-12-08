"""Stage 7c follow-up: the proof's masks, reused by the render (render/privacy_masks.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_render_inputs import a_plan

from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_masks import (
    MaskError,
    MaskStore,
    mask_key,
    settings_sha256,
    shot_masks,
    write_all,
)
from vienna_daily.render.privacy_settings import load_privacy_settings

S = load_privacy_settings()


def test_the_key_names_plan_models_settings_and_grid() -> None:
    key = mask_key("ab" * 32, S)
    assert key["plan_sha256"] == "ab" * 32 and key["models"]["face_model"]
    assert key["grid"] == {"fps": "30000/1001", "every_nth_frame": S.detection.every_nth_frame}
    blur = S.model_copy(update={"blur": S.blur.model_copy(update={"dilate": 0.5})})
    proof = S.model_copy(update={"proof": S.proof.model_copy(update={"min_head_cover": 0.9})})
    assert settings_sha256(blur) != key["privacy_sha256"]  # shapes the masks
    assert settings_sha256(proof) == key["privacy_sha256"]  # only the sheet's flags


def test_masks_are_saved_and_checked(tmp_path: Path) -> None:
    shot = a_plan(tmp_path).shots[0]
    key = mask_key("ab" * 32, S)
    face = Box("face", 1, 2, 3, 4, 0.9)
    folder = tmp_path / "masks"
    write_all(folder, [shot_masks(key, shot, [[face], []], [[(0, 0, 5, 6)], []])])
    store = MaskStore(folder, key)
    masks = store.load(shot, 2, 4)  # 4 frames, every 2nd: 2 detected
    assert masks.areas == [[(0, 0, 5, 6)], []] and masks.found() == {"face": 1}
    assert store.load(shot, 2, 6).shot == shot.id  # one fewer: held over by the render
    with pytest.raises(MaskError, match="hold 2 detected frames, the shot needs 4"):
        store.load(shot, 2, 8)
    moved = shot.model_copy(update={"start": shot.start + 1})
    with pytest.raises(MaskError, match="another clip or time"):
        store.load(moved, 2, 4)
    with pytest.raises(MaskError, match="another grid, models"):
        MaskStore(folder, {**key, "grid": {}, "models": {}}).load(shot, 2, 4)
    (folder / f"{shot.id}.json").write_text("{", encoding="utf-8")
    with pytest.raises(MaskError, match="unreadable"):
        store.load(shot, 2, 4)


def test_a_new_run_replaces_every_old_mask(tmp_path: Path) -> None:
    plan = a_plan(tmp_path)
    key = mask_key("ab" * 32, S)
    folder = tmp_path / "masks"
    write_all(folder, [shot_masks(key, s, [], []) for s in plan.shots])
    (tmp_path / "masks-new").mkdir()  # left by a run that failed
    write_all(folder, [shot_masks(key, plan.shots[0], [], [])])
    assert [p.stem for p in folder.iterdir()] == [plan.shots[0].id]
    assert not (tmp_path / "masks-new").exists() and not (tmp_path / "masks-old").exists()
