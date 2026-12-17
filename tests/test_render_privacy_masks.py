"""Stage 7c follow-up: the proof's masks, reused by the render (render/privacy_masks.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_render_inputs import a_plan

from vienna_daily.render.detectors import Box
from vienna_daily.render.privacy_masks import (
    MaskError,
    MaskStore,
    ffmpeg_build,
    mask_key,
    settings_sha256,
    shot_masks,
    write_all,
)
from vienna_daily.render.privacy_settings import load_privacy_settings
from vienna_daily.render.windows import Window

S = load_privacy_settings()


def test_the_key_names_plan_models_settings_and_grid() -> None:
    key = mask_key("ab" * 32, S, "ffmpeg version 9.1")
    assert key["plan_sha256"] == "ab" * 32 and key["models"]["face_model"]
    assert key["grid"] == {"fps": "30000/1001", "every_nth_frame": S.detection.every_nth_frame,
                           "ffmpeg": "ffmpeg version 9.1"}  # fmt: skip
    blur = S.model_copy(update={"blur": S.blur.model_copy(update={"dilate": 0.5})})
    proof = S.model_copy(update={"proof": S.proof.model_copy(update={"min_head_cover": 0.9})})
    assert settings_sha256(blur) != key["privacy_sha256"]  # shapes the masks
    for section, name, value in (
        ("detection", "plate_min_confidence", 0.2),
        ("need", "face_min_px", 80.0),
        ("accept", "face_alone", 0.9),
        ("fallback", "head_share", 0.3),
    ):
        part = getattr(S, section).model_copy(update={name: value})
        changed = S.model_copy(update={section: part})
        assert settings_sha256(changed) != key["privacy_sha256"], section
    assert settings_sha256(proof) == key["privacy_sha256"]  # only the sheet's flags


def test_masks_are_saved_and_checked(tmp_path: Path) -> None:
    shot = a_plan(tmp_path).shots[0]
    key = mask_key("ab" * 32, S, "ffmpeg version 9.1")
    face = Box("face", 1, 2, 90, 90, 0.9)
    folder = tmp_path / "masks"
    write_all(folder, [shot_masks(key, shot, [[face], []], [[(0, 0, 5, 6)], []])])
    store = MaskStore(folder, key)
    masks = store.load(shot, 2, 4)  # 4 frames, every 2nd: 2 detected
    assert masks.areas == [[(0, 0, 5, 6)], []] and masks.boxes[1] == []
    window = Window("16:9", 0, 0, 3840, 2160, 0.5)
    assert masks.found(S, [window]) == {"face": 1}
    assert masks.found(S, [Window("16:9", 0, 0, 3840, 2160, 0.25)]) == {}  # 22 px: too small
    assert store.load(shot, 2, 3).shot == shot.id  # 3 frames: detected 0 and 2
    with pytest.raises(MaskError, match="hold 2 detected frames, the shot needs 3"):
        store.load(shot, 2, 6)  # even one fewer is refused: never areas the lead did not see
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
    key = mask_key("ab" * 32, S, "ffmpeg version 9.1")
    folder = tmp_path / "masks"
    write_all(folder, [shot_masks(key, s, [], []) for s in plan.shots])
    (tmp_path / "masks-new").mkdir()  # left by a run that failed
    write_all(folder, [shot_masks(key, plan.shots[0], [], [])])
    assert [p.stem for p in folder.iterdir()] == [plan.shots[0].id]
    assert not (tmp_path / "masks-new").exists() and not (tmp_path / "masks-old").exists()


def test_failed_mask_swap_restores_the_previous_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = a_plan(tmp_path)
    key = mask_key("ab" * 32, S, "ffmpeg version 9.1")
    folder = tmp_path / "masks"
    previous = shot_masks(key, plan.shots[0], [], [])
    write_all(folder, [previous])
    original_replace = Path.replace
    fresh = tmp_path / "masks-new"

    def fail_new_folder(path: Path, target: Path) -> Path:
        if path == fresh and target == folder:
            raise PermissionError("destination is locked")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_new_folder)

    with pytest.raises(MaskError, match="cannot install proof masks"):
        write_all(folder, [shot_masks(key, plan.shots[1], [], [])])

    assert (folder / f"{previous.shot}.json").is_file()
    assert not (folder / f"{plan.shots[1].id}.json").exists()


def test_the_ffmpeg_build_is_its_first_version_line() -> None:
    def run(out: bytes, code: int = 0) -> Any:
        return SimpleNamespace(ffmpeg="ffmpeg", run=lambda *a, **k: SimpleNamespace(
            returncode=code, stdout=out))  # fmt: skip

    version = run(b"ffmpeg version 9.1-full\nbuilt with gcc\n")
    assert ffmpeg_build(version) == "ffmpeg version 9.1-full"
    with pytest.raises(MaskError, match="gave no version"):
        ffmpeg_build(run(b"", 1))

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("ffmpeg", 60)

    with pytest.raises(MaskError, match="ffmpeg -version failed"):
        ffmpeg_build(SimpleNamespace(ffmpeg="ffmpeg", run=broken))  # type: ignore[arg-type]
