"""The privacy masks of the lead's proof sheet, reused by the render (Stage 7c follow-up).

The render must pixelate EXACTLY what the lead saw on the proof sheet: the proof
(render/proof.py) saves, per shot, the detected boxes and the areas to pixelate of every
detected output frame, and the video chain (render/chain.py) reads them back instead of
detecting again. Each shot's file carries a key:

- the shot plan file's SHA-256,
- the detector versions and model files (render/detectors.versions),
- the SHA-256 of the privacy settings that shape the masks (detection, need, plausible,
  fallback, blur),
- the frame grid: output rate 30000/1001, detection on every `every_nth_frame` output frame
  (detected frame k is output frame k * every_nth_frame of the shot), and the ffmpeg build
  that decodes and picks the frames.

The render refuses a missing shot, a key that differs in any part, a shot whose clip or times
differ, and a mask count other than exactly the shot's detected frames: then the proof is
re-run.
Files: <work_dir>/privacy_proof/<plan stem>/masks/<shot id>.json (rebuildable work data).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from vienna_daily.contracts.scenes import Shot
from vienna_daily.render.detectors import Box, versions
from vienna_daily.render.masks import Rect, sort_out
from vienna_daily.render.privacy_settings import PrivacySettings
from vienna_daily.render.windows import Window
from vienna_daily.scenes.analysis import Tools

PROOF_FOLDER = "privacy_proof"  # <work_dir>/privacy_proof/<plan stem>: sheets and masks
GRID_FPS = "30000/1001"  # the output rate (render.yaml profiles); OUTPUT_FPS in render/proof.py
SHAPING = ("detection", "need", "plausible", "fallback", "blur")  # the settings the masks depend on
FOLDER = "masks"


class MaskError(Exception):
    """The proof's masks are missing or do not match what is rendered: re-run the proof."""


def settings_sha256(s: PrivacySettings) -> str:
    data = {k: v for k, v in s.model_dump(mode="json").items() if k in SHAPING}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def ffmpeg_build(tools: Tools) -> str:
    """The first line of `ffmpeg -version` (the decoder and the fps filter shape the grid)."""
    try:
        done = tools.run([tools.ffmpeg, "-version"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise MaskError(f"ffmpeg -version failed: {exc}") from None
    lines = done.stdout.decode("utf-8", "replace").splitlines() if done.returncode == 0 else []
    if not lines:
        raise MaskError("ffmpeg -version gave no version")
    return lines[0].strip()


def mask_key(plan_sha256: str, s: PrivacySettings, ffmpeg: str) -> dict[str, Any]:
    """What the masks depend on (see the module docstring)."""
    return {
        "plan_sha256": plan_sha256,
        "models": versions(),
        "privacy_sha256": settings_sha256(s),
        "grid": {"fps": GRID_FPS, "every_nth_frame": s.detection.every_nth_frame,
                 "ffmpeg": ffmpeg},
    }  # fmt: skip


def proof_folder(work_dir: Path, plan_path: Path) -> Path:
    return work_dir / PROOF_FOLDER / plan_path.stem


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ShotMasks(_Strict):
    key: dict[str, Any]
    shot: str
    clip: str
    start: float
    end: float
    # detected frame k (output frame k * every_nth_frame of the shot), in source pixels:
    boxes: list[list[tuple[str, float, float, float, float, float]]]  # kind x y w h score
    areas: list[list[tuple[int, int, int, int]]]  # pixelated, x0 y0 x1 y1

    def found(self, s: PrivacySettings, windows: Sequence[Window]) -> dict[str, int]:
        """Boxes per kind over all detected frames, without near misses (not found) and the
        faces and plates refused for their size (not pixelated)."""
        counts: dict[str, int] = {}
        for frame in self.boxes:
            boxes = [Box(*b) for b in frame]  # type: ignore[arg-type]  # kind is validated text
            for b in sort_out(boxes, s, max(w.scale for w in windows), windows):
                if not b.kind.startswith(("near_", "refused_")):
                    counts[b.kind] = counts.get(b.kind, 0) + 1
        return counts


def shot_masks(
    key: dict[str, Any], shot: Shot, boxes: Sequence[Sequence[Box]],
    areas: Sequence[Sequence[Rect]],
) -> ShotMasks:  # fmt: skip
    return ShotMasks(
        key=key, shot=shot.id, clip=shot.clip, start=shot.start, end=shot.end,
        boxes=[[(b.kind, b.x, b.y, b.w, b.h, b.score) for b in frame] for frame in boxes],
        areas=[list(frame) for frame in areas],
    )  # fmt: skip


def write_all(folder: Path, masks: Iterable[ShotMasks]) -> None:
    """Replace `folder` with one file per shot: written beside it first, then swapped in, so
    a failed run never leaves a mix of old and new masks."""
    fresh = folder.with_name(folder.name + "-new")
    old = folder.with_name(folder.name + "-old")
    for leftover in (fresh, old):
        if leftover.exists():
            shutil.rmtree(leftover)
    fresh.mkdir(parents=True)
    for m in masks:
        (fresh / f"{m.shot}.json").write_text(m.model_dump_json(), encoding="utf-8")
    moved_old = folder.exists()
    if moved_old:
        folder.replace(old)
    try:
        fresh.replace(folder)
    except OSError as exc:
        if moved_old and old.exists() and not folder.exists():
            try:
                old.replace(folder)
            except OSError as rollback_exc:
                raise MaskError(
                    f"cannot install proof masks at {folder}: {exc}; "
                    f"cannot restore previous masks from {old}: {rollback_exc}"
                ) from exc
        raise MaskError(f"cannot install proof masks at {folder}: {exc}") from exc
    if old.exists():
        shutil.rmtree(old)


@dataclass(frozen=True)
class MaskStore:
    """The saved masks of one plan, checked against the key of what is rendered now."""

    folder: Path
    key: dict[str, Any]

    @classmethod
    def for_plan(
        cls, work_dir: Path, plan_path: Path, plan_sha256: str, s: PrivacySettings, tools: Tools
    ) -> MaskStore:
        """The masks the proof of this plan file wrote, with the key of what is rendered now
        (the proof writes with the same folder and key: render/proof.py)."""
        return cls(proof_folder(work_dir, plan_path) / FOLDER,
                   mask_key(plan_sha256, s, ffmpeg_build(tools)))  # fmt: skip

    def load(self, shot: Shot, every: int, total: int) -> ShotMasks:
        """The masks of `shot` (`total` output frames, detection on every `every`th)."""
        path = self.folder / f"{shot.id}.json"
        rerun = "re-run the proof (python -m vienna_daily.render.proof)"
        try:
            masks = ShotMasks.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            missing = f"no proof masks for shot {shot.id} in {self.folder}"
            raise MaskError(f"{missing}: {rerun}") from None
        except (OSError, ValidationError) as exc:
            raise MaskError(f"proof masks of shot {shot.id} unreadable ({exc}): {rerun}") from None
        differ = sorted(k for k in self.key.keys() | masks.key.keys()
                        if self.key.get(k) != masks.key.get(k))  # fmt: skip
        if differ:
            raise MaskError(f"proof masks of shot {shot.id} were made for another "
                            f"{', '.join(differ)}: {rerun}")  # fmt: skip
        if (masks.shot, masks.clip, masks.start, masks.end) != (
            shot.id,
            shot.clip,
            shot.start,
            shot.end,
        ):
            raise MaskError(f"proof masks of shot {shot.id} are for another clip or time: {rerun}")
        needed = math.ceil(total / every)
        if len(masks.areas) != len(masks.boxes) or len(masks.areas) != needed:
            raise MaskError(f"proof masks of shot {shot.id} hold {len(masks.areas)} detected "
                            f"frames, the shot needs {needed}: {rerun}")  # fmt: skip
        return masks
