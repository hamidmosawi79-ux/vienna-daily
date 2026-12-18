"""The three privacy detectors (Stage 7b), all from github.com/opencv/opencv_zoo, committed in
assets/models with their licences, SHA-256 checked before every use:

- faces: YuNet face_detection_yunet_2023mar.onnx (MIT, LICENSE-yunet.txt);
- plates: LPD-YuNet license_plate_detection_lpd_yunet_2023mar.onnx (Apache-2.0,
  LICENSE-lpd-yunet.txt; trained on Chinese plates: it misses many Austrian plates, so every
  vehicle is a plate fallback, see masks.py);
- people and vehicles: YOLOX-s object_detection_yolox_2022nov.onnx (Apache-2.0,
  LICENSE-yolox.txt; COCO classes).

The output decoders are written here from the models' output shapes: YOLOX gives one row per
grid cell (centre offset, log size, objectness, 80 class scores) on strides 8/16/32; LPD-YuNet
gives SSD rows (offsets from fixed prior boxes, variances 0.1 and 0.2) with a class and an IoU
score. Any failure raises: a frame is never treated as "nothing found" because a model failed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.render.privacy_settings import Detection
from vienna_daily.scenes.faces import MODEL as FACE_MODEL
from vienna_daily.scenes.faces import MODEL_SHA256 as FACE_SHA256

MODELS = PROJECT_ROOT / "assets" / "models"
# Public checksums of the published model files, not secrets (detect-secrets sees hex).
PLATE_MODEL = MODELS / "license_plate_detection_lpd_yunet_2023mar.onnx"
PLATE_SHA256 = (
    "6d4978a7b6d25514d5e24811b82bfb511d166bdd8ca3b03aa63c1623d4d039c7"  # pragma: allowlist secret
)
OBJECT_MODEL = MODELS / "object_detection_yolox_2022nov.onnx"
OBJECT_SHA256 = (
    "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"  # pragma: allowlist secret
)
# Bump when detection changes in a way the settings do not show (part of the cache key).
DETECTOR_VERSION = "8"  # 2: YOLOX tiles; 3: small tiles; 4: faces only; 5: union of passes;
# 6: LPD input padded to a multiple of 64 (the scaled image itself unchanged); 7: near misses;
# 8: YuNet input padded to a multiple of 64 too

# near_face / near_person: found with a score between the flag minimum and the threshold.
# render/masks.judge_boxes decides what counts, and what is a near miss (near_plate too; an
# open plate zone is near_vehicle, render/masks.open_zones): those
# are never pixelated, the proof flags them when uncovered.
Kind = Literal["face", "plate", "person", "vehicle", "near_face", "near_person",
               "near_plate", "near_vehicle"]  # fmt: skip
PERSON = 0
VEHICLES = frozenset({2, 3, 5, 7})  # COCO car, motorcycle, bus, truck
YOLOX_SIZE = 640
YOLOX_STRIDES = (8, 16, 32)
# LPD-YuNet prior boxes: minimum sizes (px of the model input) per feature level and stride.
LPD_MIN_SIZES = ((10, 16, 24), (32, 48), (64, 96), (128, 192, 256))
LPD_STRIDES = (8, 16, 32, 64)
LPD_PAD = 64  # the input is padded to a multiple of the largest stride: one grid, no rounding
VEHICLE_CROP = 640  # longest side of a vehicle crop given to LPD-YuNet
NMS_IOU = 0.4


def grid(
    width: int, height: int, cols: int, rows: int, over: float
) -> list[tuple[int, int, int, int]]:
    """(x0, y0, w, h) of `cols` x `rows` tiles covering width x height, each sharing `over` of
    its size with the next."""
    tw = math.ceil(width / (cols - (cols - 1) * over))
    th = math.ceil(height / (rows - (rows - 1) * over))
    return [
        (min(width - tw, round(c * tw * (1 - over))), min(height - th, round(r * th * (1 - over))),
         tw, th)
        for r in range(rows) for c in range(cols)
    ]  # fmt: skip


class DetectorError(Exception):
    """A model is missing, changed, or failed on a frame: nothing may be rendered."""


@dataclass(frozen=True)
class Box:
    kind: Kind
    x: float
    y: float
    w: float
    h: float
    score: float

    def __post_init__(self) -> None:
        """Plain Python floats, whatever the model gave: a numpy float32 is no JSON number,
        so proof.json could not be written after a full run (2026-12-15)."""
        for name in ("x", "y", "w", "h", "score"):
            object.__setattr__(self, name, float(getattr(self, name)))

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h


def check_model(path: Path, sha256: str) -> Path:
    if not path.is_file():
        raise DetectorError(f"privacy model {path} is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != sha256:
        raise DetectorError(f"privacy model {path} has SHA-256 {actual}, expected {sha256}")
    return path


def versions() -> dict[str, str]:
    """What the detections depend on (recorded in every render manifest, part of cache keys)."""
    return {
        "detector": DETECTOR_VERSION,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "face_model": f"{FACE_MODEL.name} sha256:{FACE_SHA256}",
        "plate_model": f"{PLATE_MODEL.name} sha256:{PLATE_SHA256}",
        "object_model": f"{OBJECT_MODEL.name} sha256:{OBJECT_SHA256}",
    }


def _nms(boxes: list[Box], threshold: float) -> list[Box]:
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(
        [[b.x, b.y, b.w, b.h] for b in boxes], [b.score for b in boxes], threshold, NMS_IOU
    )
    return [boxes[int(i)] for i in np.array(keep).ravel()]


@cache
def _yolox_grid() -> np.ndarray[Any, Any]:
    cells = []
    for stride in YOLOX_STRIDES:
        n = YOLOX_SIZE // stride
        ys, xs = np.divmod(np.arange(n * n), n)
        cells.append(np.stack([xs, ys, np.full(n * n, stride)], 1))
    return np.concatenate(cells).astype(np.float32)


def lpd_priors(width: int, height: int) -> np.ndarray[Any, Any]:
    """(cx, cy, w, h) of every prior box, relative to the input size, in output order."""
    rows: list[tuple[float, float, float, float]] = []
    for sizes, step in zip(LPD_MIN_SIZES, LPD_STRIDES, strict=True):
        for i in range(math.floor(height / step)):
            for j in range(math.floor(width / step)):
                rows.extend(
                    ((j + 0.5) * step / width, (i + 0.5) * step / height, s / width, s / height)
                    for s in sizes
                )
    return np.array(rows, np.float32).reshape(-1, 4)


def lpd_input(image: np.ndarray[Any, Any], longest: int) -> tuple[np.ndarray[Any, Any], float,
                                                                   float]:  # fmt: skip
    """`image` scaled as before (longest side about `longest`, each side rounded to a multiple
    of 32), then padded with black at the right and bottom to a multiple of LPD_PAD: every
    stride divides the input, so the model's grid and lpd_priors agree for any size, and the
    image the model sees is unchanged. Returns (canvas, x scale, y scale)."""
    h, w = image.shape[:2]
    scale = longest / max(w, h)
    rw, rh = max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)
    pw, ph = math.ceil(rw / LPD_PAD) * LPD_PAD, math.ceil(rh / LPD_PAD) * LPD_PAD
    canvas = np.zeros((ph, pw, 3), np.uint8)
    canvas[:rh, :rw] = cv2.resize(image, (rw, rh))
    return canvas, rw / w, rh / h


def yunet_input(image: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Pad YuNet inputs to its 64 px grid without resizing the original image."""
    h, w = image.shape[:2]
    pw = math.ceil(w / LPD_PAD) * LPD_PAD
    ph = math.ceil(h / LPD_PAD) * LPD_PAD
    canvas = np.zeros((ph, pw, 3), np.uint8)
    canvas[:h, :w] = image
    return canvas


def yolox_boxes(net: Any, frame: np.ndarray[Any, Any], threshold: float) -> list[Box]:
    """People and vehicles from one YOLOX pass over `frame` (letterboxed to 640 px), raw:
    no NMS yet."""
    h, w = frame.shape[:2]
    scale = YOLOX_SIZE / max(h, w)
    rw, rh = round(w * scale), round(h * scale)
    canvas = np.full((YOLOX_SIZE, YOLOX_SIZE, 3), 114, np.uint8)
    canvas[:rh, :rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    net.setInput(cv2.dnn.blobFromImage(canvas, 1.0, (YOLOX_SIZE, YOLOX_SIZE)))
    out = net.forward()[0]
    grid = _yolox_grid()
    centre = (out[:, :2] + grid[:, :2]) * grid[:, 2:3]
    size = np.exp(out[:, 2:4]) * grid[:, 2:3]
    scores = out[:, 4:5] * out[:, 5:]
    cls = scores.argmax(1)
    best = scores.max(1)
    found: dict[Kind, list[Box]] = {"person": [], "vehicle": []}
    for i in np.nonzero(best > threshold)[0]:
        kind: Kind | None = (
            "person" if cls[i] == PERSON else "vehicle" if cls[i] in VEHICLES else None
        )
        if kind is None:
            continue
        x0, y0 = (centre[i] - size[i] / 2) / scale
        bw, bh = size[i] / scale
        found[kind].append(Box(kind, float(x0), float(y0), float(bw), float(bh), float(best[i])))
    return found["person"] + found["vehicle"]


class PersonDetector:
    """YOLOX-s alone, for shot selection (Stage 6): the people in a small frame (a proxy), one
    pass. People close to the camera are large there."""

    def __init__(self, min_confidence: float) -> None:
        self.min_confidence = min_confidence
        try:
            self._net = cv2.dnn.readNet(str(check_model(OBJECT_MODEL, OBJECT_SHA256)))
        except cv2.error as exc:
            raise DetectorError(f"the person model cannot be loaded: {exc}") from exc

    def people(self, frame: np.ndarray[Any, Any]) -> list[Box]:
        try:
            found = yolox_boxes(self._net, frame, self.min_confidence)
        except cv2.error as exc:
            raise DetectorError(f"person detection failed on a frame: {exc}") from exc
        return _nms([b for b in found if b.kind == "person"], self.min_confidence)


class Detectors:
    """Faces, plates, people and vehicles in BGR frames at source resolution."""

    def __init__(self, settings: Detection) -> None:
        self.settings = settings
        self._face_size: tuple[int, int] | None = None
        try:
            self._face = cv2.FaceDetectorYN.create(
                str(check_model(FACE_MODEL, FACE_SHA256)),
                "",
                (320, 320),
                min(settings.face_flag_min, settings.face_min_confidence),
            )
            self._objects = cv2.dnn.readNet(str(check_model(OBJECT_MODEL, OBJECT_SHA256)))
            self._plates = cv2.dnn.readNet(str(check_model(PLATE_MODEL, PLATE_SHA256)))
        except cv2.error as exc:
            raise DetectorError(f"a privacy model cannot be loaded: {exc}") from exc

    def detect(self, frame: np.ndarray[Any, Any]) -> list[Box]:
        """Every face, person, vehicle and plate in one frame (source pixels)."""
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise DetectorError(f"not a BGR frame: shape {frame.shape}")
        try:
            objects = self.objects(frame)
            vehicles = [b for b in objects if b.kind == "vehicle"]
            return [*self.faces(frame), *objects, *self.plates(frame, vehicles)]
        except cv2.error as exc:
            raise DetectorError(f"detection failed on a frame: {exc}") from exc

    def faces(self, frame: np.ndarray[Any, Any]) -> list[Box]:
        scale = self.settings.face_scale
        h, w = frame.shape[:2]
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = frame if size == (w, h) else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        boxes = self._yunet(small, scale, 0, 0)
        up = self.settings.small_tile_up
        if up > 1:  # small faces: overlapping tiles, each upscaled
            cols, rows = self.settings.small_tiles
            for x0, y0, tw, th in grid(w, h, cols, rows, self.settings.small_tile_overlap):
                part = frame[y0 : y0 + th, x0 : x0 + tw]
                big = (round(tw * up), round(th * up))
                tile = cv2.resize(part, big, interpolation=cv2.INTER_CUBIC)
                boxes += self._yunet(tile, up, x0, y0)
        return boxes

    def _yunet(self, image: np.ndarray[Any, Any], scale: float, x0: int, y0: int) -> list[Box]:
        """Faces in `image` (the frame scaled by `scale`, its origin at x0, y0 of the frame)."""
        ih, iw = image.shape[:2]
        padded = yunet_input(image)
        size = (padded.shape[1], padded.shape[0])
        if size != self._face_size:
            self._face.setInputSize(size)
            self._face_size = size
        _, found = self._face.detect(padded)
        if found is None:
            return []
        sure = self.settings.face_min_confidence
        boxes = []
        for f in found:
            bx0 = max(0.0, f[0])
            by0 = max(0.0, f[1])
            bx1 = min(float(iw), f[0] + f[2])
            by1 = min(float(ih), f[1] + f[3])
            x = bx0 / scale + x0
            y = by0 / scale + y0
            w = max(0.0, bx1 - bx0) / scale
            h = max(0.0, by1 - by0) / scale
            if w > 0 and h > 0:
                boxes.append(
                    Box(
                        "face" if f[-1] >= sure else "near_face",
                        x,
                        y,
                        w,
                        h,
                        float(f[-1]),
                    )
                )
        return boxes

    def objects(self, frame: np.ndarray[Any, Any]) -> list[Box]:
        """People and vehicles: YOLOX on the whole frame and on overlapping tiles (one 640 px
        pass over a 4K frame loses people under ~150 px). NMS runs within each pass only: the
        passes are united, never merged, so a box cut by a tile edge can never replace the
        whole box (its head area or plate zone would land in the wrong place)."""
        threshold = self.settings.object_min_confidence
        low = min(threshold, self.settings.person_flag_min)

        def one_pass(image: np.ndarray[Any, Any]) -> list[Box]:
            raw = self._yolox(image)
            people = [b if b.score > threshold else  # sure as before: above the threshold
                      Box("near_person", b.x, b.y, b.w, b.h, b.score)
                      for b in _nms([b for b in raw if b.kind == "person"], low)]  # fmt: skip
            return [*people,
                    *_nms([b for b in raw if b.kind == "vehicle"], threshold)]  # fmt: skip

        found = one_pass(frame)
        h, w = frame.shape[:2]
        cols, rows = self.settings.object_tiles
        tiles = grid(w, h, cols, rows, self.settings.object_tile_overlap) if cols * rows > 1 else []
        for x0, y0, tw, th in tiles:
            for b in one_pass(frame[y0 : y0 + th, x0 : x0 + tw]):
                found.append(Box(b.kind, b.x + x0, b.y + y0, b.w, b.h, b.score))
        return found

    def _yolox(self, frame: np.ndarray[Any, Any]) -> list[Box]:
        """Vehicles from object_min_confidence, people from the lower person_flag_min."""
        s = self.settings
        found = yolox_boxes(self._objects, frame, min(s.object_min_confidence, s.person_flag_min))
        return [b for b in found if b.kind == "person" or b.score > s.object_min_confidence]

    def _lpd(self, image: np.ndarray[Any, Any], longest: int) -> list[Box]:
        canvas, sx, sy = lpd_input(image, longest)
        ih, iw = canvas.shape[:2]
        self._plates.setInput(cv2.dnn.blobFromImage(canvas))
        loc, conf, iou = self._plates.forward(["loc", "conf", "iou"])
        priors = lpd_priors(iw, ih)
        if len(priors) != len(loc):
            raise DetectorError(f"LPD-YuNet gave {len(loc)} rows for {len(priors)} priors")
        score = np.sqrt(np.clip(conf[:, 1], 0, 1) * np.clip(iou[:, 0], 0, 1))
        keep = score > self.settings.plate_min_confidence
        p, d = priors[keep], loc[keep]
        cx = p[:, 0] + d[:, 0] * 0.1 * p[:, 2]
        cy = p[:, 1] + d[:, 1] * 0.1 * p[:, 3]
        bw = p[:, 2] * np.exp(d[:, 2] * 0.2)
        bh = p[:, 3] * np.exp(d[:, 3] * 0.2)
        fx, fy = iw / sx, ih / sy  # relative to the canvas -> image pixels (the pad adds none)
        boxes = [
            Box("plate", (x - pw / 2) * fx, (y - ph / 2) * fy, pw * fx, ph * fy, float(s))
            for x, y, pw, ph, s in zip(cx, cy, bw, bh, score[keep], strict=True)
        ]
        s = self.settings
        return [
            b for b in boxes if b.h > 0 and s.plate_min_aspect <= b.w / b.h <= s.plate_max_aspect
        ]

    def plates(self, frame: np.ndarray[Any, Any], vehicles: list[Box]) -> list[Box]:
        """Plates on the whole frame, and inside every vehicle (where small plates show); NMS
        within each pass, the passes united (see objects)."""
        threshold = self.settings.plate_min_confidence
        found = _nms(self._lpd(frame, self.settings.plate_input_width), threshold)
        fh, fw = frame.shape[:2]
        for v in vehicles:
            mx, my = v.w * 0.1, v.h * 0.1
            x0, y0 = max(0, int(v.x - mx)), max(0, int(v.y - my))
            x1, y1 = min(fw, int(v.x1 + mx)), min(fh, int(v.y1 + my))
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            for b in _nms(self._lpd(frame[y0:y1, x0:x1], VEHICLE_CROP), threshold):
                if b.w < 0.9 * (x1 - x0):  # a "plate" as wide as the vehicle is the vehicle
                    found.append(Box("plate", b.x + x0, b.y + y0, b.w, b.h, b.score))
        return found
