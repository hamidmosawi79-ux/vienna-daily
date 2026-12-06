"""The face detector used for the close-up face penalty: OpenCV's YuNet (MIT licence,
assets/models/LICENSE-yunet.txt), from github.com/opencv/opencv_zoo
(models/face_detection_yunet/face_detection_yunet_2023mar.onnx).

The model file is committed; its SHA-256 is checked before every use, so a changed or
truncated file is never used silently. The analysis cache is keyed by versions(), so a new
model, numpy or OpenCV analyses again.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vienna_daily.core.config import PROJECT_ROOT

MODEL = PROJECT_ROOT / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
# The public checksum of the published model file, not a secret (detect-secrets sees hex).
MODEL_SHA256 = (
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"  # pragma: allowlist secret
)
# Bump when the analysis itself changes (cache key). 2: energy profiles and face boxes;
# 3: separate edge and fast-motion profiles.
ANALYSIS_VERSION = "3"


class FaceModelError(Exception):
    """The face model is missing or is not the expected file."""


def check_model(path: Path = MODEL, sha256: str = MODEL_SHA256) -> Path:
    if not path.is_file():
        raise FaceModelError(f"Face model {path} is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != sha256:
        raise FaceModelError(f"Face model {path} has SHA-256 {actual}, expected {sha256}")
    return path


def versions(path: Path = MODEL) -> dict[str, str]:
    """What the analysis depends on: recorded in every plan and part of the cache key."""
    return {
        "analysis": ANALYSIS_VERSION,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "face_model": f"{path.name} sha256:{MODEL_SHA256}",
    }


def create_detector(width: int, height: int, min_confidence: float, path: Path = MODEL) -> Any:
    """A YuNet detector for width x height BGR frames (the model file is checked first)."""
    return cv2.FaceDetectorYN.create(str(check_model(path)), "", (width, height), min_confidence)


def face_boxes(
    detector: Any, frame: np.ndarray[Any, Any]
) -> list[tuple[float, float, float, float]]:
    """(x, y, w, h) of every face found in one BGR frame."""
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return [(float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in faces]
