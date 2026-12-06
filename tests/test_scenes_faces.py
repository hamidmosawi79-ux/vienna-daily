"""scenes.faces: the committed YuNet model (checksum, licence) really loads and runs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vienna_daily.scenes import faces


def test_the_committed_model_and_its_licence_are_there() -> None:
    assert faces.check_model() == faces.MODEL
    licence = faces.MODEL.parent / "LICENSE-yunet.txt"
    assert licence.read_text(encoding="utf-8").startswith("MIT License")


def test_a_changed_or_missing_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(faces.FaceModelError, match="missing"):
        faces.check_model(tmp_path / "none.onnx")
    changed = tmp_path / "model.onnx"
    changed.write_bytes(faces.MODEL.read_bytes()[:-1])
    with pytest.raises(faces.FaceModelError, match="expected"):
        faces.check_model(changed)


def test_yunet_runs_on_a_proxy_sized_frame() -> None:
    """Real OpenCV and the real model (also on CI): an empty frame has no faces."""
    detector = faces.create_detector(960, 540, 0.6)
    frame = np.zeros((540, 960, 3), np.uint8)
    cv2.rectangle(frame, (100, 100), (400, 300), (200, 180, 160), -1)
    assert faces.face_boxes(detector, frame) == []


def test_face_boxes_reads_the_detector_rows() -> None:
    class Detector:
        def detect(self, frame: object) -> tuple[int, np.ndarray]:
            return 1, np.array([[10.0, 20.0, 30.0, 40.0, *([0.0] * 10), 0.9]])

    assert faces.face_boxes(Detector(), np.zeros((4, 4, 3), np.uint8)) == [(10.0, 20.0, 30.0, 40.0)]


def test_versions_name_everything_the_analysis_depends_on() -> None:
    found = faces.versions()
    assert set(found) == {"analysis", "numpy", "opencv", "face_model"}
    assert found["numpy"] == np.__version__ and found["opencv"] == cv2.__version__
    assert faces.MODEL_SHA256 in found["face_model"]
