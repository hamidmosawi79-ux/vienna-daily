"""Stage 7b: privacy settings, detectors, pixelated areas and the pixelation itself."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from vienna_daily.render import detectors as det
from vienna_daily.render.detectors import (
    Box,
    DetectorError,
    Detectors,
    PersonDetector,
    check_model,
    lpd_priors,
)
from vienna_daily.render.masks import (
    cover,
    frame_areas,
    head_area,
    hold,
    near_misses,
    output_areas,
    pixelate,
    plate_zone,
)
from vienna_daily.render.privacy_settings import (
    PrivacyConfigError,
    PrivacySettings,
    load_privacy_settings,
    parse_privacy_settings,
)
from vienna_daily.render.windows import Window

S = load_privacy_settings()
SIZE = (3840, 2160)


def settings(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = S.model_dump(mode="json")
    data["config_version"] = 1
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        data[section] = {**data[section], key: value}
    return data


# ------------------------------------------------------------------------------- settings


def test_the_shipped_settings_load() -> None:
    assert S.detection.every_nth_frame == 2 and S.check.min_recall_plate == 0.95
    assert S.check.min_recall_face == 0.93  # the measured floor (42/45, lead 2026-12-15)
    assert S.fallback.plate_zone == (0.05, 0.35, 0.95, 1.0)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"detection__plate_min_aspect": 8.0}, "plate_min_aspect must be below"),
        ({"fallback__plate_zone": [0.5, 0.0, 0.4, 1.0]}, "plate_zone must be"),
        ({"blur__blocks_across": 20}, "blocks_across"),
        ({"detection__every_nth_frame": 3}, "every_nth_frame"),
        ({"check__min_cover": 0.9}, "min_cover"),
        ({"blur__hold_frames": 0}, "hold_frames must cover"),  # every 2nd frame needs a hold
        ({"detection__face_flag_min": 0.5}, "face_flag_min must not be above"),
        ({"detection__person_flag_min": 0.4}, "person_flag_min must not be above"),
    ],
)
def test_invalid_settings_are_refused(changes: dict[str, Any], problem: str) -> None:
    with pytest.raises(PrivacyConfigError, match=problem):
        parse_privacy_settings(settings(**changes))


def test_settings_must_be_a_mapping(tmp_path: Path) -> None:
    with pytest.raises(PrivacyConfigError, match="must be a mapping"):
        parse_privacy_settings([1, 2])
    with pytest.raises(PrivacyConfigError):
        load_privacy_settings(tmp_path / "missing.yaml")


# ------------------------------------------------------------------------------ detectors


def test_a_missing_or_changed_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DetectorError, match="is missing"):
        check_model(tmp_path / "x.onnx", "0" * 64)
    (tmp_path / "x.onnx").write_bytes(b"not a model")
    with pytest.raises(DetectorError, match="has SHA-256"):
        check_model(tmp_path / "x.onnx", "0" * 64)


def test_versions_name_every_model() -> None:
    v = det.versions()
    assert {"face_model", "plate_model", "object_model", "detector"} <= set(v)
    assert det.PLATE_SHA256 in v["plate_model"] and det.OBJECT_SHA256 in v["object_model"]


def test_lpd_priors_match_the_model_rows() -> None:
    assert lpd_priors(320, 240).shape == (4385, 4)  # the model gives 4385 rows at 320x240


@pytest.fixture(scope="module")
def detectors() -> Detectors:
    return Detectors(S.detection)


def test_an_empty_frame_has_nothing(detectors: Detectors) -> None:
    assert detectors.detect(np.zeros((1080, 1920, 3), np.uint8)) == []


def test_a_frame_must_be_bgr(detectors: Detectors) -> None:
    with pytest.raises(DetectorError, match="not a BGR frame"):
        detectors.detect(np.zeros((10, 10), np.uint8))


def test_a_model_failure_is_never_nothing_found(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(frame: Any) -> list[Box]:
        raise cv2.error("boom")

    monkeypatch.setattr(detectors, "objects", broken)
    with pytest.raises(DetectorError, match="detection failed"):
        detectors.detect(np.zeros((64, 64, 3), np.uint8))


def test_a_model_that_cannot_load_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(path: str) -> Any:
        raise cv2.error("bad onnx")

    monkeypatch.setattr(cv2.dnn, "readNet", broken)
    with pytest.raises(DetectorError, match="cannot be loaded"):
        Detectors(S.detection)


def test_lpd_row_count_mismatch_is_an_error(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(det, "lpd_priors", lambda w, h: np.zeros((3, 4), np.float32))
    with pytest.raises(DetectorError, match="rows for 3 priors"):
        detectors.plates(np.zeros((240, 320, 3), np.uint8), [])


class FakeNet:
    """A YOLOX / LPD stand-in returning fixed outputs."""

    def __init__(self, out: Any) -> None:
        self.out = out

    def setInput(self, blob: Any) -> None:  # noqa: N802  (OpenCV's name)
        pass

    def forward(self, names: Any = None) -> Any:
        return self.out


def test_objects_decode_people_and_vehicles(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = np.zeros((8400, 85), np.float32)
    # cell 0 (stride 8, grid 0,0): a person; cell 1: a car; cell 2: a dog (ignored)
    rows[0, :5] = (2, 2, np.log(4), np.log(8), 0.9)
    rows[0, 5 + 0] = 1.0
    rows[1, :5] = (0, 0, 0, 0, 0.8)
    rows[1, 5 + 2] = 1.0
    rows[2, :5] = (0, 0, 0, 0, 0.9)
    rows[2, 5 + 16] = 1.0
    monkeypatch.setattr(detectors, "_objects", FakeNet(rows[None]))
    whole = detectors.settings.model_copy(update={"object_tiles": (1, 1), "small_tile_up": 1.0})
    monkeypatch.setattr(detectors, "settings", whole)
    found = detectors.objects(np.zeros((2160, 3840, 3), np.uint8))
    assert sorted(b.kind for b in found) == ["person", "vehicle"]
    person = next(b for b in found if b.kind == "person")
    scale = 3840 / 640
    assert person.x == pytest.approx((16 - 16) * scale) and person.h == pytest.approx(64 * scale)


def test_objects_also_run_on_overlapping_tiles(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, int]] = []

    def yolox(image: Any) -> list[Box]:
        seen.append((image.shape[1], image.shape[0]))
        return [Box("person", 10, 10, 20, 60, 0.9)]  # the same person in every pass ...

    monkeypatch.setattr(detectors, "_yolox", yolox)
    tiles = detectors.settings.model_copy(
        update={"object_tiles": (3, 2), "object_tile_overlap": 0.2, "small_tile_up": 1.0}
    )
    monkeypatch.setattr(detectors, "settings", tiles)
    found = detectors.objects(np.zeros((2160, 3840, 3), np.uint8))
    assert seen[0] == (3840, 2160) and len(seen) == 1 + 6  # the whole frame, then 3 x 2 tiles
    assert all(size == (1477, 1200) for size in seen[1:])  # 3840 / 2.6, 2160 / 1.8
    assert len(found) == 1 + 6  # passes are united, never merged: a cut box replaces nothing
    assert sorted({round(b.x) for b in found}) == [10, 1192, 2373]  # 10 + round(1477 x 0.8)


def test_plates_decode_filter_and_vehicle_crops(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lpd(image: Any, longest: int) -> list[Box]:
        _, w = image.shape[:2]
        return [Box("plate", 10, 10, 40, 10, 0.9), Box("plate", 0, 0, w, 10, 0.8)]

    monkeypatch.setattr(detectors, "_lpd", lpd)
    car = Box("vehicle", 1000, 1000, 400, 300, 0.9)
    tiny = Box("vehicle", 0, 0, 20, 20, 0.9)
    found = detectors.plates(np.zeros((2160, 3840, 3), np.uint8), [car, tiny])
    # the frame's two, plus the crop's small plate (the crop-wide one is the vehicle itself)
    assert len(found) == 3
    assert any(b.x == 10 + 960 and b.y == 10 + 970 for b in found)


def test_lpd_decodes_and_keeps_plate_shapes(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = len(lpd_priors(320, 256))
    loc, conf, iou = (np.zeros((n, 14), np.float32), np.zeros((n, 2), np.float32),
                      np.zeros((n, 1), np.float32))  # fmt: skip
    priors = lpd_priors(320, 256)
    wide = int(np.argmax(priors[:, 2] == 32 / 320))  # a square 32 px prior ...
    loc[wide, 3] = np.log(0.25) / 0.2  # ... made 4x wider than tall: a plate shape
    conf[wide, 1], iou[wide, 0] = 1.0, 1.0
    square = wide + 1  # the 48 px square prior of the same cell stays square: refused
    conf[square, 1], iou[square, 0] = 1.0, 1.0
    monkeypatch.setattr(detectors, "_plates", FakeNet((loc, conf, iou)))
    found = detectors._lpd(np.zeros((256, 320, 3), np.uint8), 320)
    assert len(found) == 1 and found[0].w / found[0].h == pytest.approx(4)


def test_faces_are_scaled_back_to_source_pixels(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Face:
        def setInputSize(self, size: Any) -> None:  # noqa: N802
            self.size = size

        def detect(self, image: Any) -> Any:
            return 1, np.array([[10, 20, 30, 40] + [0] * 10 + [0.9]], np.float32)

    monkeypatch.setattr(detectors, "_face", Face())
    monkeypatch.setattr(detectors, "_face_size", None)
    half = detectors.settings.model_copy(update={"face_scale": 0.5, "small_tile_up": 1.0})
    monkeypatch.setattr(detectors, "settings", half)
    (face,) = detectors.faces(np.zeros((2160, 3840, 3), np.uint8))
    assert (face.x, face.y, face.w, face.h) == (20, 40, 60, 80)
    tiles = half.model_copy(update={"small_tile_up": 2.0, "small_tiles": (2, 2)})
    monkeypatch.setattr(detectors, "settings", tiles)
    found = detectors.faces(np.zeros((2160, 3840, 3), np.uint8))
    assert len(found) == 1 + 4  # the frame, then four 2x tiles (all different places)
    assert {(b.w, b.h) for b in found[1:]} == {(15, 20)}  # 30 x 40 in a 2x tile
    assert (
        min(b.x for b in found[1:]) == 5 and max(b.x for b in found[1:]) == 3840 - 2134 + 5
    )  # last tile at the edge


# ---------------------------------------------------------------------------------- masks


def test_faces_and_plates_are_grown_and_clipped() -> None:
    face = Box("face", 100, 100, 40, 40, 0.9)
    edge = Box("plate", 3830, 2150, 20, 10, 0.9)
    b, a = frame_areas([face, edge], S, SIZE)
    pad = S.blur.dilate * 40  # the margin on every side
    assert a == (int(100 - pad), int(100 - pad), int(140 + pad), int(140 + pad))
    assert b[2:] == SIZE  # clipped to the frame
    assert b[0] == 3830 - S.blur.plate_min_pad_px  # a plate has its own, smaller margin


FRAME = (0, 0, *SIZE)
BIG = S.plausible.face_big_px + 1
WEAK = S.plausible.face_big_confidence - 0.01
SURE = S.fallback.plate_keep_confidence


def test_a_large_weak_face_is_flagged_not_pixelated() -> None:
    weak = Box("face", 500, 500, BIG, BIG, WEAK)
    sure = Box("face", 500, 500, BIG, BIG, WEAK + 0.01)
    assert frame_areas([weak], S, SIZE) == [] and len(frame_areas([sure], S, SIZE)) == 1
    assert len(frame_areas([weak], S, SIZE, scale=0.5)) == 1  # judged in OUTPUT pixels
    (flag,) = near_misses([weak], [], S, 1.0, FRAME)
    assert flag.kind == "refused_face" and (flag.x, flag.w) == (weak.x, weak.w)
    # it was found: 80 % covered still leaves a mouth and a chin
    most = (500, 500, int(500 + BIG), int(500 + 0.8 * BIG))
    assert len(near_misses([weak], [most], S, 1.0, FRAME)) == 1
    assert near_misses([sure], [], S, 1.0, FRAME) == []


def test_a_large_weak_face_on_a_person_is_pixelated() -> None:
    person = Box("person", 400, 400, 500, 640, 0.9)
    face = Box("face", 550, 420, 200, 260, WEAK)
    assert cover((face.x, face.y, face.w, face.h), frame_areas([person, face], S, SIZE)) == 1.0
    head = Box("person", 400, 400, 240, 310, 0.9)  # a close-up, cut at the neck
    close = Box("face", 420, 440, 200, 260, WEAK)  # its centre lies below the middle
    areas = frame_areas([head, close], S, SIZE)
    assert cover((close.x, close.y, close.w, close.h), areas) == 1.0
    feet = Box("face", 550, 850, 100, 100, WEAK)  # the lower half of a person has no face
    assert len(frame_areas([person, feet], S, SIZE)) == 1


def test_too_large_is_judged_in_every_window_that_shows_the_box() -> None:
    wide = Window("16:9", 0, 0, 3840, 2160, 0.5)
    tall = Window("9:16", 1312, 0, 1216, 2160, 1920 / 2160)
    side = Box("face", 100, 500, 70, 70, WEAK)  # 35 px in the only window that shows it
    assert len(output_areas([side], S, SIZE, [wide, tall])) == 1
    assert near_misses([side], [], S, tall.scale, FRAME, [wide, tall]) == []


def test_a_sure_plate_always_counts_and_a_refused_one_is_flagged() -> None:
    close = Box("plate", 50, 50, 400, 84, SURE)  # a close car YOLOX did not find
    bumper = Box("vehicle", 1000, 1000, 600, 60, 0.9)  # only a part of the car was found
    on_bumper = Box("plate", 1100, 1000, 330, 59, SURE)
    assert len(frame_areas([close], S, SIZE)) == 1
    assert len(frame_areas([bumper, on_bumper], S, SIZE)) == 1
    for boxes in (
        [Box("plate", 50, 50, 90, 26, SURE - 0.01)],  # weak, on no vehicle
        [bumper, Box("plate", 1100, 1000, 330, 59, SURE - 0.01)],
    ):  # weak, too tall
        areas = frame_areas(boxes, S, SIZE)
        assert areas == []
        (flag,) = near_misses(boxes, areas, S, 1.0, FRAME)
        assert flag.kind == "refused_plate"
    unreadable = Box("plate", 50, 50, 20, 5, SURE - 0.01)
    assert near_misses([unreadable], [], S, 1.0, FRAME) == []


def test_a_weak_plate_on_or_just_below_its_vehicle_is_pixelated() -> None:
    far = Box("vehicle", 1000, 1000, 100, 60, 0.9)  # too far away for a plate zone
    for y in (1030, 1057):  # centred on the car / 2 px below its box
        assert len(frame_areas([far, Box("plate", 1020, y, 40, 10, 0.3)], S, SIZE)) == 1
    assert frame_areas([far, Box("plate", 1020, 1090, 40, 10, 0.3)], S, SIZE) == []


def test_people_get_their_head_area_when_tall_enough() -> None:
    tall = Box("person", 0, 0, 100, 400, 0.9)
    face = Box("face", 0, 0, 100, 400 * S.fallback.head_share, 0.9)  # covers the head area
    head, _ = frame_areas([tall, face], S, SIZE)  # tall: always, even when a face was found
    top = 400 * S.fallback.head_share
    assert head[3] == pytest.approx(top + S.blur.dilate * top, abs=2)


def test_the_head_fallback_covers_any_person_whose_head_is_not_covered() -> None:
    short = Box("person", 500, 0, 30, 60, 0.9)  # below the size trigger
    (head,) = frame_areas([short], S, SIZE)
    assert cover(head_area(short, S), [head]) == 1.0
    face = Box("face", 500, 0, 30, 60 * S.fallback.head_share, 0.9)  # the face was found
    assert len(frame_areas([short, face], S, SIZE)) == 1  # no second area
    side = Box("face", 470, 0, 20, 5, 0.9)  # its grown area covers 2 of 30 px: fallback
    assert len(frame_areas([short, side], S, SIZE)) == 2


def test_fallbacks_trigger_below_the_readable_size() -> None:
    f, need = S.fallback, S.need
    person = need.min_face_px * f.margin / f.person_face_ratio  # the smallest that triggers
    vehicle = need.min_plate_height_px * f.margin / f.vehicle_plate_ratio
    assert f.margin < 1  # a safety margin: below the readable size, never above
    big, small = Box("person", 0, 0, 50, person + 1, 0.9), Box("person", 0, 0, 50, person - 1, 0.9)
    face = Box("face", 0, 0, 50, (person - 1) * f.head_share, 0.9)  # head covered: no fallback
    assert len(frame_areas([big, face], S, SIZE)) == 2
    assert len(frame_areas([small, face], S, SIZE)) == 1
    assert len(frame_areas([Box("vehicle", 0, 0, 200, vehicle + 1, 0.9)], S, SIZE)) == 1
    assert frame_areas([Box("vehicle", 0, 0, 200, vehicle - 1, 0.9)], S, SIZE) == []


def test_a_vehicle_gets_its_plate_zone_unless_a_plate_was_found_there() -> None:
    car = Box("vehicle", 1000, 1000, 400, 300, 0.9)  # 300 x 0.07 = 21 px plate: readable
    far = Box("vehicle", 0, 0, 100, 60, 0.9)  # 4 px plate: not readable, no zone
    (zone,) = frame_areas([car, far], S, SIZE)
    x, y, w, h = plate_zone(car, S)
    pad = S.blur.zone_dilate  # a small margin only, never grown over the whole car
    assert zone == pytest.approx(
        (x - pad * w, y - pad * h, x + w + pad * w, y + h + pad * h), abs=1
    )
    plate = Box("plate", 1150, 1200, 80, 20, 0.9)  # inside the zone: only the plate itself
    assert len(frame_areas([car, plate], S, SIZE)) == 1
    unsure = Box("plate", 1150, 1200, 80, 20, S.fallback.plate_keep_confidence - 0.01)
    assert len(frame_areas([car, unsure], S, SIZE)) == 2  # not sure: the zone stays
    narrow = Box("plate", 1150, 1200, 20, 20, 0.9)  # sure, but cannot cover a 21 px plate
    assert len(frame_areas([car, narrow], S, SIZE)) == 2


def test_hold_spreads_areas_to_neighbours() -> None:
    a, b = (0, 0, 1, 1), (5, 5, 6, 6)
    held = hold([[a], None, [b]], 1)
    assert held == [[a], [a, b], [b]]
    with pytest.raises(ValueError, match="no detected frame"):
        hold([None, None, [a]], 1)


def test_pixelation_is_coarse_and_flat() -> None:
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (400, 400, 3), np.uint8)
    before = frame.copy()
    pixelate(frame, [(100, 100, 300, 180), (0, 0, 0, 5)], S)
    area = frame[100:180, 100:300]
    block = max(S.blur.min_block_px, 80 // S.blur.blocks_across)
    rows = {tuple(area[y, 0]) for y in range(80)}
    assert len(rows) <= 80 // block + 1  # at most a few distinct values down the short side
    assert np.array_equal(frame[:100], before[:100])  # nothing outside changes


def test_cover_is_the_hidden_share() -> None:
    assert cover((0, 0, 10, 10), [(0, 0, 5, 10)]) == pytest.approx(0.5)
    assert cover((0, 0, 10, 10), [(0, 0, 5, 10), (5, 0, 10, 10)]) == 1.0
    assert cover((0, 0, 10, 10), [(50, 50, 60, 60)]) == 0.0


def test_settings_type_is_exported() -> None:
    assert isinstance(S, PrivacySettings)


def test_the_person_detector_finds_no_one_in_an_empty_frame() -> None:
    assert PersonDetector(0.5).people(np.zeros((540, 960, 3), np.uint8)) == []


def test_the_person_detector_reports_load_and_frame_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = PersonDetector(0.5)

    def failing() -> Any:
        raise cv2.error("forward failed")

    monkeypatch.setattr(
        detector, "_net", SimpleNamespace(setInput=lambda blob: None, forward=failing)
    )
    with pytest.raises(DetectorError, match="person detection failed"):
        detector.people(np.zeros((64, 64, 3), np.uint8))

    def broken(path: str) -> Any:
        raise cv2.error("bad onnx")

    monkeypatch.setattr(cv2.dnn, "readNet", broken)
    with pytest.raises(DetectorError, match="person model cannot be loaded"):
        PersonDetector(0.5)


SIZES = [
    (w, h) for w in (33, 96, 160, 224, 333, 352, 640, 1190) for h in (32, 96, 101, 160, 480, 1160)
]


def test_lpd_accepts_any_input_size(detectors: Detectors) -> None:
    """The real model on many sizes, odd multiples of 32 included (one crashed the proof:
    1190 rows for 1160 priors): the padded input always matches the priors."""
    for w, h in SIZES:
        for longest in (det.VEHICLE_CROP, 1920):
            canvas, sx, sy = det.lpd_input(np.zeros((h, w, 3), np.uint8), longest)
            assert canvas.shape[0] % det.LPD_PAD == 0 and canvas.shape[1] % det.LPD_PAD == 0
            rw, rh = round(w * sx), round(h * sy)  # scaled as before: multiples of 32
            assert rw % 32 == 0 and rh % 32 == 0 and abs(max(rw, rh) - longest) <= 16
        assert detectors._lpd(np.zeros((h, w, 3), np.uint8), det.VEHICLE_CROP) == []


def test_yunet_accepts_any_input_size(detectors: Detectors) -> None:
    """YuNet receives explicit 64 px padding for odd and failing model input sizes."""
    for w, h in SIZES:
        padded = det.yunet_input(np.zeros((h, w, 3), np.uint8))
        assert padded.shape[0] % det.LPD_PAD == 0
        assert padded.shape[1] % det.LPD_PAD == 0
        assert padded[:h, :w].shape == (h, w, 3)
        assert detectors._yunet(np.zeros((h, w, 3), np.uint8), 1.0, 0, 0) == []


def test_padding_keeps_plate_coordinates(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.zeros((70, 100, 3), np.uint8)  # longest 320: 320 x 224, padded to 320 x 256
    canvas, sx, sy = det.lpd_input(image, 320)
    assert canvas.shape[:2] == (256, 320) and sx == sy == 3.2
    priors = lpd_priors(320, 256)
    n = len(priors)
    loc, conf, iou = (np.zeros((n, 14), np.float32), np.zeros((n, 2), np.float32),
                      np.zeros((n, 1), np.float32))  # fmt: skip
    # a 32 px prior (stride 16) centred at canvas (168, 104), made 4x wider than tall
    i = int(np.flatnonzero((np.abs(priors[:, 0] * 320 - 168) < 1e-3)
                           & (np.abs(priors[:, 1] * 256 - 104) < 1e-3)
                           & (np.abs(priors[:, 2] * 320 - 32) < 1e-3))[0])  # fmt: skip
    loc[i, 3] = np.log(0.25) / 0.2
    conf[i, 1], iou[i, 0] = 1.0, 1.0
    monkeypatch.setattr(detectors, "_plates", FakeNet((loc, conf, iou)))
    (plate,) = detectors._lpd(image, 320)
    assert plate.x == pytest.approx((168 - 16) / 3.2) and plate.w == pytest.approx(32 / 3.2)
    assert plate.y == pytest.approx((104 - 4) / 3.2) and plate.h == pytest.approx(8 / 3.2)


def test_padding_keeps_coordinates_when_x_and_y_scale_differ(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.zeros((110, 333, 3), np.uint8)  # longest 640: 640 x 224 (to 32), padded to 256
    canvas, sx, sy = det.lpd_input(image, 640)
    assert canvas.shape[:2] == (256, 640) and sx == 640 / 333 and sy == 224 / 110 and sx != sy
    priors = lpd_priors(640, 256)
    n = len(priors)
    loc, conf, iou = (np.zeros((n, 14), np.float32), np.zeros((n, 2), np.float32),
                      np.zeros((n, 1), np.float32))  # fmt: skip
    i = int(np.flatnonzero((np.abs(priors[:, 0] * 640 - 168) < 1e-3)
                           & (np.abs(priors[:, 1] * 256 - 104) < 1e-3)
                           & (np.abs(priors[:, 2] * 640 - 32) < 1e-3))[0])  # fmt: skip
    loc[i, 3] = np.log(0.25) / 0.2
    conf[i, 1], iou[i, 0] = 1.0, 1.0
    monkeypatch.setattr(detectors, "_plates", FakeNet((loc, conf, iou)))
    (plate,) = detectors._lpd(image, 640)
    assert plate.x == pytest.approx((168 - 16) / sx, rel=1e-4)
    assert plate.y == pytest.approx((104 - 4) / sy, rel=1e-4)
    assert plate.w == pytest.approx(32 / sx, rel=1e-4) and plate.h == pytest.approx(
        8 / sy, rel=1e-4
    )


def test_near_misses_are_found_below_the_thresholds_and_never_pixelated(
    detectors: Detectors, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = np.zeros((8400, 85), np.float32)
    rows[0, :5] = (2, 2, np.log(4), np.log(8), 0.9)  # a person, sure
    rows[0, 5 + 0] = 1.0
    rows[100, :5] = (2, 2, np.log(4), np.log(8), 0.25)  # a person, near miss
    rows[100, 5 + 0] = 1.0
    rows[200, :5] = (0, 0, 0, 0, 0.25)  # a car below its threshold: dropped
    rows[200, 5 + 2] = 1.0
    rows[1, :5] = (2, 2, np.log(4), np.log(8), 0.25)  # the sure person again, weaker: NMS
    rows[1, 5 + 0] = 1.0  # suppresses it, the sure box stays
    monkeypatch.setattr(detectors, "_objects", FakeNet(rows[None]))
    whole = detectors.settings.model_copy(update={"object_tiles": (1, 1), "small_tile_up": 1.0})
    monkeypatch.setattr(detectors, "settings", whole)
    found = detectors.objects(np.zeros((2160, 3840, 3), np.uint8))
    assert sorted(b.kind for b in found) == ["near_person", "person"]
    assert next(b for b in found if b.kind == "person").score == pytest.approx(0.9)

    class Face:
        def setInputSize(self, size: Any) -> None:  # noqa: N802
            pass

        def detect(self, image: Any) -> Any:
            return 1, np.array([[1, 2, 3, 4] + [0] * 10 + [0.9],
                                [4, 2, 3, 4] + [0] * 10 + [0.3]], np.float32)  # fmt: skip

    monkeypatch.setattr(detectors, "_face", Face())
    assert [b.kind for b in detectors._yunet(np.zeros((8, 8, 3), np.uint8), 1.0, 0, 0)] == [
        "face", "near_face"]  # fmt: skip
    near = [Box("near_face", 0, 0, 50, 50, 0.3), Box("near_person", 0, 0, 100, 400, 0.25)]
    assert frame_areas(near, S, SIZE) == []  # flagged by the proof, not pixelated
