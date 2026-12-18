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
    judge_boxes,
    near_misses,
    near_px,
    open_zones,
    output_areas,
    pixelate,
    plate_zone,
    refused,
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
    data["config_version"] = 5
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        data[section] = {**data[section], key: value}
    return data


# ------------------------------------------------------------------------------- settings


def test_the_shipped_settings_load() -> None:
    assert S.detection.every_nth_frame == 2 and S.check.min_recall_plate == 0.95
    assert S.check.min_recall_face == 0.95  # of the faces from need.face_min_px
    assert (S.need.face_min_px, S.need.person_min_px) == (24, 145)  # output px (lead 2026-12-17)
    assert S.need.plate_min_px == 40
    assert S.fallback.plate_zone == (0.0, 0.33, 1.0, 0.9)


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
        ({"accept__plate_min_aspect": 6.5}, "accept.plate_min_aspect must be below"),
        ({"accept__face_on_person": 0.8}, "face_on_person must not be above"),
        ({"accept__plate": 0.31}, "accept.plate - flag_band is below"),
        ({"accept__person": 0.3}, "accept.person - flag_band is below"),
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


FRAME = (0, 0, *SIZE)
FACE, PERSON, PLATE, CAR = (
    S.need.face_min_px,
    S.need.person_min_px,
    S.need.plate_min_px,
    S.need.vehicle_min_px,
)
BAND = S.accept.flag_band
VEHICLE = Box("vehicle", 1000, 1000, 400, 300, 0.9)


def kinds(*boxes: Box, windows: tuple[Window, ...] = ()) -> list[str]:
    return [b.kind for b in judge_boxes(boxes, S, windows)]


def test_faces_and_plates_are_grown_and_clipped() -> None:
    face = Box("face", 100, 100, 50, 50, 0.9)
    (a,) = frame_areas([face], S, SIZE)
    pad = S.blur.dilate * 50  # the margin on every side
    assert a == (100 - pad, 100 - pad, 150 + pad, 150 + pad)
    (edge,) = frame_areas([Box("face", 3800, 2120, 50, 50, 0.9)], S, SIZE)
    assert edge[2:] == SIZE  # clipped to the frame
    plate = Box("plate", 1150, 1150, 88, 22, 0.9)
    (b,) = frame_areas([VEHICLE, plate], S, SIZE)  # sure: instead of the plate zone
    pad_x, pad_y = S.blur.plate_dilate * 88, S.blur.plate_min_pad_px  # its own, smaller margin
    assert b == pytest.approx((1150 - pad_x, 1150 - pad_y, 1238 + pad_x, 1172 + pad_y), abs=1)


def test_only_what_is_identifiable_at_output_size_is_pixelated() -> None:
    for size, count in ((FACE, 1), (FACE - 1, 0)):
        assert len(frame_areas([Box("face", 0, 0, 30, size, 0.9)], S, SIZE)) == count
    assert PERSON * S.fallback.head_share > FACE  # so a standing person counts by its head
    for size, count in (
        (FACE / S.fallback.head_share + 1, 1),
        (FACE / S.fallback.head_share - 1, 0),
    ):
        assert len(frame_areas([Box("person", 0, 0, 30, size, 0.9)], S, SIZE)) == count
    for size, count in ((CAR, 1), (CAR - 1, 0)):
        assert len(frame_areas([Box("vehicle", 0, 0, size, 80, 0.9)], S, SIZE)) == count
    far = Box("vehicle", 1000, 1000, CAR - 1, 80, 0.9)  # too far away for its zone
    for size, count in ((PLATE, 1), (PLATE - 1, 0)):
        assert len(frame_areas([far, Box("plate", 1010, 1040, size, 12, 0.9)], S, SIZE)) == count


def test_the_size_is_judged_in_the_largest_output_that_shows_the_box() -> None:
    wide, tall = Window("16:9", 0, 0, 3840, 2160, 0.5), Window("9:16", 1312, 0, 1216, 2160, 0.9)
    inside, side = (Box("face", x, 500, 46, 46, 0.9) for x in (1500, 100))  # 41 px / 23 px
    assert len(output_areas([inside, side], S, SIZE, [wide, tall])) == 1
    assert output_areas([inside, side], S, SIZE, [wide]) == []
    assert kinds(Box("face", 3000, 500, 90, 90, 0.9), windows=(tall,)) == []  # in no video


def test_a_face_with_no_person_must_be_sure() -> None:
    """Plan -03, s001: YuNet saw 'faces' up to 0.6 in windows and walls of an empty street."""
    weak, sure = (Box("face", 500, 500, 90, 90, S.accept.face_alone - d) for d in (0.1, 0.0))
    assert kinds(weak) == [] and kinds(sure) == ["face"]
    person = Box("person", 400, 480, 300, 900, 0.9)
    assert "face" in kinds(person, weak)  # on a person found: the lower score is enough
    doubtful = Box("person", 400, 480, 300, 900, S.accept.person - 0.01)
    assert "face" not in kinds(doubtful, weak)
    feet = Box("face", 500, 1200, 90, 90, weak.score)  # the lower half of a person has no face
    assert kinds(person, feet) == ["person"]
    head = Box("person", 400, 400, 240, 310, 0.9)  # a close-up, cut at the neck
    close = Box("face", 420, 440, 200, 260, weak.score)  # its centre lies below the middle
    assert kinds(head, close) == ["person", "face"]


def test_a_plate_counts_only_on_a_vehicle_and_in_a_plates_shape() -> None:
    """Plan -03, s001: LPD saw a plate of 489 x 325 px in the sky, and plates on signs."""
    good = Box("plate", 1150, 1150, 88, 22, 0.9)
    assert kinds(VEHICLE, good) == ["vehicle", "plate"]
    assert kinds(good) == []  # a street sign: on no vehicle, however sure
    for bad in (
        Box("plate", 1285, 106, 489, 325, 0.9),  # the sky
        Box("plate", 1370, 1150, 88, 22, 0.9),  # two thirds beside the car
        Box("plate", 1150, 1150, 88, 44, 0.9),  # too square
        Box("plate", 1150, 1150, 88, 12, 0.9),  # too flat
        Box("plate", 1050, 1100, 300, 100, 0.9),  # a third of the car's height
    ):
        assert kinds(VEHICLE, bad) == ["vehicle"]


def test_near_misses_are_large_enough_and_just_below_their_score() -> None:
    a = S.accept
    person = Box("person", 400, 480, 300, 900, 0.9)

    def flags(*boxes: Box, areas: tuple[Any, ...] = ()) -> list[str]:
        return [b.kind for b in near_misses(boxes, areas, S, FRAME)]

    for score, flagged in ((a.face_alone - BAND, True), (a.face_alone - BAND - 0.01, False)):
        assert flags(Box("face", 0, 0, 90, 90, score)) == ["near_face"] * flagged
        assert flags(Box("face", 0, 0, 30, FACE - 1, score)) == []  # too small: noise
    on = [Box("near_face", 500, 800, 90, 90, a.face_on_person - d) for d in (BAND, BAND + 0.01)]
    head = tuple(frame_areas([person], S, SIZE))  # covers the person's head, not these boxes
    assert flags(person, on[0], areas=head) == ["near_face"]
    assert flags(person, on[1], areas=head) == []
    assert flags(Box("person", 0, 0, 90, PERSON, a.person - BAND)) == ["near_person"]
    sure = Box("person", 0, 0, 90, PERSON, a.person)
    assert flags(sure, areas=tuple(frame_areas([sure], S, SIZE))) == []  # found: pixelated
    plate = Box("plate", 1150, 1150, 88, 22, a.plate - BAND)
    assert flags(VEHICLE, plate) == ["near_plate"] and flags(plate) == []  # a sign: no flag
    assert frame_areas([on[0], plate], S, SIZE) == []  # never pixelated themselves
    # covered: not flagged; half a plate is still readable, so a plate needs all of it
    assert flags(VEHICLE, plate, areas=((1150, 1150, 1210, 1172),)) == ["near_plate"]
    assert flags(VEHICLE, plate, areas=tuple(frame_areas([VEHICLE, plate], S, SIZE))) == []


def test_a_near_person_gets_its_head_area() -> None:
    tall = Box("person", 500, 0, 100, 400, 0.9)
    (head,) = frame_areas([tall], S, SIZE)  # seen from behind: no face found
    assert cover(head_area(tall, S), [head]) == 1.0
    assert head[3] == pytest.approx(400 * S.fallback.head_share * (1 + S.blur.head_dilate), abs=1)


FAR = Box("vehicle", 1000, 1000, S.fallback.vehicle_trust_px - 20, 210, 0.9)  # zone even
# with no plate found


def test_a_vehicle_gets_its_plate_zone_unless_a_sure_plate_was_found_there() -> None:
    (zone,) = frame_areas([FAR], S, SIZE)
    x, y, w, h = plate_zone(FAR, S)
    assert zone == pytest.approx((x, y, x + w, y + h), abs=1)  # no margin
    plate = Box("plate", 1150, 1150, 88, 22, S.fallback.plate_keep_confidence)
    assert len(frame_areas([FAR, plate], S, SIZE)) == 1  # only the plate itself
    unsure = Box("plate", 1150, 1150, 88, 22, S.fallback.plate_keep_confidence - 0.01)
    assert len(frame_areas([FAR, unsure], S, SIZE)) == 2  # the zone stays
    narrow = Box("plate", 1150, 1150, 40, 10, 0.9)  # sure, but cannot cover a 15 px plate
    assert len(frame_areas([FAR, narrow], S, SIZE)) == 2


def test_a_close_vehicle_with_no_plate_found_has_an_open_zone_on_the_proof() -> None:
    """Lead 2026-12-18: a close car on which the plate finder found nothing (seen from the
    side) is not pixelated; the proof flags its zone instead."""
    trust = S.fallback.vehicle_trust_px
    close = Box("vehicle", 1000, 1000, trust, 300, 0.9)
    assert frame_areas([close], S, SIZE) == []
    (flag,) = open_zones([close], S)
    assert flag.kind == "near_vehicle" and (flag.x, flag.y, flag.w, flag.h) == plate_zone(close, S)
    assert [b.kind for b in near_misses([close], [], S, FRAME)] == ["near_vehicle"]
    zone = tuple(round(v) for v in plate_zone(close, S))
    covered = ((zone[0], zone[1], zone[0] + zone[2], zone[1] + zone[3]),)
    assert near_misses([close], covered, S, FRAME) == []  # covered by something else
    for found in ("plate", "near_plate"):  # any plate found, however weak or refused: zone on
        weak = Box(found, 1100, 1010, 30, 30, S.detection.plate_min_confidence)
        assert len(frame_areas([close, weak], S, SIZE)) == 1 and open_zones([close, weak], S) == []
    small = Window("16:9", 0, 0, 3840, 2160, (trust - 1) / trust)  # just below it in the video
    assert len(frame_areas([close], S, SIZE, (small,))) == 1
    assert open_zones([close], S, (small,)) == []
    assert near_px(flag, S, 1.0) == trust  # judged by its width


def test_a_sure_plate_outside_the_zone_leaves_it_on() -> None:
    roof = Box("plate", 1150, 1010, 88, 22, 0.9)  # on the car, above where plates are
    assert len(frame_areas([VEHICLE, roof], S, SIZE)) == 2


def test_the_plate_of_one_car_never_switches_off_the_zone_of_another() -> None:
    """Review of PR #72: two cars overlap, one plate was found: the other's was left visible."""
    behind = Box("vehicle", 1250, 1000, 600, 320, 0.9)
    plate = Box("plate", 1280, 1180, 100, 24, 0.9)  # on both boxes
    missed = (1600, 1200, 100, 24)  # the plate of the car behind
    assert cover(missed, frame_areas([VEHICLE, behind, plate], S, SIZE)) == 1.0
    close = Box("vehicle", 1160, 1000, 400, 300, 0.9)  # 40 % of its width further: a queue
    own = Box("plate", 1200, 1180, 100, 24, 0.9)
    hidden = (1440, 1200, 100, 24)
    assert cover(hidden, frame_areas([VEHICLE, close, own], S, SIZE)) == 1.0
    twice = Box("vehicle", 1004, 1002, 398, 300, 0.8)  # the same car from another pass
    own = Box("plate", 1150, 1180, 100, 24, 0.9)
    assert len(frame_areas([VEHICLE, twice, own], S, SIZE)) == 1


def test_the_head_of_a_bust_is_covered() -> None:
    bust = Box("person", 500, 1000, 320, 350, 0.9)  # cut by the frame: the head is 160 px tall
    head = (580, 1000, 160, 160)
    assert cover(head, frame_areas([bust], S, SIZE)) == 1.0
    standing = Box("person", 500, 1000, 100, 400, 0.9)  # narrow: the top 22 % as before
    assert head_area(standing, S)[3] == pytest.approx(400 * S.fallback.head_share)


WIDE = Window("16:9", 422, 0, 2994, 1684, 1080 / 1684)  # the windows of s013 and s021


def test_a_person_counts_by_the_size_of_its_head() -> None:
    """The check set's f025 and f042 (2026-12-17): found, then dropped as too small."""
    walking = Box("person", 2628, 1348, 76, 216, 0.89)  # 139 px tall in the output
    upper = Box("person", 1340, 1247, 68, 72, 0.73)  # 46 px: only the upper body in view
    for person, face in ((walking, (2645, 1352, 38, 40)), (upper, (1345, 1245, 35, 40))):
        assert person.h * WIDE.scale < PERSON
        assert cover(face, output_areas([person], S, SIZE, [WIDE])) == 1.0
    tiny = Box("person", 2628, 1348, 50, 160, 0.89)  # a 23 px head: not identifiable
    assert output_areas([tiny], S, SIZE, [WIDE]) == []


def test_the_head_margin_covers_a_head_above_its_person_box() -> None:
    found = [Box("person", 2115, 1322, 128, 349, 0.87)]  # f025: the head starts 14 px higher
    assert cover((2190, 1308, 53, 60), output_areas(found, S, SIZE, [WIDE])) == 1.0


def test_every_face_or_head_found_is_flagged_unless_fully_covered() -> None:
    def flags(*boxes: Box, areas: tuple[Any, ...] = ()) -> list[str]:
        return [b.kind for b in near_misses(boxes, areas, S, FRAME)]

    least = S.proof.flag_min_px
    sure = S.accept.face_alone
    face = Box("face", 100, 100, 20, least, sure)  # below need: never pixelated
    assert frame_areas([face], S, SIZE) == [] and flags(face) == ["near_face"]
    assert flags(Box("face", 100, 100, 20, least - 1, sure)) == []
    assert flags(Box("face", 100, 100, 20, least, sure - 0.01)) == []  # small and weak: noise
    assert flags(face, areas=((100, 100, 120, 113),)) == ["near_face"]  # 93 % covered
    assert flags(face, areas=((100, 100, 120, 114),)) == []
    person = Box("person", 400, 400, 20, least / S.fallback.head_share + 1, 0.9)
    assert frame_areas([person], S, SIZE) == [] and flags(person) == ["near_person"]
    bust = Box("near_person", 1340, 1247, 68, 72, 0.9)  # captioned by its head, not 22 %
    assert near_px(bust, S, 0.64) == pytest.approx(0.6 * 68 * 0.64)
    on = Box("face", 402, 402, 12, least, S.accept.face_on_person)  # on a person found
    assert "near_face" in flags(person, on)


def test_refused_boxes_are_counted() -> None:
    lone = Box("face", 100, 100, 90, 90, S.accept.face_alone - 0.1)
    sign = Box("plate", 2000, 500, 100, 25, 0.95)
    weak = Box("person", 600, 100, 150, 500, S.accept.person - 0.1)
    small = Box("face", 100, 100, 20, FACE - 1, 0.5)
    noise = Box("near_face", 100, 100, 90, 90, 0.31)  # below the detector's own threshold
    boxes = [lone, sign, weak, small, noise]
    assert judge_boxes(boxes, S, ()) == [] and refused(boxes, [], S) == 3
    assert refused(boxes, [(90, 90, 200, 200)], S) == 2  # covered anyway
    assert refused([sign], [(2000, 500, 2060, 525)], S) == 1  # 60 % of a plate is not enough
    # large by the head, below person_min_px, too weak to count (review of PR #72)
    doubtful = [Box("person", 1340, 1247, 68, 72, 0.4), Box("person", 2628, 1348, 76, 216, 0.4)]
    assert refused(doubtful, [], S, [WIDE]) == 2
    assert refused([Box("face", 0, 0, 90, 90, 0.9), VEHICLE], [], S) == 0  # counted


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
    whole = detectors.settings.model_copy(
        update={"object_tiles": (1, 1), "small_tile_up": 1.0, "person_flag_min": 0.2}
    )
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
