# Model licences and training data

The privacy blur (Stage 7b) and the shot planner (Stage 6) use three detection models. All
three are committed in `assets/models` with their licence files and are SHA-256 checked before
every use (`vienna_daily/render/detectors.py`).

| Model | File | Publisher | Weight licence | Trained on |
|---|---|---|---|---|
| YuNet (faces) | `face_detection_yunet_2023mar.onnx` | OpenCV Zoo | MIT (`LICENSE-yunet.txt`) | WIDER FACE |
| LPD-YuNet (plates) | `license_plate_detection_lpd_yunet_2023mar.onnx` | OpenCV Zoo | Apache-2.0 (`LICENSE-lpd-yunet.txt`) | CCPD (Chinese plates) |
| YOLOX-s (people, vehicles) | `object_detection_yolox_2022nov.onnx` | OpenCV Zoo | Apache-2.0 (`LICENSE-yolox.txt`) | COCO |

## Rule (lead decision, 2026-12-07)

- We rely on the licence that the model's **publisher** gives the **weights** (not only the
  code). A model is used only when that licence is clear and permits our use.
- Never AGPL or GPL models (e.g. Ultralytics YOLO, YOLOv5-face, YOLOv9 code).
- Not used because the weight licence is unclear: DSFD (Tencent, own licence file), RetinaFace
  weights trained on WIDER FACE, open-image-models plate detectors (MIT repository, weights
  derived from GPL-3 YOLOv9). SCRFD (InsightFace): weights are non-commercial.

## Known risk: training data

YuNet is trained on WIDER FACE. Mirrors of WIDER FACE (e.g. Hugging Face) tag the dataset
CC BY-NC-ND 4.0 (non-commercial). Its publisher (OpenCV Zoo) releases the YuNet weights under
MIT, and we rely on that licence. Whether the dataset's terms reach a model trained on it is
legally unsettled; this is a known, accepted risk, to be revisited if OpenCV Zoo changes the
licence or the channel's use changes.

## Known limit: face recall (measured 2026-12-07)

On the blind labelled check set (100 frames, data/store/privacy_check/labels-01.json; a face
counts from 12 px wide in the output where it appears) the blur hides 39 of 45 readable faces
= 86.7 % (plan frames and all frames, every and every 2nd frame; commits 0b860bc, 39b8baa).
Plates: 100 % (60/60 plan frames, 76/76 overall, 39b8baa). Tried without reaching 95 % on faces: full-resolution YuNet
(53 % -> 71 %), person and vehicle fallbacks from 0.7x the readable size (81 %), output-pixel
judging and YOLOX tiles (80 %), YuNet on 2x upscaled tiles (87 %). The remaining misses are
faces 10-35 px wide with no person detected around them (f006, f008, f013/f014, f015).

Head fallback (2026-12-08, 8b67cb4): ANY person found whose head area (top 22 % of the box) is
less than half covered gets it pixelated (`fallback.head_min_cover`). Faces: 43 of 45 = 95.6 %
(plan frames and all frames); left: f013/f014, one 10 px face with no person found. Extra
pixelated area: +0.05 points of the output on plan frames (16:9 15.36 -> 15.40 %, 9:16
12.67 -> 12.69 %). The floor became 0.955.

Smaller blur (2026-12-15, privacy.yaml v4 `plausible`): weak boxes of an impossible size are no
longer pixelated. Faces: 42 of 45 = 93.3 % (f030, a 12 px face, was hidden only by a false box);
plates: 76 of 76. The rules were chosen on this check set, so these two numbers are not
blind. The lead lowered the floor to 0.93.

Identifiable at output size (lead 2026-12-15, privacy.yaml v5; first with 40 px faces and 240 px
people, which the rest of this paragraph and the table measure): only faces at least 40 px tall and
plates at least 40 px wide in the output count and are pixelated (`need`); a face with no person
around it needs a score of 0.75, a plate must lie on a vehicle and have a plate's shape
(`accept`). Same check set, every 2nd frame, not blind (the values were chosen on it):

| | before (v4) | now (v5) |
|---|---|---|
| faces >= 40 px | 4/4 | 4/4 |
| plates >= 40 px | 69/69 | 69/69 |
| pixelated on no labelled face or plate, 16:9 / 9:16 | 7.2 % / 7.9 % | 4.0 % / 4.4 % |
| pixelated in all, 16:9 / 9:16 | 8.9 % / 9.0 % | 5.5 % / 5.4 % |

An area that holds the centre of any label counts as correct, also a whole plate zone around one
small plate, so the share "on no labelled face or plate" is a lower bound of the false area.

What 40 px gave up: only 4 labelled faces are that tall, so 95 % was hardly tested, and of the 17
labelled faces of 24 px or more only 8 were hidden (v4: all 17).

Lower sizes (lead 2026-12-17): `face_min_px` 24, `person_min_px` 145. Measured at 82beba8, same
check set, not blind:
- faces >= 24 px: **14 of 17 = 82.4 %, below the 95 % face gate, which therefore FAILS** (plan
  frames and all frames). Missed (source px): f025 60 x 60 (90 % covered) and 38 x 40 (0 %), f042
  35 x 40 (3 %); the proof flags none of the three;
- plates >= 40 px: 69 of 69; pixelated in all, 16:9 / 9:16: 5.5 % / 5.4 %.

All three had been FOUND: two were dropped as too small (the person 139 px tall, or only the upper
body in view), one lay partly above its head area. Fixes (lead 2026-12-17): a person also counts
when its head area is `face_min_px` tall (a standing person from about 109 px, so `person_min_px` 145
decides nothing now), `head_dilate` 0.1 -> 0.25, and the proof flags every found face or head from
`proof.flag_min_px` (14) that is not fully covered. Measured at e0e92ca, same check set:
- faces >= 24 px: 17 of 17, plates >= 40 px: 69 of 69 (both gates pass, unchanged at 95 %);
- pixelated in all, 16:9 / 9:16: 5.6 % / 5.4 %.

**Not blind evidence**: the fixes were made for three of these 17 faces; expect less on new footage.
Known limits: a face never found is not flagged; a head that sticks out of its estimated area is not
flagged; found faces seen in fewer than `proof.min_seen` frames are counted, not shown.

Compensating controls: the lead's proof sheet before any render is accepted
(`python -m vienna_daily.render.proof`), and a Stage 6 penalty for shots with people close to the
camera (YOLOX-s on the analysis proxies; `people` in config/scenes.yaml). A stronger face model needs a publisher's clear weight
licence (see the rule above).

## Adding a model

Record it in this table first: publisher, weight licence (with the licence file committed next
to the model), training data, and the SHA-256 in the code. Then the separate review.

Fewer plate zones (lead 2026-12-18, privacy.yaml v6): `need.vehicle_min_px` 100 -> 140 and
`fallback.plate_keep_confidence` 0.6 -> 0.45. Measured at a2e8f91, same check set, not blind:
faces 17 of 17, plates 68 of 69 = 98.6 % (missed: f023, 47 x 14 source px, 21 % covered, not
flagged); pixelated in all, 16:9 / 9:16: 5.3 % / 5.0 %. Rejected: no plate zone on a vehicle at
least 300 px wide with no plate found (plates 63 of 69 = 91.3 %: LPD-YuNet misses plates on close
cars too).
