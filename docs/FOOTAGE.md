# Footage guide

How to film so that the pipeline can use as much of the footage as possible. Ingest reads
the folders in `config/ingest.yaml` read only; nothing here changes old footage.

## Camera mount: keep the dashboard out of the frame

Tilt or mount the camera so that the dashboard (and anything lying on it) is **not** in the
frame. Then the whole frame is usable and the 9:16 (vertical) crop needs no upscale.

Why: the vertical video is a 9:16 crop of the full frame height. With the dashboard in the
bottom 29 % of a 4K frame (the 2026-11-12 clips), only 1534 of 2160 px are usable, so a
1080x1920 output is upscaled about 1.25x. Scene selection allows up to
`crop.max_upscale_9x16` (config/scenes.yaml, 1.26) and flags every upscaled shot; 16:9 is
never upscaled.

When a mount still shows part of the car, add a usable-area rule for its files in
`config/scenes.yaml` (`usable_area`: a file-name pattern and the share of the upright frame
left out on each side, measured from real frames). Clips without a rule use the whole frame
and their plan says "no usable-area rule".

## Resolution

Film in 4K. A 1080p clip is used for 16:9 only: its 9:16 crop (607 px wide) would need far
more than the allowed upscale.
