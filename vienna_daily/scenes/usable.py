"""Measure the car's dashboard (a fixed band at the bottom of the footage) from real frames.

    .venv\\Scripts\\python.exe -m vienna_daily.scenes.usable PROXY [PROXY ...] [--fps 0.2]

The dashboard does not move with the camera, so in the MEAN of frames sampled over a drive
its top edge stays sharp while the moving road and houses blur out. Per column of the mean
raw luma (scenes.analysis.sampled_frames, luma=True; lightly blurred) the strongest
horizontal edge in the lower half is taken; the dashboard's highest point is the EDGE_PCT
percentile of those rows (a few columns may catch something else). Band = the rows below it,
as a share of the height, plus MARGIN.

A clip that stood still keeps sharp scene edges in its mean (a parked clip read 0.458 for a
dashboard of about 0.27), so measure only clips that were driving. Per session (several clips
of one mount) take the LARGEST band, rounded up to the next 0.01 (`session`): no sliver of
dashboard may show.
The result is the `bottom` of a usable_area rule in config/scenes.yaml. A measuring tool only:
it prints, it never changes the config.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from vienna_daily.scenes.analysis import AnalysisError, Tools, proxy_size, sampled_frames

EDGE_PCT = 5  # percentile of the per-column edge rows: the dashboard's highest point
MARGIN = 0.01  # share of the height added above the measured edge
MIN_FRAMES = 5


def mean_frame(frames: Iterable[np.ndarray]) -> np.ndarray:
    total: np.ndarray | None = None
    count = 0
    for frame in frames:
        values = frame.astype(np.float64)
        total = values if total is None else total + values
        count += 1
    if total is None or count < MIN_FRAMES:
        raise AnalysisError(f"need at least {MIN_FRAMES} frames, got {count}")
    result: np.ndarray = (total / count).astype(np.float32)
    return result


def edge_rows(mean: np.ndarray) -> np.ndarray:
    """Per column: the row of the strongest horizontal edge in the lower half."""
    gradient = np.abs(cv2.Sobel(cv2.GaussianBlur(mean, (5, 5), 0), cv2.CV_32F, 0, 1, ksize=3))
    top = mean.shape[0] // 2
    rows: np.ndarray = top + gradient[top:].argmax(axis=0)
    return rows


def bottom_band(mean: np.ndarray) -> float:
    """The dashboard band at the bottom as a share of the height (MARGIN included)."""
    height = int(mean.shape[0])
    highest = float(np.percentile(edge_rows(mean), EDGE_PCT))
    return round(min(0.49, (height - highest) / height + MARGIN), 3)


def session(bands: Sequence[float]) -> float:
    """One mount, several clips: the largest band, rounded up to 0.01 (module docstring)."""
    if not bands:
        raise ValueError("no bands")
    return math.ceil(round(max(bands) * 100, 6)) / 100


def measure_proxy(proxy: Path, fps: float, tools: Tools) -> float:
    width, height = proxy_size(proxy, tools)
    return bottom_band(
        mean_frame(sampled_frames(proxy, fps, (0, 0, width, height), tools, luma=True))
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vienna_daily.scenes.usable")
    parser.add_argument(
        "proxies", nargs="+", type=Path, help="proxies of ONE session, driving clips only"
    )
    parser.add_argument("--fps", type=float, default=0.2, help="frames per second sampled")
    args = parser.parse_args(argv)
    tools = Tools.find()
    bands = []
    for proxy in args.proxies:
        try:
            band = measure_proxy(proxy, args.fps, tools)
        except AnalysisError as exc:
            print(f"{proxy.name}: not measured ({exc})")
            continue
        bands.append(band)
        print(f"{proxy.name}: bottom band {band:.3f}")
    if not bands:
        print("AnalysisError: no proxy could be measured", file=sys.stderr)
        return 1
    print(f"session: bottom {session(bands):.2f} (the largest, rounded up)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
