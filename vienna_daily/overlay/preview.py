"""Preview the text overlay on a real video frame (developer tool; nothing is published).

Run with the project's .venv Python:
    .venv\\Scripts\\python.exe -m vienna_daily.overlay.preview --video <file> --at <sec> --out <dir>

One frame is read with ffmpeg (the video is only read, never written), centre-cropped to the
canvas aspect ratio, scaled to the canvas size, and every sample's overlay is put on top.
Writes <out>/overlay_<sample>.png for each sample in the samples YAML.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.media_tools import ToolError, find_tool
from vienna_daily.overlay.brand import Brand, BrandError, load_brand
from vienna_daily.overlay.render import OverlayError, OverlaySpec, render_overlay, save_png

DEFAULT_SAMPLES = PROJECT_ROOT / "tests" / "overlay_samples.yaml"


class PreviewError(Exception):
    """Raised when a preview cannot be made (bad input, missing ffmpeg, ffmpeg failure)."""


@dataclass(frozen=True)
class Crop:
    width: int
    height: int
    x: int
    y: int


def centre_crop(src_width: int, src_height: int, out_width: int, out_height: int) -> Crop:
    """Largest centred region of the source with the output's aspect ratio.

    Sizes are rounded down to even numbers (required by most ffmpeg pixel formats).
    """
    if min(src_width, src_height, out_width, out_height) <= 0:
        raise PreviewError("Frame and canvas sizes must be positive")
    if src_width * out_height > src_height * out_width:  # source is wider: trim the sides
        width, height = src_height * out_width // out_height, src_height
    else:  # source is taller (or equal): trim top and bottom
        width, height = src_width, src_width * out_height // out_width
    width -= width % 2
    height -= height % 2
    if width == 0 or height == 0:
        raise PreviewError("Source frame is too small to crop")
    return Crop(width, height, (src_width - width) // 2, (src_height - height) // 2)


def crop_filter(crop: Crop, out_width: int, out_height: int) -> str:
    """ffmpeg -vf filter chain: crop, then scale to the canvas."""
    return (
        f"crop={crop.width}:{crop.height}:{crop.x}:{crop.y},"
        f"scale={out_width}:{out_height}:flags=lanczos"
    )


def _tool(name: str) -> str:
    try:
        return find_tool(name)
    except ToolError as exc:
        raise PreviewError(str(exc)) from None


def _run(command: list[str]) -> bytes:
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise PreviewError(f"{Path(command[0]).name} failed: {message}")
    return result.stdout


def probe_size(video: Path) -> tuple[int, int]:
    """Width and height of the first video stream."""
    output = _run(
        [
            _tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(video),
        ]
    )
    try:
        stream = json.loads(output)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise PreviewError(f"Could not read the frame size of {video}") from exc


def extract_frame(video: Path, at: float, brand: Brand) -> Image.Image:
    """One frame at `at` seconds, cropped and scaled to the canvas, as RGBA."""
    width, height = brand.canvas_width, brand.canvas_height
    crop = centre_crop(*probe_size(video), width, height)
    png = _run(
        [
            _tool("ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-ss",
            f"{at:.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            crop_filter(crop, width, height),
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-",
        ]
    )
    if not png:
        raise PreviewError(f"No frame at {at} s in {video} (is the video shorter?)")
    with Image.open(io.BytesIO(png)) as frame:
        return frame.convert("RGBA")


def load_samples(path: Path) -> dict[str, OverlaySpec]:
    if not path.is_file():
        raise PreviewError(f"Samples file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not all(isinstance(v, Mapping) for v in data.values()):
        raise PreviewError(f"{path} must map sample names to overlay fields")
    try:
        return {str(name): OverlaySpec(**fields) for name, fields in data.items()}
    except TypeError as exc:
        raise PreviewError(f"Invalid sample in {path}: {exc}") from exc


def build_previews(
    video: Path, at: float, out_dir: Path, brand: Brand, samples: Mapping[str, OverlaySpec]
) -> list[Path]:
    if not video.is_file():
        raise PreviewError(f"Video not found: {video}")
    if at < 0:
        raise PreviewError("--at must be 0 or more seconds")
    frame = extract_frame(video, at, brand)
    written = []
    for name, spec in samples.items():
        image = frame.copy()
        image.alpha_composite(render_overlay(spec, brand))
        written.append(save_png(image.convert("RGB"), out_dir / f"overlay_{name}.png"))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.overlay.preview",
        description="Put every overlay sample on one video frame and save PNG previews.",
    )
    parser.add_argument("--video", type=Path, required=True, help="video file (read only)")
    parser.add_argument("--at", type=float, required=True, help="frame time in seconds")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument(
        "--samples", type=Path, default=DEFAULT_SAMPLES, help="samples YAML (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    try:
        paths = build_previews(
            args.video, args.at, args.out, load_brand(), load_samples(args.samples)
        )
    except (PreviewError, OverlayError, BrandError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
