"""Stage 6e: a short 9:16 test crop of one planned shot, at its real upscale.

It lets the lead judge the upscale quality before Stage 7 renders anything: the shot's 9:16
window is cut from the SOURCE (read only; its fingerprint is checked first, as render will
do), scaled to the vertical profile's size with lanczos, and written as H.264 to
<output_dir>/test_crops/ (rebuildable; an existing file is never replaced). It may run past
the shot's end (default 10 s), only to give enough to look at. No tone mapping: an HDR
source looks flat here (render decides HDR -> SDR in Stage 7).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.ingest.index import fingerprint
from vienna_daily.scenes.analysis import TIMEOUT, AnalysisError, Tools, _last_line

HDR_TRANSFERS = ("arib-std-b67", "smpte2084")


def crop_preview(
    plan: ShotPlan, shot_id: str, out_dir: Path, plan_name: str, tools: Tools,
    seconds: float = 10.0,
) -> tuple[Path, list[str]]:  # fmt: skip
    """Write the test crop; returns its path and notes for the report."""
    shot = next((s for s in plan.shots if s.id == shot_id), None)
    if shot is None:
        raise AnalysisError(f"{plan_name} has no shot {shot_id}")
    window = shot.crop_9x16
    if window is None:
        raise AnalysisError(f"{shot_id} has no 9:16 window")
    tall = next((p for p in plan.profiles.values() if p.vertical), None)
    if tall is None:
        raise AnalysisError(f"{plan_name} has no vertical profile")
    clip = next(c for c in plan.clips if c.path == shot.clip)
    source = Path(clip.path)
    if not source.is_file():
        raise AnalysisError(f"the source {source} is not available")
    if fingerprint(source, source.stat().st_size) != clip.fingerprint:
        raise AnalysisError(f"the source {source.name} changed since the plan was made")
    target = out_dir / f"{plan_name}-{shot_id}-9x16.mp4"
    if target.exists():
        raise AnalysisError(f"{target} already exists; delete it to make it again")
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = (
        f"crop={window.width}:{window.height}:{window.x}:{window.y},"
        f"scale={tall.width}:{tall.height}:flags=lanczos,format=yuv420p"
    )
    try:
        result = tools.run(
            [tools.ffmpeg, "-v", "error", "-nostdin", "-n", "-ss", f"{shot.start:.3f}",
         "-t", f"{seconds:.3f}", "-i", str(source), "-vf", filters, "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-movflags", "+faststart",
         str(target)],
            capture_output=True, check=False, timeout=TIMEOUT,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        target.unlink(missing_ok=True)  # a partial file would block the next try
        raise AnalysisError(f"the test crop timed out after {TIMEOUT:.0f} s") from None
    if result.returncode != 0:
        target.unlink(missing_ok=True)
        raise AnalysisError(f"the test crop failed: {_last_line(result.stderr)}")
    notes = [
        f"{shot_id}: {source.name} from {shot.start:.1f} s, {seconds:.0f} s, window "
        f"{window.width}x{window.height} at x={window.x} y={window.y}, upscaled "
        f"{window.upscale:.2f}x to {tall.width}x{tall.height} (lanczos)"
    ]
    if clip.info.color_transfer in HDR_TRANSFERS:
        notes.append(f"HDR source ({clip.info.color_transfer}): not tone-mapped in this test")
    return target, notes
