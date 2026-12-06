"""python -m vienna_daily.scenes --date YYYY-MM-DD [--dry-run]

Makes the shot plan of one publication date (see scenes/plan.py) from the clips in
<work_dir>/clips.db and their proxies, and writes it as a DRAFT to
<store_dir>/shot_plans/ (create-only). --dry-run analyses and chooses, prints the summary,
and writes no plan (the analysis cache in <work_dir>/scenes is still filled: it is
rebuildable). Runs under the shared heavy-job lock.

Exit codes: 0 done; 1 no plan (the message says why).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from zoneinfo import ZoneInfo

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.media_tools import ToolError
from vienna_daily.core.run_manifest import code_version
from vienna_daily.edit.profiles import DEFAULT_RENDER, RenderProfileError, load_render_profiles
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.index import ClipIndex
from vienna_daily.scenes.analysis import AnalysisError, ClipMeasures, Tools, analyse
from vienna_daily.scenes.faces import FaceModelError, versions
from vienna_daily.scenes.plan import (
    Meta,
    PlanError,
    build_plan,
    next_plan_path,
    stored_plans,
    used_spans,
    write_plan,
)
from vienna_daily.scenes.settings import DEFAULT_SCENES, ScenesConfigError, load_scenes_settings

log = logging.getLogger(__name__)


def config_sha256(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def usable_clips(records: Sequence[ClipRecord]) -> tuple[list[ClipRecord], list[str]]:
    """The clips a plan can use, and a line for each one left out."""
    ok, skipped = [], []
    for record in records:
        if record.status != "ok" or record.info is None:
            skipped.append(f"{record.name}: status {record.status}")
        elif record.proxy_status != "ok" or not record.proxy_path:
            skipped.append(f"{record.name}: no valid proxy")
        else:
            ok.append(record)
    return ok, skipped


def summary(plan: ShotPlan) -> list[str]:
    lines = [f"Plan for {plan.date}: {len(plan.shots)} shots"]
    for name, pick in plan.profiles.items():
        lines.append(f"  {name}: {len(pick.shots)} shots, {pick.seconds:.0f} s")
    flagged = [s for s in plan.shots if s.crop_9x16 is not None and s.crop_9x16.upscale > 1.0]
    if flagged:
        factors = sorted({s.crop_9x16.upscale for s in flagged if s.crop_9x16 is not None})
        lines.append(f"  9:16 upscaled: {len(flagged)} shots ({', '.join(map(str, factors))}x)")
    closeups = sum(s.face_closeup for s in plan.shots)
    if closeups:
        lines.append(f"  face close-ups (penalised): {closeups}")
    for clip in plan.clips:
        note = f" ({'; '.join(clip.notes)})" if clip.notes else ""
        lines.append(
            f"  {Path(clip.path).name}: {clip.unused_seconds / 60:.1f} min unused left{note}"
        )
    lines += [f"WARNING: {w}" for w in plan.warnings]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.scenes",
        description="Choose the shots of one publication date and write a draft shot plan.",
    )
    parser.add_argument("--date", required=True, type=dt.date.fromisoformat,
                        help="the publication date, YYYY-MM-DD")  # fmt: skip
    parser.add_argument("--dry-run", action="store_true", help="choose and show; write no plan")
    args = parser.parse_args(argv)
    date: dt.date = args.date
    try:
        config = load_config()
        settings = load_scenes_settings()
        profiles = load_render_profiles()
        paths = build_paths(config, create=False)
        db_path = paths.work_dir / "clips.db"
        folder = paths.store_dir / "shot_plans"
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(paths.log_file)
        if not db_path.is_file():
            raise PlanError(f"{db_path} does not exist: run ingest --scan --proxies first")
        code = code_version(config.project_root)
        print(f"Code: {code}")
        job = f"scenes --date {date.isoformat()}" + (" --dry-run" if args.dry_run else "")
        log.info("%s started, code %s", job, code)
        with JobLock(lock_dir(config.project_root, paths.work_dir), job):
            stored = stored_plans(folder)
            # refuse before the long analysis (a dry run writes nothing: never refused)
            target = None if args.dry_run else next_plan_path(folder, stored, date)
            used = used_spans(stored, date, settings.look_back_days)
            with ClipIndex(db_path, config.backup_dir) as index:
                clips, skipped = usable_clips(index.all())
            for line in skipped:
                print(f"Skipped {line}")
            tools = Tools.find()
            cache = paths.work_dir / "scenes"
            done = 0

            def measures_for(clip: ClipRecord) -> ClipMeasures:
                nonlocal done
                done += 1
                print(f"Analysing {clip.name} ({done}/{len(clips)})", flush=True)
                usable = settings.usable_area_for(clip.path)
                return analyse(clip, settings.analysis, usable, cache, tools, settings.faces)

            meta = Meta(
                created_at=dt.datetime.now(ZoneInfo(config.timezone)).isoformat(timespec="seconds"),
                code=code,
                config_sha256=config_sha256(DEFAULT_SCENES, DEFAULT_RENDER),
                versions={**versions(), "ffmpeg": tools.version},
            )
            plan = build_plan(date, clips, measures_for, settings, profiles, used, meta)
            for line in summary(plan):
                print(line)
            if args.dry_run:
                print("Dry run: no plan written.")
                return 0
            assert target is not None  # set whenever this is not a dry run
            write_plan(target, plan)
        print(f"Plan written (draft, to approve or reject): {target}")
        log.info("%s: wrote %s", job, target)
        return 0
    except (
        PlanError,
        AnalysisError,
        FaceModelError,
        ConfigError,
        ScenesConfigError,
        RenderProfileError,
        IngestError,
        JobLockError,
        ToolError,
        OSError,
    ) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
