"""python -m vienna_daily.scenes ACTION

--date YYYY-MM-DD [--dry-run] [--supersede PLAN --reason TEXT]
    Makes the shot plan of one publication date (see scenes/plan.py) from the clips in
    <work_dir>/clips.db and their proxies, writes it as a DRAFT to <store_dir>/shot_plans/
    (create-only) and its contact sheet to <output_dir>/shot_plans/<plan>.png. --dry-run
    analyses and chooses, prints the summary and writes only the sheet
    (dry-run-<date>.png); the analysis cache in <work_dir>/scenes is rebuildable.
    --supersede: replace the APPROVED plan PLAN of that date. The new plan is made as if PLAN
    had never been approved, written as a draft, with a create-only supersede record (the
    reason); PLAN stops counting only once the new plan is approved (scenes/plan.py).
--approve PLAN [--note TEXT] / --reject PLAN [--note TEXT]
    Writes the decision file. Approving re-checks every shot against all approved plans in
    the look-back (both directions) and refuses on overlap (scenes/plan.py `decide`).
--reject-range CLIP START END --reason TEXT
    The lead rejects seconds START-END of one clip (CLIP: its file name or a unique part of
    it, e.g. 0001), e.g. for an A-pillar or a wiper: stored create-only in
    <store_dir>/shot_rejects/ (scenes/rejects.py); no plan picks a shot overlapping it.
--sheet PLAN
    Makes the contact sheet again and prints the crop-offset report.
--test-crop PLAN --shot ID [--seconds 10]
    A 9:16 test crop of one shot from the source at its real upscale (scenes/preview.py).

PLAN is a plan file name in <store_dir>/shot_plans/. Heavy or writing actions run under the
shared heavy-job lock.

Exit codes: 0 done; 1 no plan (the message says why).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.config import Config
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.media_tools import ToolError
from vienna_daily.core.paths import Paths
from vienna_daily.core.run_manifest import code_version
from vienna_daily.edit.profiles import DEFAULT_RENDER, RenderProfileError, load_render_profiles
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.index import ClipIndex
from vienna_daily.scenes.analysis import AnalysisError, ClipMeasures, Tools, analyse
from vienna_daily.scenes.faces import FaceModelError, versions
from vienna_daily.scenes.plan import (
    Meta,
    PlanError,
    StoredPlan,
    build_plan,
    decide,
    next_plan_path,
    stored_plans,
    used_spans,
    write_plan,
    write_supersede,
)
from vienna_daily.scenes.preview import crop_preview
from vienna_daily.scenes.rejects import FOLDER as REJECTS
from vienna_daily.scenes.rejects import find_clip, load_rejects, write_reject
from vienna_daily.scenes.settings import (
    DEFAULT_SCENES,
    ScenesConfigError,
    ScenesSettings,
    load_scenes_settings,
)
from vienna_daily.scenes.sheet import contact_sheet, offset_report, proxy_frames, write_png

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
    if plan.time_of_day is not None:
        tags = Counter(c.time_of_day for c in plan.clips)
        counted = ", ".join(f"{n} {tag}" for tag, n in sorted(tags.items(), key=str))
        lines.append(f"  time of day: {plan.time_of_day} only (clips: {counted})")
    for name, pick in plan.profiles.items():
        lines.append(f"  {name}: {len(pick.shots)} shots, {pick.seconds:.0f} s")
    vertical = {sid for p in plan.profiles.values() if p.vertical for sid in p.shots}
    flagged = [
        s
        for s in plan.shots
        if s.id in vertical and s.crop_9x16 is not None and s.crop_9x16.upscale > 1.0
    ]
    if flagged:  # only the shots the vertical profile uses
        factors = sorted({s.crop_9x16.upscale for s in flagged if s.crop_9x16 is not None})
        lines.append(
            f"  9:16 upscaled: {len(flagged)} of {len(vertical)} vertical shots "
            f"({', '.join(map(str, factors))}x)"
        )
    by_id = {s.id: s for s in plan.shots}
    for name, pick in plan.profiles.items():
        counts = Counter(Path(by_id[sid].clip).name for sid in pick.shots)
        listed = ", ".join(f"{clip} {n}" for clip, n in sorted(counts.items()))
        lines.append(f"  {name} per clip: {listed}")
    closeups = sum(s.face_closeup for s in plan.shots)
    if closeups:
        lines.append(f"  face close-ups (penalised): {closeups}")
    for clip in plan.clips:
        note = f" ({'; '.join(clip.notes)})" if clip.notes else ""
        lines.append(
            f"  {Path(clip.path).name}: {clip.unused_seconds / 60:.1f} min unused left{note}"
        )
    lines += [f"WARNING: {w}" for w in plan.warnings]
    lines.append("Shots (id clip in-out total):")
    lines += [
        f"  {s.id} {Path(s.clip).name} {s.start:.1f}-{s.end:.1f} {s.scores.total:.2f}"
        for s in plan.shots
    ]
    return lines


def _now(config: Config) -> str:
    return dt.datetime.now(ZoneInfo(config.timezone)).isoformat(timespec="seconds")


def _stored(folder: Path, name: str) -> StoredPlan:
    """A plan of the shot_plans folder, by file name (a path is reduced to its name)."""
    wanted = Path(name).name
    for item in stored_plans(folder):
        if item.path.name == wanted:
            return item
    raise PlanError(f"no shot plan {wanted} in {folder}")


def write_sheet(plan: ShotPlan, name: str, out_dir: Path, db_path: Path, config: Config,
                tools: Tools) -> Path:  # fmt: skip
    """The plan's contact sheet as <out_dir>/<name>.png (frames from the proxies)."""
    proxies: dict[str, Path] = {}
    with ClipIndex(db_path, config.backup_dir) as index:
        for clip in plan.clips:
            record = index.get(clip.path)
            if record is None or record.proxy_status != "ok" or not record.proxy_path:
                raise PlanError(f"no valid proxy for {Path(clip.path).name} (contact sheet)")
            proxies[clip.path] = Path(record.proxy_path)
    target = out_dir / f"{name}.png"
    write_png(target, contact_sheet(plan, proxy_frames(proxies, tools)))
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.scenes",
        description="Shot plans: make a draft, show it, approve or reject it, test a crop.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--date", type=dt.date.fromisoformat,
                        help="make the plan of this publication date, YYYY-MM-DD")  # fmt: skip
    action.add_argument("--approve", metavar="PLAN", help="approve this plan file")
    action.add_argument("--reject", metavar="PLAN", help="reject this plan file")
    action.add_argument("--sheet", metavar="PLAN", help="make the contact sheet again")
    action.add_argument("--reject-range", nargs=3, metavar=("CLIP", "START", "END"),
                        help="reject seconds START-END of a clip (needs --reason)")  # fmt: skip
    action.add_argument("--test-crop", metavar="PLAN", help="a 9:16 test crop of one shot")
    parser.add_argument("--dry-run", action="store_true",
                        help="with --date: choose and show; write no plan")  # fmt: skip
    parser.add_argument("--note", default="", help="with --approve / --reject")
    parser.add_argument(
        "--supersede",
        metavar="PLAN",
        help="with --date: replace this APPROVED plan (needs --reason)",
    )
    parser.add_argument("--reason", default="",
                        help="with --reject-range (e.g. A-pillar) or --supersede")  # fmt: skip
    parser.add_argument("--shot", help="with --test-crop: the shot id, e.g. s003")
    parser.add_argument("--seconds", type=float, help="with --test-crop (default 10)")
    args = parser.parse_args(argv)
    if args.dry_run and args.date is None:
        parser.error("--dry-run is only used with --date")
    if args.note and not (args.approve or args.reject):
        parser.error("--note is only used with --approve or --reject")
    if args.supersede and args.date is None:
        parser.error("--supersede is only used with --date")
    reason = bool(args.reason.strip())
    if not reason and (args.reject_range or args.supersede):
        flag = "--reject-range" if args.reject_range else "--supersede"
        parser.error(f"{flag} needs --reason")
    if reason and not (args.reject_range or args.supersede):
        parser.error("--reason is only used with --reject-range or --supersede")
    if args.reject_range:
        try:
            start, end = float(args.reject_range[1]), float(args.reject_range[2])
        except ValueError:
            parser.error("--reject-range START and END are seconds, e.g. 230 262")
    if bool(args.shot) != bool(args.test_crop):
        parser.error("--test-crop needs --shot, and --shot is only used with --test-crop")
    if args.seconds is not None and not args.test_crop:
        parser.error("--seconds is only used with --test-crop")
    if args.seconds is not None and not 0 < args.seconds <= 60:
        parser.error("--seconds must be more than 0 and at most 60")
    try:
        config = load_config()
        settings = load_scenes_settings()
        paths = build_paths(config, create=False)
        db_path = paths.work_dir / "clips.db"
        folder = paths.store_dir / "shot_plans"
        sheets = paths.output_dir / "shot_plans"
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(paths.log_file)
        if not db_path.is_file():
            raise PlanError(f"{db_path} does not exist: run ingest --scan --proxies first")
        lock = lock_dir(config.project_root, paths.work_dir)
        if args.approve or args.reject:
            name = args.approve or args.reject
            decision: Literal["approved", "rejected"] = "approved" if args.approve else "rejected"
            with JobLock(lock, f"scenes --{decision[:-1]} {Path(name).name}"):
                rejected = load_rejects(paths.store_dir / REJECTS)
                target = decide(_stored(folder, name).path, decision, settings.look_back_days,
                                _now(config), args.note, rejected)  # fmt: skip
            print(f"{Path(name).name}: {decision} ({target.name})")
            log.info("scenes: %s %s", decision, Path(name).name)
            return 0
        if args.reject_range:
            with JobLock(lock, f"scenes --reject-range {' '.join(args.reject_range)}"):
                with ClipIndex(db_path, config.backup_dir) as index:
                    record = find_clip(index.all(), args.reject_range[0])
                target = write_reject(paths.store_dir / REJECTS, record, start, end, args.reason,
                                      _now(config))  # fmt: skip
            print(f"{record.name}: rejected {start:g}-{end:g} s ({args.reason.strip()}): {target}")
            log.info("scenes: rejected %s %g-%g s", record.name, start, end)
            return 0
        tools = Tools.find()
        if args.sheet:
            item = _stored(folder, args.sheet)
            with JobLock(lock, f"scenes --sheet {item.path.name}"):  # reads the proxies
                sheet = write_sheet(item.plan, item.path.stem, sheets, db_path, config, tools)
            for line in offset_report(item.plan):
                print(line)
            print(f"Contact sheet: {sheet}")
            return 0
        if args.test_crop:
            item = _stored(folder, args.test_crop)
            with JobLock(lock, f"scenes --test-crop {item.path.name} --shot {args.shot}"):
                clip, notes = crop_preview(item.plan, args.shot, paths.output_dir / "test_crops",
                                           item.path.stem, tools, args.seconds or 10.0)  # fmt: skip
            for line in notes:
                print(line)
            print(f"Test crop: {clip}")
            return 0
        return _make(args.date, args.dry_run, config, settings, paths, db_path, folder,
                     sheets, lock, tools, args.supersede, args.reason)  # fmt: skip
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


def _make(date: dt.date, dry_run: bool, config: Config, settings: ScenesSettings, paths: Paths,
          db_path: Path, folder: Path, sheets: Path, lock: Path, tools: Tools,
          supersede: str | None = None, reason: str = "") -> int:  # fmt: skip
    """--date: make (or with dry_run only show) the plan of `date`, and its contact sheet."""
    profiles = load_render_profiles()
    code = code_version(config.project_root)
    print(f"Code: {code}")
    job = f"scenes --date {date.isoformat()}" + (" --dry-run" if dry_run else "")
    job += f" --supersede {Path(supersede).name}" if supersede else ""
    log.info("%s started, code %s", job, code)
    with JobLock(lock, job):
        stored = stored_plans(folder)
        old = None if supersede is None else _stored(folder, supersede)
        # refuse before the long analysis (a dry run writes no plan: never refused, but a
        # supersede is checked)
        target = None if dry_run else next_plan_path(folder, stored, date, old)
        if dry_run and old is not None and not (old.approved and old.plan.date == str(date)):
            raise PlanError(f"{old.path.name} is not the approved plan of {date}")
        # the superseded plan's shots are free for its replacement
        free = [s for s in stored if old is None or s.path != old.path]
        used = used_spans(free, date, settings.look_back_days)
        with ClipIndex(db_path, config.backup_dir) as index:
            clips, skipped = usable_clips(index.all())
        for line in skipped:
            print(f"Skipped {line}")
        cache = paths.work_dir / "scenes"
        done = 0

        def measures_for(clip: ClipRecord) -> ClipMeasures:
            nonlocal done
            done += 1
            print(f"Analysing {clip.name} ({done}/{len(clips)})", flush=True)
            usable = settings.usable_area_for(clip.path)
            return analyse(
                clip,
                settings.analysis,
                usable,
                cache,
                tools,
                settings.faces,
                settings.exposure,
                settings.people,
            )

        meta = Meta(
            created_at=_now(config),
            code=code,
            config_sha256=config_sha256(DEFAULT_SCENES, DEFAULT_RENDER),
            versions={**versions(), "ffmpeg": tools.version},
        )
        rejected = load_rejects(paths.store_dir / REJECTS)
        plan = build_plan(date, clips, measures_for, settings, profiles, used, meta, rejected)
        for line in [*summary(plan), *offset_report(plan)]:
            print(line)
        # the sheet first: if it fails, no plan was written (the error says so plainly)
        name = f"dry-run-{date.isoformat()}" if target is None else target.stem
        sheet = write_sheet(plan, name, sheets, db_path, config, tools)
        print(f"Contact sheet: {sheet}")
        if target is None:
            print("Dry run: no plan written.")
            return 0
        write_plan(target, plan)
        if old is not None:
            record = write_supersede(old, target, _now(config), reason)
            print(f"Supersede record: {record} (in force once {target.name} is approved)")
    print(f"Plan written (draft, to approve or reject): {target}")
    log.info("%s: wrote %s", job, target)
    return 0
