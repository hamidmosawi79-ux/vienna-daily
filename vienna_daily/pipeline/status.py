"""Where one date stands in the pipeline, and the next command: read only.

    python -m vienna_daily.pipeline --date YYYY-MM-DD

Each step is one of:
- DONE: its output exists (and, where there is a human gate, the lead decided);
- LEAD: waiting for the lead (approve a fact or a plan, review proof sheets, decide a review
  plan, confirm an upload);
- TODO: the next command to run;
- WAIT: an earlier step must finish first.

The steps, in order: footage (clips.db + proxies), Daily Fact (content.db), shot plan
(data/store/shot_plans), privacy proof (sheets + masks), render (every platform and profile
in render.yaml), review (a plan and a decision per output), publish (publish.db).

Nothing is written, migrated or locked: databases are opened read only, and a missing one is
reported, never created. The checks are the cheap ones (files present, decisions recorded);
each command still runs its own full checks when it runs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.migrations import read_only_uri
from vienna_daily.core.paths import build_paths
from vienna_daily.edit.profiles import (
    RenderProfileError,
    load_render_platforms,
    load_render_profiles,
)
from vienna_daily.render.privacy_masks import FOLDER as MASKS
from vienna_daily.render.privacy_masks import proof_folder
from vienna_daily.scenes.plan import PlanError, StoredPlan, stored_plans

State = Literal["DONE", "LEAD", "TODO", "WAIT"]
PY = r".venv\Scripts\python.exe -m"


@dataclass(frozen=True)
class Step:
    name: str
    state: State
    detail: str
    command: str = ""

    def lines(self) -> list[str]:
        out = [f"[{self.state}] {self.name}: {self.detail}"]
        if self.command:
            out.append(f"       > {self.command}")
        return out


@dataclass(frozen=True)
class Where:
    work_dir: Path
    store_dir: Path
    output_dir: Path
    platforms: tuple[str, ...]
    profiles: tuple[str, ...]


def _query(db: Path, sql: str, args: Sequence[str] = ()) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(read_only_uri(db), uri=True)
    try:
        return [tuple(row) for row in conn.execute(sql, tuple(args)).fetchall()]
    finally:
        conn.close()


def footage(where: Where) -> Step:
    db = where.work_dir / "clips.db"
    if not db.is_file():
        return Step("footage", "TODO", "no clip index", f"{PY} vienna_daily.ingest --scan")
    try:
        rows = _query(
            db, "SELECT COUNT(*), SUM(proxy_status = 'ok') FROM clips WHERE status != 'missing'"
        )
    except sqlite3.Error as exc:
        return Step(
            "footage", "TODO", f"clips.db unreadable ({exc})", f"{PY} vienna_daily.ingest --scan"
        )
    clips, proxies = (v if isinstance(v, int) else 0 for v in rows[0])  # SUM of none: NULL
    if clips == 0 or proxies == 0:
        return Step(
            "footage",
            "TODO",
            f"{clips} clips, {proxies} proxies",
            f"{PY} vienna_daily.ingest --scan --proxies",
        )
    return Step("footage", "DONE", f"{clips} clips, {proxies} with a proxy")


def fact(where: Where, day: str) -> tuple[Step, bool]:
    db = where.store_dir / "content.db"
    make = f"{PY} vienna_daily.content.daily_fact --date {day}"
    if not db.is_file():
        return Step("Daily Fact", "TODO", "no content.db yet", make), False
    try:
        rows = _query(db, "SELECT status, topic FROM facts WHERE date = ?", (day,))
    except sqlite3.Error as exc:
        return Step("Daily Fact", "TODO", f"content.db unreadable ({exc})"), False
    if not rows:
        return Step("Daily Fact", "TODO", "no fact for this date", make), False
    status, topic = str(rows[0][0]), str(rows[0][1])
    if status == "approved":
        return Step("Daily Fact", "DONE", f"approved: {topic}"), True
    if status == "draft":
        return (
            Step(
                "Daily Fact",
                "LEAD",
                f"draft waiting for your review: {topic} (check it against the official "
                "source; your own wording: --english TEXT --persian TEXT)",
                f"{PY} vienna_daily.content.daily_fact --approve {day}",
            ),
            False,
        )
    return Step("Daily Fact", "TODO", f"{status}: make a new draft", make), False


def plan(where: Where, day: str) -> tuple[Step, StoredPlan | None]:
    try:
        plans = [p for p in stored_plans(where.store_dir / "shot_plans") if p.plan.date == day]
    except (PlanError, OSError) as exc:
        return Step("shot plan", "TODO", f"plans unreadable: {exc}"), None
    approved = [p for p in plans if p.approved]
    if approved:
        item = approved[-1]
        return Step("shot plan", "DONE", f"approved: {item.path.name}"), item
    drafts = [p for p in plans if p.decision is None]
    if drafts:
        name = drafts[-1].path.name
        return (
            Step(
                "shot plan",
                "LEAD",
                f"draft waiting for your review: {name} (contact sheet: "
                f"{PY} vienna_daily.scenes --sheet {name})",
                f"{PY} vienna_daily.scenes --approve {name}",
            ),
            None,
        )
    return Step("shot plan", "TODO", "no plan", f"{PY} vienna_daily.scenes --date {day}"), None


def proof(where: Where, item: StoredPlan | None) -> tuple[Step, bool]:
    if item is None:
        return Step("privacy proof", "WAIT", "needs an approved shot plan"), False
    folder = proof_folder(where.work_dir, item.path)
    run = f"{PY} vienna_daily.render.proof --plan {item.path.name}"
    missing = [
        shot.id
        for shot in item.plan.shots
        if not _mask_fits(folder / MASKS / f"{shot.id}.json", item.sha256)
    ]
    sheets = sorted(folder.glob("proof-*.png")) if folder.is_dir() else []
    if missing or not sheets:
        what = f"{len(missing)} of {len(item.plan.shots)} shots without current masks"
        return Step(
            "privacy proof", "TODO", f"{what}, {len(sheets)} sheets (about 1.5 h)", run
        ), False
    return (
        Step(
            "privacy proof",
            "LEAD",
            f"{len(sheets)} sheets in {folder}: look at every sheet; a bad range is rejected "
            "with scenes --reject-range, then a new plan",
        ),
        True,
    )


def _mask_fits(path: Path, plan_sha256: str) -> bool:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    key = data.get("key") if isinstance(data, dict) else None
    return isinstance(key, dict) and key.get("plan_sha256") == plan_sha256


def render(where: Where, day: str, item: StoredPlan | None, proof_ready: bool) -> tuple[Step, bool]:
    if item is None or not proof_ready:
        return Step("render", "WAIT", "needs an approved fact, plan and proof"), False
    missing = [
        f"{platform}/{profile}"
        for platform in where.platforms
        for profile in where.profiles
        if not _rendered(where.output_dir / platform / f"daily_fact_{day}" / f"{profile}.mp4")
    ]
    if missing:
        return (
            Step(
                "render",
                "TODO",
                f"{len(missing)} outputs missing ({', '.join(missing[:4])}"
                f"{' ...' if len(missing) > 4 else ''}); only after you reviewed every proof sheet",
                f"{PY} vienna_daily.render --plan {item.path.name} --privacy-proof-reviewed",
            ),
            False,
        )
    return Step("render", "DONE", f"{len(where.platforms) * len(where.profiles)} outputs"), True


def _rendered(video: Path) -> bool:
    return video.is_file() and video.with_suffix(".json").is_file()


def review(where: Where, day: str, rendered: bool) -> tuple[Step, list[Path]]:
    if not rendered:
        return Step("review", "WAIT", "needs every rendered output"), []
    plans: list[Path] = []
    undecided: list[Path] = []
    approved: list[Path] = []
    for platform in where.platforms:
        folder = where.output_dir / platform / f"daily_fact_{day}"
        for profile in where.profiles:
            path = folder / f"publish_plan_{profile}.json"
            if not path.is_file():
                continue
            plans.append(path)
            decision = folder / f"review_decision_{profile}.json"
            verdict = _decision(decision)
            if verdict == "":
                undecided.append(path)
            elif verdict == "approved":
                approved.append(path)
    expected = len(where.platforms) * len(where.profiles)
    if len(plans) < expected:
        return (
            Step(
                "review",
                "TODO",
                f"{len(plans)} of {expected} review plans",
                f"{PY} vienna_daily.review --date {day}",
            ),
            [],
        )
    if undecided:
        return (
            Step(
                "review",
                "LEAD",
                f"{len(undecided)} of {expected} outputs waiting for your decision (watch the "
                "video, read caption_<profile>.txt)",
                f"{PY} vienna_daily.review --approve {undecided[0]} --confirm APPROVE",
            ),
            approved,
        )
    return Step(
        "review", "DONE", f"{len(approved)} approved, {expected - len(approved)} rejected"
    ), approved


def _decision(path: Path) -> str:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return ""
    value = data.get("decision") if isinstance(data, dict) else None
    return value if value in ("approved", "rejected") else ""


def publish(where: Where, day: str, approved: list[Path]) -> Step:
    if not approved:
        return Step("publish", "WAIT", "needs an approved review plan")
    db = where.store_dir / "publish.db"
    done: dict[tuple[str, str], str] = {}
    if db.is_file():
        try:
            rows = _query(
                db, "SELECT platform, profile, status FROM publish_log WHERE fact_date = ?", (day,)
            )
        except sqlite3.Error as exc:
            return Step("publish", "TODO", f"publish.db unreadable ({exc})")
        done = {(str(p), str(q)): str(s) for p, q, s in rows}
    open_plans = [
        path
        for path in approved
        if done.get((path.parent.parent.name, _profile(path))) != "succeeded"
    ]
    if not open_plans:
        return Step("publish", "DONE", f"{len(approved)} published")
    review_rows = [k for k, v in done.items() if v == "needs_review"]
    if review_rows:
        return Step(
            "publish", "LEAD", f"{len(review_rows)} uploads need a person to check the platform"
        )
    return Step(
        "publish",
        "LEAD",
        f"{len(open_plans)} approved outputs not published (a dry run first; a real upload "
        "needs dry_run false, the real_publish flag and your --confirm PUBLISH)",
        f"{PY} vienna_daily.publish --plan {open_plans[0]}",
    )


def _profile(plan_path: Path) -> str:
    return plan_path.stem.removeprefix("publish_plan_")


def steps(where: Where, day: str) -> list[Step]:
    fact_step, fact_ok = fact(where, day)
    plan_step, item = plan(where, day)
    proof_step, proof_ready = proof(where, item)  # the proof needs only an approved plan
    render_item = item if fact_ok else None  # render refuses a plan without an approved fact
    render_step, rendered = render(where, day, render_item, proof_ready)
    if rendered and proof_step.state == "LEAD":  # render needs --privacy-proof-reviewed
        proof_step = Step("privacy proof", "DONE", "reviewed (the render confirmed it)")
    review_step, approved = review(where, day, rendered)
    return [
        footage(where),
        fact_step,
        plan_step,
        proof_step,
        render_step,
        review_step,
        publish(where, day, approved),
    ]


def next_step(found: Sequence[Step]) -> Step | None:
    """The first step that is not done (LEAD or TODO); None when all are done."""
    return next((s for s in found if s.state in ("LEAD", "TODO")), None)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.pipeline",
        description="Show where one date stands in the pipeline (read only).",
    )
    parser.add_argument("--date", required=True, help="the publication date, YYYY-MM-DD")
    args = parser.parse_args(argv)
    try:
        day = dt.date.fromisoformat(args.date).isoformat()
        paths = build_paths(load_config(include_secrets=False), create=False)
        where = Where(
            paths.work_dir,
            paths.store_dir,
            paths.output_dir,
            load_render_platforms(),
            tuple(load_render_profiles()),
        )
        found = steps(where, day)
    except (ConfigError, RenderProfileError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Pipeline for {day} (read only; nothing was changed)")
    for step in found:
        for line in step.lines():
            print(line)
    first = next_step(found)
    print("Next: " + (f"{first.name} ({first.state})" if first else "nothing: all done"))
    return 0
