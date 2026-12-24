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
import contextlib
import datetime as dt
import importlib.util
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.migrations import read_only_uri
from vienna_daily.core.paths import build_paths
from vienna_daily.edit.profiles import (
    RenderProfileError,
    load_render_platforms,
    load_render_profiles,
)
from vienna_daily.render.privacy_masks import FOLDER as MASKS
from vienna_daily.render.privacy_masks import mask_key, proof_folder
from vienna_daily.render.privacy_settings import (
    PrivacyConfigError,
    PrivacySettings,
    load_privacy_settings,
)
from vienna_daily.scenes.plan import PlanError, StoredPlan, stored_plans

State = Literal["DONE", "LEAD", "TODO", "WAIT"]
PY = r".venv\Scripts\python.exe -m"
BLUR_OFF = "not needed: the blur is switched off (enabled: false in config/privacy.yaml)"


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
    privacy: PrivacySettings


def _query(db: Path, sql: str, args: Sequence[str] = ()) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(read_only_uri(db), uri=True)
    try:
        return [tuple(row) for row in conn.execute(sql, tuple(args)).fetchall()]
    finally:
        conn.close()


def _json(path: Path) -> dict[str, Any]:
    """The JSON object in `path`; {} when missing, unreadable or not an object."""
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _part(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    return value if isinstance(value, dict) else {}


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
    if not where.privacy.enabled:
        return Step("privacy proof", "DONE", BLUR_OFF), True
    if item is None:
        return Step("privacy proof", "WAIT", "needs an approved shot plan"), False
    folder = proof_folder(where.work_dir, item.path)
    run = f"{PY} vienna_daily.render.proof --plan {item.path.name}"
    key = _cheap_key(mask_key(item.sha256, where.privacy, ffmpeg=""))
    missing = [
        shot.id
        for shot in item.plan.shots
        if _cheap_key(_part(_json(folder / MASKS / f"{shot.id}.json"), "key")) != key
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


def _cheap_key(key: dict[str, Any]) -> dict[str, Any]:
    """A mask key without the ffmpeg build: reading that needs ffmpeg; the render checks it."""
    grid = {k: v for k, v in _part(key, "grid").items() if k != "ffmpeg"}
    return {**key, "grid": grid}


def render(where: Where, day: str, item: StoredPlan | None, proof_ready: bool) -> tuple[Step, bool]:
    if item is None:
        return Step("render", "WAIT", "needs an approved fact, plan and proof"), False
    missing: list[str] = []
    blocked: list[str] = []
    for platform in where.platforms:
        folder = where.output_dir / platform / f"daily_fact_{day}"
        if not folder.exists():
            missing.append(platform)
        elif not all(_rendered(folder / f"{p}.mp4", item.sha256) for p in where.profiles):
            blocked.append(platform)
    if blocked:  # the render is create-only: it refuses an existing folder
        return (
            Step(
                "render",
                "LEAD",
                f"the daily_fact_{day} folder of {', '.join(blocked)} is incomplete or was "
                "rendered from another plan; the render never overwrites it: move it away first",
            ),
            False,
        )
    if not missing:
        count = f"{len(where.platforms) * len(where.profiles)} outputs"
        plain = _unblurred(where, day)
        if plain and where.privacy.enabled:  # rendered before the blur was switched on again
            return (
                Step(
                    "render",
                    "LEAD",
                    f"{', '.join(plain)}: rendered WITHOUT privacy blur, which is on now; move "
                    f"the daily_fact_{day} folder away to render again",
                ),
                False,
            )
        note = f" ({', '.join(plain)}: without privacy blur)" if plain else ""
        return Step("render", "DONE", count + note), True
    if not proof_ready:
        return Step("render", "WAIT", "needs an approved fact, plan and proof"), False
    blur = where.privacy.enabled
    return (
        Step(
            "render",
            "TODO",
            f"{len(missing) * len(where.profiles)} outputs missing ({', '.join(missing)}); "
            + ("only after you reviewed every proof sheet" if blur else "without privacy blur"),
            f"{PY} vienna_daily.render --plan {item.path.name}"
            + (" --privacy-proof-reviewed" if blur else "")
            + _only(where, missing),
        ),
        False,
    )


def _only(where: Where, missing: Sequence[str]) -> str:
    """Render and review refuse a platform that is already done: then name the next one."""
    return f" --platform {missing[0]}" if len(missing) < len(where.platforms) else ""


def _rendered(video: Path, plan_sha256: str) -> bool:
    """The video exists and its manifest names exactly this plan file."""
    manifest = _json(video.with_suffix(".json"))
    return video.is_file() and _part(manifest, "plan").get("sha256") == plan_sha256


def _unblurred(where: Where, day: str) -> list[str]:
    """The rendered outputs whose manifest names no detection models: the blur was off."""
    return [
        f"{platform}/{profile}"
        for platform in where.platforms
        for profile in where.profiles
        if not _part(
            _json(where.output_dir / platform / f"daily_fact_{day}" / f"{profile}.json"), "models"
        )
    ]


def review(where: Where, day: str, rendered: bool) -> tuple[Step, list[Path]]:
    if not rendered:
        return Step("review", "WAIT", "needs every rendered output"), []
    plans: list[Path] = []
    undecided: list[Path] = []
    approved: list[Path] = []
    missing: list[str] = []
    partial: list[str] = []
    for platform in where.platforms:
        folder = where.output_dir / platform / f"daily_fact_{day}"
        here = sum((folder / f"publish_plan_{p}.json").is_file() for p in where.profiles)
        if here == 0:
            missing.append(platform)
        elif here < len(where.profiles):
            partial.append(platform)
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
    if partial:  # the review package is create-only: it refuses existing files
        return (
            Step(
                "review",
                "LEAD",
                f"the review package of {', '.join(partial)} is incomplete; review never "
                "overwrites it: move its files away first",
            ),
            [],
        )
    if missing:
        return (
            Step(
                "review",
                "TODO",
                f"{len(plans)} of {expected} review plans",
                f"{PY} vienna_daily.review --date {day}" + _only(where, missing),
            ),
            [],
        )
    if undecided:
        return (
            Step(
                "review",
                "LEAD",
                f"{len(undecided)} of {expected} outputs waiting for your decision (watch the "
                "video, read caption_<profile>.txt)"
                + (
                    "; privacy blur OFF: faces and plates are visible"
                    if _unblurred(where, day)
                    else ""
                ),
                f"{PY} vienna_daily.review --approve {undecided[0]} --confirm APPROVE",
            ),
            approved,
        )
    return Step(
        "review", "DONE", f"{len(approved)} approved, {expected - len(approved)} rejected"
    ), approved


def _decision(path: Path) -> str:
    value = _json(path).get("decision")
    return value if value in ("approved", "rejected") else ""


def publish(where: Where, day: str, approved: list[Path]) -> Step:
    if not approved:
        return Step("publish", "WAIT", "needs an approved review plan")
    db = where.store_dir / "publish.db"
    done: dict[str, str] = {}  # by duplicate key: video sha256, platform and profile
    if db.is_file():
        try:
            rows = _query(db, "SELECT key, status FROM publish_log WHERE fact_date = ?", (day,))
        except sqlite3.Error as exc:
            return Step("publish", "TODO", f"publish.db unreadable ({exc})")
        done = {str(key): str(state) for key, state in rows}
    check = sum(state == "needs_review" for state in done.values())
    if check:  # also of an earlier video of this date: that upload may exist
        return Step("publish", "LEAD", f"{check} uploads need a person to check the platform")
    open_plans = [p for p in approved if done.get(_publish_key(p)) != "succeeded"]
    if not open_plans:
        return Step("publish", "DONE", f"{len(approved)} published")
    waiting = f"{len(open_plans)} approved outputs not published"
    if importlib.util.find_spec("vienna_daily.publish.__main__") is None:
        return Step("publish", "LEAD", f"{waiting} (there is no publish command yet)")
    return Step(
        "publish",
        "LEAD",
        f"{waiting} (a dry run first; a real upload "
        "needs dry_run false, the real_publish flag and your --confirm PUBLISH)",
        f"{PY} vienna_daily.publish --plan {open_plans[0]}",
    )


def _publish_key(plan_path: Path) -> str:
    return str(_part(_json(plan_path), "result").get("key", ""))


def steps(where: Where, day: str) -> list[Step]:
    fact_step, fact_ok = fact(where, day)
    plan_step, item = plan(where, day)
    proof_step, proof_ready = proof(where, item)  # the proof needs only an approved plan
    render_item = item if fact_ok else None  # render refuses a plan without an approved fact
    render_step, rendered = render(where, day, render_item, proof_ready)
    if rendered and not _unblurred(where, day):  # a blurred render needs --privacy-proof-reviewed
        proof_step = Step("privacy proof", "DONE", "reviewed (the render confirmed it)")
    review_step, approved = review(where, day, rendered)
    publish_step = publish(where, day, approved)
    if review_step.state == "DONE" and not approved:
        publish_step = Step("publish", "LEAD", "every output was rejected: nothing to publish")
    return [
        footage(where),
        fact_step,
        plan_step,
        proof_step,
        render_step,
        review_step,
        publish_step,
    ]


def next_step(found: Sequence[Step]) -> Step | None:
    """The first step to act on (LEAD or TODO), else one that waits; None when all are done."""
    waiting = next((s for s in found if s.state == "WAIT"), None)
    return next((s for s in found if s.state in ("LEAD", "TODO")), waiting)


def _utf8_stdout() -> None:
    """A topic or path must not crash a pipe or file with a legacy code page."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            reconfigure(encoding="utf-8", errors="replace")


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
            load_privacy_settings(),
        )
        found = steps(where, day)
    except (ConfigError, RenderProfileError, PrivacyConfigError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _utf8_stdout()
    print(f"Pipeline for {day} (read only; nothing was changed)")
    for step in found:
        for line in step.lines():
            print(line)
    first = next_step(found)
    print("Next: " + (f"{first.name} ({first.state})" if first else "nothing: all done"))
    return 0
