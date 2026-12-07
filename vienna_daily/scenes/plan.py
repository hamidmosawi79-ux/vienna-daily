"""Stage 6d: choose the shots of one publication date and write the shot plan.

Selection is deterministic (no randomness; ties go to the clip path, then the time):

1. Every candidate of every clip (6b) is framed (6c). Excluded candidates (a close-up face,
   or no 16:9 window without upscaling) and candidates that overlap a shot of an APPROVED
   plan within `look_back_days` of the date (before or after it; matched by the clip's
   fingerprint) are dropped. Drafts never block each other: the no-reuse rule is enforced
   when a plan is APPROVED (`decide` re-checks every shot against every approved plan in
   the look-back, both directions, and refuses on overlap: the draft is made again).
2. Greedy by total score for the horizontal profile: a shot is taken unless it overlaps, or
   comes closer than `variety.min_gap_seconds` to, a shot already taken from the same clip,
   or would pass the clip's cap (`clip_cap`: variety.max_clip_share of the shots), or would
   make the variety rule impossible to keep (see `feasible`), or would pass the profile's
   max_seconds. Picking stops at the middle of min_seconds..max_seconds. Fewer than
   min_seconds: no plan (PlanError).
3. The vertical profile takes, the same way, the best of those shots that have a 9:16 window.
4. Each profile's shots are put in order so that at most `variety.max_same_clip_in_a_row`
   come from one clip in a row (`arrange`).

Unused footage: per clip, the seconds of usable candidate windows that no approved plan in
the look-back and not this plan uses. The plan warns when all clips together hold fewer
than `warn_below_plans` more plans of the length this one uses.

Storage (data/store/shot_plans, create-only, never changed): `shot-plan-<date>-<nn>.json`;
the decision (6e) is `shot-plan-<date>-<nn>.decision.json` and names the plan's SHA-256. A
new plan for a date is refused while one for it is approved or still undecided; after a
rejection the next one gets the next number.

Supersede (the lead's decision, 2026-12-07): an approved plan is replaced only explicitly
(`scenes --date D --supersede PLAN --reason ...`). The new plan is made as if PLAN had never
been approved and written as an undecided draft, with a create-only record
`<PLAN stem>.superseded-by-<nn>.json` (ShotPlanSupersede: both SHA-256s, date, reason). PLAN
keeps counting until the new plan is approved through the normal `--approve`; from then on
it is superseded (readable, never changed, no longer approved). A rejected replacement
leaves PLAN approved.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from vienna_daily.contracts.base import ContractError, validate
from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.render import RenderProfile
from vienna_daily.contracts.scenes import (
    PlanClip,
    ProfilePick,
    Shot,
    ShotPlan,
    ShotPlanDecision,
    ShotPlanSupersede,
    ShotScores,
)
from vienna_daily.scenes.analysis import Candidate, ClipMeasures, candidates, look_distance
from vienna_daily.scenes.daylight import TimeOfDay, time_of_day
from vienna_daily.scenes.framing import EXCLUDED_PERSON, Framing, frame, upright_size
from vienna_daily.scenes.settings import NO_RULE, ScenesSettings

PLAN_FILE = re.compile(r"^shot-plan-(\d{4}-\d{2}-\d{2})-(\d{2})\.json$")
ONLY_16X9 = "16:9 only: 9:16 would need more than {limit}x upscaling"
NO_SHOTS = "no usable shots"
OTHER_TIME = "{tag} clip: not used in a {plan} plan"
EXPOSURE_NOTE = "exposure: {n} of {of} excluded"
SUN_NOTE = "sun: {n} of {of} excluded"
PEOPLE_NOTE = "people close to the camera: {n} of {of} excluded, {p} penalised"
REJECT_NOTE = "lead rejected {ranges}: {n} of {of} excluded"
SIMILAR_NOTE = "near-duplicate: {n} skipped"

Span = tuple[float, float]


class PlanError(Exception):
    """No plan can be made (not enough footage, a plan already exists, a bad file...)."""


@dataclass(frozen=True)
class Option:
    """A framed candidate that may be used."""

    candidate: Candidate
    framing: Framing
    score: float

    @property
    def clip(self) -> str:
        return self.candidate.clip

    @property
    def span(self) -> Span:
        return self.candidate.start, self.candidate.end

    @property
    def seconds(self) -> float:
        return self.candidate.end - self.candidate.start


@dataclass(frozen=True)
class Rejected:
    """A time range of a clip the lead rejected (scenes/rejects.py)."""

    start: float
    end: float
    reason: str


def describe(rejected: Iterable[Rejected]) -> list[str]:
    return [f"{r.start:g}-{r.end:g} s ({r.reason})" for r in rejected]


@dataclass(frozen=True)
class Meta:
    """What the plan records about how it was made."""

    created_at: str
    code: str
    config_sha256: str
    versions: dict[str, str]


@dataclass(frozen=True)
class StoredPlan:
    path: Path
    plan: ShotPlan
    sha256: str
    decision: ShotPlanDecision | None  # only a decision naming this file's SHA-256
    # supersede records naming this plan (pending or in force)
    supersedes: tuple[ShotPlanSupersede, ...] = ()
    superseded_by: str | None = None  # the APPROVED plan that replaced this one

    @property
    def was_approved(self) -> bool:
        """Approved by the lead, superseded or not (e.g. its windows for the check set)."""
        return self.decision is not None and self.decision.decision == "approved"

    @property
    def approved(self) -> bool:
        """Approved and not superseded: the plan counts (history, render)."""
        return self.was_approved and self.superseded_by is None

    @property
    def replaced_by(self) -> set[str]:
        """The plans that replace this one once approved (pending or in force)."""
        return {s.by for s in self.supersedes}


# ------------------------------------------------------------------------------- selection


def overlaps(a: Span, b: Span, gap: float = 0.0) -> bool:
    """True when the spans overlap or are closer than `gap` seconds."""
    return a[0] < b[1] + gap and b[0] < a[1] + gap


def feasible(counts: Mapping[str, int], in_a_row: int) -> bool:
    """Can shots with these counts per clip be ordered with at most `in_a_row` from one clip
    in a row? Yes exactly when the largest count fits between the others."""
    if not counts:
        return True
    largest = max(counts.values())
    return largest <= in_a_row * (sum(counts.values()) - largest + 1)


def clip_cap(min_seconds: float, max_seconds: float, settings: ScenesSettings) -> int:
    """The most shots one clip may give a profile: max_clip_share of the shots a plan of
    full-length windows has at the picking target (at least 1)."""
    shots = (min_seconds + max_seconds) / 2 / settings.analysis.window_seconds
    return max(1, math.floor(settings.variety.max_clip_share * shots + 1e-9))


def similar(a: Option, b: Option, min_distance: float) -> bool:
    """Do the two look nearly the same (the closest pair of their look hashes)?"""
    if min_distance <= 0 or not a.candidate.looks or not b.candidate.looks:
        return False
    closest = min(look_distance(x, y) for x in a.candidate.looks for y in b.candidate.looks)
    return closest < min_distance


def choose(
    options: Sequence[Option],
    min_seconds: float,
    max_seconds: float,
    settings: ScenesSettings,
    what: str,
    skipped: list[Option] | None = None,
) -> list[Option]:
    """Greedy by score (see the module docstring, step 2). An option that passes every
    other rule but looks nearly the same as one already picked is left out (into
    `skipped`, if given)."""
    target = (min_seconds + max_seconds) / 2
    picked: list[Option] = []
    counts: dict[str, int] = {}
    total = 0.0
    cap = clip_cap(min_seconds, max_seconds, settings)
    for option in sorted(options, key=lambda o: (-o.score, o.clip, o.span)):
        if total >= target:
            break
        if total + option.seconds > max_seconds:
            continue
        gap = settings.variety.min_gap_seconds
        if any(p.clip == option.clip and overlaps(p.span, option.span, gap) for p in picked):
            continue
        if counts.get(option.clip, 0) >= cap:
            continue
        after = {**counts, option.clip: counts.get(option.clip, 0) + 1}
        if not feasible(after, settings.variety.max_same_clip_in_a_row):
            continue
        if any(similar(option, p, settings.similar.min_look_distance) for p in picked):
            if skipped is not None:
                skipped.append(option)
            continue
        picked.append(option)
        counts = after
        total += option.seconds
    if total < min_seconds:
        raise PlanError(
            f"{what}: only {total:.0f} s of usable footage could be chosen "
            f"(needs {min_seconds:.0f} s; more clips, or other clips, are needed)"
        )
    return picked


def arrange(picked: Sequence[Option], in_a_row: int) -> list[Option]:
    """Order the shots: each clip's shots by time; the next shot comes from the clip with the
    most shots left that may come next (ties: clip path)."""
    left: dict[str, list[Option]] = {}
    for option in sorted(picked, key=lambda o: (o.clip, o.span)):
        left.setdefault(option.clip, []).append(option)
    ordered: list[Option] = []
    run_clip, run = "", 0
    while left:
        allowed = [c for c in left if not (c == run_clip and run >= in_a_row)]
        if not allowed:
            raise PlanError(f"the shots cannot be ordered with at most {in_a_row} in a row")
        clip = min(allowed, key=lambda c: (-len(left[c]), c))
        ordered.append(left[clip].pop(0))
        if not left[clip]:
            del left[clip]
        run = run + 1 if clip == run_clip else 1
        run_clip = clip
    return ordered


def _union(spans: Iterable[Span]) -> list[Span]:
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def unused_seconds(usable: Iterable[Span], used: Iterable[Span]) -> float:
    """Seconds of `usable` that no span in `used` covers."""
    taken = _union(used)
    total = 0.0
    for start, end in _union(usable):
        covered = sum(max(0.0, min(end, b) - max(start, a)) for a, b in taken)
        total += end - start - covered
    return round(total, 3)


# ---------------------------------------------------------------------------------- the plan


def _orientations(
    profiles: Mapping[str, RenderProfile],
) -> tuple[tuple[str, RenderProfile], tuple[str, RenderProfile]]:
    wide = [(n, p) for n, p in profiles.items() if p.width >= p.height]
    tall = [(n, p) for n, p in profiles.items() if p.height > p.width]
    if len(wide) != 1 or len(tall) != 1:
        raise PlanError("a plan needs exactly one horizontal and one vertical render profile")
    return wide[0], tall[0]


def build_plan(
    date: dt.date,
    clips: Sequence[ClipRecord],
    measures_for: Callable[[ClipRecord], ClipMeasures],
    settings: ScenesSettings,
    profiles: Mapping[str, RenderProfile],
    used: Mapping[str, Sequence[Span]],
    meta: Meta,
    rejected: Mapping[str, Sequence[Rejected]] | None = None,
) -> ShotPlan:
    """The plan for `date` (see the module docstring). `used`: per clip FINGERPRINT (so a
    renamed or moved file keeps its history), the spans of approved plans in the look-back."""
    (wide_name, wide), (tall_name, tall) = _orientations(profiles)
    limit = settings.crop.max_upscale_9x16
    options: list[Option] = []
    usable_spans: dict[str, list[Span]] = {}
    notes: dict[str, list[str]] = {}
    tags: dict[str, TimeOfDay] = {}
    wanted = settings.daylight.plan
    for clip in sorted(clips, key=lambda c: c.path):
        if clip.info is None:
            raise PlanError(f"{clip.name} has no media info")
        usable = settings.usable_area_for(clip.path)
        notes[clip.path] = [NO_RULE] if usable.rule is None else []
        tags[clip.path] = time_of_day(clip, settings.daylight)
        if tags[clip.path] != wanted:  # one plan never mixes day and night: not analysed
            notes[clip.path].append(OTHER_TIME.format(tag=tags[clip.path], plan=wanted))
            usable_spans[clip.path] = []
            continue
        framed = []
        close_out = close_pen = 0
        found = candidates(measures_for(clip), settings.analysis, settings.exposure)
        exposed = sum(c.overexposed for c in found)
        if exposed:
            notes[clip.path].append(EXPOSURE_NOTE.format(n=exposed, of=len(found)))
        sunny = sum(c.sun_share > settings.sun.exclude_share for c in found if not c.overexposed)
        if sunny:
            notes[clip.path].append(SUN_NOTE.format(n=sunny, of=len(found)))
        for candidate in found:
            if candidate.overexposed or candidate.sun_share > settings.sun.exclude_share:
                continue
            framing = frame(
                candidate,
                clip.info,
                usable,
                settings.faces,
                settings.crop,
                (wide.width, wide.height),
                (tall.width, tall.height),
                settings.people,
            )
            if framing.excluded == EXCLUDED_PERSON:
                close_out += 1
            elif framing.person_penalty > 0:
                close_pen += 1
            if not framing.excluded:
                framed.append(
                    Option(
                        candidate,
                        framing,
                        candidate.total(
                            settings.scoring, framing.face_penalty, framing.person_penalty
                        ),
                    )
                )
        if close_out or close_pen:
            notes[clip.path].append(PEOPLE_NOTE.format(n=close_out, of=len(found), p=close_pen))
        refused = (rejected or {}).get(clip.fingerprint, ())
        if refused:  # before the unused seconds: rejected footage is not footage left
            hit = [o for o in framed if any(overlaps(o.span, (r.start, r.end)) for r in refused)]
            ranges = ", ".join(describe(refused))
            notes[clip.path].append(REJECT_NOTE.format(ranges=ranges, n=len(hit), of=len(found)))
            framed = [o for o in framed if o not in hit]
        usable_spans[clip.path] = [o.span for o in framed]
        if not framed:
            notes[clip.path].append(NO_SHOTS)
        elif all(o.framing.crop_9x16 is None for o in framed):
            notes[clip.path].append(ONLY_16X9.format(limit=limit))
        history = used.get(clip.fingerprint, ())
        options += [o for o in framed if not any(overlaps(o.span, h) for h in history)]

    if clips and wanted not in tags.values():
        counted = ", ".join(
            f"{t}: {list(tags.values()).count(t)}" for t in sorted(set(tags.values()))
        )
        raise PlanError(f"no {wanted} clips to plan from ({counted}; daylight.plan in scenes.yaml)")
    in_a_row = settings.variety.max_same_clip_in_a_row
    alike: list[Option] = []
    long = arrange(
        choose(options, wide.min_seconds, wide.max_seconds, settings, wide_name, alike), in_a_row
    )
    for path, n in sorted(Counter(o.clip for o in alike).items()):
        notes[path].append(SIMILAR_NOTE.format(n=n))
    vertical_options = [o for o in long if o.framing.crop_9x16 is not None]
    short = arrange(
        choose(vertical_options, tall.min_seconds, tall.max_seconds, settings, tall_name),
        in_a_row,
    )

    ids = {id(option): f"s{n:03d}" for n, option in enumerate(long, start=1)}
    in_short = {id(o) for o in short}
    shots = []
    for option in long:
        c, f = option.candidate, option.framing
        assert f.crop_16x9 is not None  # only excluded framings have none
        shots.append(
            Shot(
                id=ids[id(option)],
                clip=c.clip,
                start=c.start,
                end=c.end,
                scores=ShotScores(
                    sharpness=c.sharpness_score,
                    brightness=c.brightness_score,
                    motion=c.motion_score,
                    face_penalty=f.face_penalty,
                    exposure=c.exposure_score,
                    total=option.score,
                ),
                face_closeup=f.face_closeup,
                crop_16x9=f.crop_16x9,
                crop_9x16=f.crop_9x16,
                audio_lufs=c.audio_lufs,
                profiles=(wide_name, tall_name) if id(option) in in_short else (wide_name,),
            )
        )

    plan_clips = []
    for clip in sorted(clips, key=lambda c: c.path):
        assert clip.info is not None  # checked above
        width, height = upright_size(clip.info)
        taken = [*used.get(clip.fingerprint, ()), *(o.span for o in long if o.clip == clip.path)]
        plan_clips.append(
            PlanClip(
                path=clip.path,
                fingerprint=clip.fingerprint,
                info=clip.info,
                upright_width=width,
                upright_height=height,
                usable_area=settings.usable_area_for(clip.path),
                unused_seconds=unused_seconds(usable_spans[clip.path], taken),
                notes=tuple(notes[clip.path]),
                time_of_day=tags[clip.path],
            )
        )

    long_seconds = round(sum(o.seconds for o in long), 3)
    left = sum(c.unused_seconds for c in plan_clips) / long_seconds
    warnings = []
    if left < settings.warn_below_plans:
        warnings.append(
            f"unused footage left: {left:.1f} plans (below {settings.warn_below_plans})"
        )
    return _plan(
        date=date.isoformat(),
        created_at=meta.created_at,
        code=meta.code,
        config_sha256=meta.config_sha256,
        versions=meta.versions,
        clips=tuple(plan_clips),
        shots=tuple(shots),
        profiles={
            wide_name: ProfilePick(
                width=wide.width,
                height=wide.height,
                shots=tuple(ids[id(o)] for o in long),
                seconds=long_seconds,
            ),
            tall_name: ProfilePick(
                width=tall.width,
                height=tall.height,
                shots=tuple(ids[id(o)] for o in short),
                seconds=round(sum(o.seconds for o in short), 3),
            ),
        },
        warnings=tuple(warnings),
        time_of_day=wanted,
    )


# ---------------------------------------------------------------------------------- storage


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision_path(plan_path: Path) -> Path:
    return plan_path.with_name(plan_path.name.removesuffix(".json") + ".decision.json")


def stored_plans(folder: Path) -> list[StoredPlan]:
    """Every plan in the folder, with its decision when that names exactly this file."""
    found = []
    for path in sorted(folder.glob("shot-plan-*.json")) if folder.is_dir() else []:
        match = PLAN_FILE.match(path.name)
        if match is None:
            continue  # a decision file, or something else
        data = path.read_bytes()
        try:
            plan = validate(ShotPlan, json.loads(data), path.name)
        except (ContractError, ValueError) as exc:
            raise PlanError(f"{path.name} is not a valid shot plan: {exc}") from None
        if plan.date != match.group(1):
            raise PlanError(f"{path.name} holds the plan of {plan.date}")
        digest = hashlib.sha256(data).hexdigest()
        decision = None
        decided = decision_path(path)
        if decided.is_file():
            try:
                decision = validate(
                    ShotPlanDecision, json.loads(decided.read_bytes()), decided.name
                )
            except (ContractError, ValueError) as exc:
                raise PlanError(f"{decided.name} is not a valid decision: {exc}") from None
            if decision.plan_sha256 != digest or decision.date != plan.date:
                raise PlanError(f"{decided.name} does not belong to {path.name} as it is now")
        found.append(StoredPlan(path, plan, digest, decision))
    return _with_supersedes(folder, found)


SUPERSEDE_FILE = re.compile(r"^(shot-plan-\d{4}-\d{2}-\d{2}-\d{2})\.superseded-by-(\d{2})\.json$")


def supersede_path(plan_path: Path, by: Path) -> Path:
    number = by.name.removesuffix(".json")[-2:]
    return plan_path.with_name(
        f"{plan_path.name.removesuffix('.json')}.superseded-by-{number}.json"
    )


def _with_supersedes(folder: Path, plans: list[StoredPlan]) -> list[StoredPlan]:
    """`plans` with their supersede records; each record must name both files as they are."""
    by_name = {p.path.name: p for p in plans}
    records: dict[str, list[ShotPlanSupersede]] = {}
    for path in sorted(folder.glob("shot-plan-*.superseded-by-*.json")):
        if SUPERSEDE_FILE.match(path.name) is None:
            continue
        try:
            record = validate(ShotPlanSupersede, json.loads(path.read_bytes()), path.name)
        except (ContractError, ValueError) as exc:
            raise PlanError(f"{path.name} is not a valid supersede record: {exc}") from None
        old, new = by_name.get(record.plan), by_name.get(record.by)
        if (
            old is None
            or new is None
            or path != supersede_path(old.path, new.path)
            or record.plan_sha256 != old.sha256
            or record.by_sha256 != new.sha256
            or not record.date == old.plan.date == new.plan.date
            or not old.was_approved
            or new.path.name <= old.path.name  # the replacement is a later number
        ):
            raise PlanError(f"{path.name} does not belong to the plans as they are now")
        records.setdefault(record.plan, []).append(record)
    result = []
    for item in plans:
        mine = tuple(records.get(item.path.name, ()))
        done = next((r.by for r in mine if by_name[r.by].was_approved), None)
        result.append(dataclasses.replace(item, supersedes=mine, superseded_by=done))
    return result


def _plan(**fields: Any) -> ShotPlan:
    try:
        return ShotPlan(**fields)
    except ValidationError as exc:
        raise PlanError(f"the plan breaks its contract: {exc}") from None


def _in_window(item: StoredPlan, date: dt.date, look_back_days: int) -> bool:
    return abs((dt.date.fromisoformat(item.plan.date) - date).days) <= look_back_days


def _fingerprints(plan: ShotPlan) -> dict[str, str]:
    return {clip.path: clip.fingerprint for clip in plan.clips}


def used_spans(
    stored: Iterable[StoredPlan], date: dt.date, look_back_days: int
) -> dict[str, list[Span]]:
    """Per clip fingerprint, the shots of APPROVED plans dated within `look_back_days` of
    `date`, before or after it. Drafts never count (they never block each other)."""
    used: dict[str, list[Span]] = {}
    for item in stored:
        if not item.approved or not _in_window(item, date, look_back_days):
            continue
        prints = _fingerprints(item.plan)
        for shot in item.plan.shots:
            used.setdefault(prints[shot.clip], []).append((shot.start, shot.end))
    return used


def conflicts(plan: ShotPlan, stored: Iterable[StoredPlan], look_back_days: int) -> list[str]:
    """Every shot of `plan` that overlaps a shot of an APPROVED plan dated within
    `look_back_days` of it (before or after), as readable lines."""
    found = []
    prints = _fingerprints(plan)
    for item in stored:
        if not item.approved or not _in_window(
            item, dt.date.fromisoformat(plan.date), look_back_days
        ):
            continue
        theirs = _fingerprints(item.plan)
        for shot in plan.shots:
            for other in item.plan.shots:
                if theirs[other.clip] == prints[shot.clip] and overlaps(
                    (shot.start, shot.end), (other.start, other.end)
                ):
                    found.append(
                        f"{shot.id} ({Path(shot.clip).name} {shot.start:g}-{shot.end:g} s) "
                        f"overlaps {other.id} of {item.path.name} (date {item.plan.date})"
                    )
    return found


def decide(
    path: Path,
    decision: Literal["approved", "rejected"],
    look_back_days: int,
    decided_at: str,
    note: str = "",
    rejected: Mapping[str, Sequence[Rejected]] | None = None,
) -> Path:
    """Write the decision on the plan at `path` (create-only, naming the plan's SHA-256 as it
    is now). Approving re-checks every shot against all approved plans in the look-back,
    both directions in time, and refuses on any overlap: the draft must be made again. It
    also refuses a plan with a shot in a range the lead rejected (`rejected`, per clip
    fingerprint) after the draft was made."""
    stored = stored_plans(path.parent)
    mine = next((s for s in stored if s.path == path), None)
    if mine is None:
        raise PlanError(f"{path} is not a shot plan in {path.parent}")
    if mine.decision is not None:
        raise PlanError(f"{path.name} is already {mine.decision.decision}")
    if decision == "approved":
        # the plans this one supersedes stop counting with this approval
        replaced = [s for s in stored if path.name in s.replaced_by]
        stored = [s for s in stored if s not in replaced]
        same_day = [s for s in stored if s.approved and s.plan.date == mine.plan.date]
        if same_day:
            raise PlanError(f"{same_day[0].path.name} is already approved for {mine.plan.date}")
        found = conflicts(mine.plan, stored, look_back_days)
        prints = _fingerprints(mine.plan)
        found += [
            f"{shot.id} {Path(shot.clip).name} {shot.start:g}-{shot.end:g} s: lead rejected "
            f"{r.start:g}-{r.end:g} s ({r.reason})"
            for shot in mine.plan.shots
            for r in (rejected or {}).get(prints[shot.clip], ())
            if overlaps((shot.start, shot.end), (r.start, r.end))
        ]
        if found:
            raise PlanError(
                f"{path.name} reuses shots of approved plans or rejected ranges "
                "(make the plan again):\n  " + "\n  ".join(found)
            )
    record = ShotPlanDecision(
        date=mine.plan.date,
        plan_sha256=mine.sha256,
        decision=decision,
        decided_at=decided_at,
        note=note,
    )
    target = decision_path(path)
    write_create_only(
        target, json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    )
    return target


def next_plan_path(
    folder: Path,
    stored: Iterable[StoredPlan],
    date: dt.date,
    supersede: StoredPlan | None = None,
) -> Path:
    """The file for a new plan of `date`; refused while one is approved (unless it is the
    plan being superseded, explicitly) or undecided."""
    same = [s for s in stored if s.plan.date == date.isoformat()]
    current = {s.path: s for s in same}
    replaced = None if supersede is None else current.get(supersede.path)
    if supersede is not None and (replaced is None or not replaced.approved):
        raise PlanError(
            f"{supersede.path.name} is not the approved plan of {date.isoformat()}: "
            "only an approved plan of the same date is superseded"
        )
    for item in same:
        if item.decision is None:
            hint = (
                " (a replacement without its supersede record: reject it, then run"
                " --supersede again)"
                if any(s.approved for s in same)
                and not any(item.path.name in s.replaced_by for s in same)
                else ""
            )
            raise PlanError(
                f"{item.path.name} is not decided yet: approve or reject it first{hint}"
            )
        if item.approved and item is not replaced:
            raise PlanError(f"{item.path.name} is already approved for {date.isoformat()}")
    numbers = [int(m.group(2)) for s in same if (m := PLAN_FILE.match(s.path.name))]
    return folder / f"shot-plan-{date.isoformat()}-{max(numbers, default=0) + 1:02d}.json"


def write_supersede(old: StoredPlan, new_path: Path, created_at: str, reason: str) -> Path:
    """The create-only record that the plan at `new_path` (just written) replaces `old` once
    it is approved."""
    if not reason.strip():
        raise PlanError("a supersede needs a reason")
    record = ShotPlanSupersede(
        date=old.plan.date,
        plan=old.path.name,
        plan_sha256=old.sha256,
        by=new_path.name,
        by_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),
        created_at=created_at,
        reason=reason.strip(),
    )
    target = supersede_path(old.path, new_path)
    write_create_only(
        target, json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    )
    return target


def write_plan(path: Path, plan: ShotPlan) -> None:
    """Write `plan` create-only, after reading the text back through the strict contract
    check (a file every later run must read is never written unreadable)."""
    text = plan_text(plan)
    try:
        validate(ShotPlan, json.loads(text), path.name)
    except ContractError as exc:
        raise PlanError(f"the plan would not read back: {exc}") from None
    write_create_only(path, text)


def write_create_only(path: Path, text: str) -> None:
    """Write `path` only if nothing is there (a hard link of a finished temp file: readers
    never see half a plan, and an existing file is never replaced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with temp.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            raise PlanError(f"{path.name} already exists; it is never replaced") from None
    finally:
        temp.unlink(missing_ok=True)


def plan_text(plan: ShotPlan) -> str:
    return json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
