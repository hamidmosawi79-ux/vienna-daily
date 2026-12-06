"""Stage 6d: choose the shots of one publication date and write the shot plan.

Selection is deterministic (no randomness; ties go to the clip path, then the time):

1. Every candidate of every clip (6b) is framed (6c). Excluded candidates (a close-up face,
   or no 16:9 window without upscaling) and candidates that overlap a shot of an APPROVED
   plan within `look_back_days` of the date (before or after it) are dropped.
2. Greedy by total score for the horizontal profile: a shot is taken unless it overlaps, or
   comes closer than `variety.min_gap_seconds` to, a shot already taken from the same clip,
   or would make the variety rule impossible to keep (see `feasible`), or would pass the
   profile's max_seconds. Picking stops at the middle of min_seconds..max_seconds. Fewer than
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
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import secrets
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from vienna_daily.contracts.base import ContractError, validate
from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.contracts.render import RenderProfile
from vienna_daily.contracts.scenes import (
    PlanClip,
    ProfilePick,
    Shot,
    ShotPlan,
    ShotPlanDecision,
    ShotScores,
)
from vienna_daily.scenes.analysis import Candidate, ClipMeasures, candidates
from vienna_daily.scenes.framing import Framing, frame, upright_size
from vienna_daily.scenes.settings import NO_RULE, ScenesSettings

PLAN_FILE = re.compile(r"^shot-plan-(\d{4}-\d{2}-\d{2})-(\d{2})\.json$")
ONLY_16X9 = "16:9 only: 9:16 would need more than {limit}x upscaling"
NO_SHOTS = "no usable shots"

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

    @property
    def approved(self) -> bool:
        return self.decision is not None and self.decision.decision == "approved"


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


def choose(
    options: Sequence[Option],
    min_seconds: float,
    max_seconds: float,
    settings: ScenesSettings,
    what: str,
) -> list[Option]:
    """Greedy by score (see the module docstring, step 2)."""
    target = (min_seconds + max_seconds) / 2
    picked: list[Option] = []
    counts: dict[str, int] = {}
    total = 0.0
    for option in sorted(options, key=lambda o: (-o.score, o.clip, o.span)):
        if total >= target:
            break
        if total + option.seconds > max_seconds:
            continue
        gap = settings.variety.min_gap_seconds
        if any(p.clip == option.clip and overlaps(p.span, option.span, gap) for p in picked):
            continue
        after = {**counts, option.clip: counts.get(option.clip, 0) + 1}
        if not feasible(after, settings.variety.max_same_clip_in_a_row):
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
) -> ShotPlan:
    """The plan for `date` (see the module docstring). `used`: per clip path, the spans of
    approved plans in the look-back."""
    (wide_name, wide), (tall_name, tall) = _orientations(profiles)
    limit = settings.crop.max_upscale_9x16
    options: list[Option] = []
    usable_spans: dict[str, list[Span]] = {}
    notes: dict[str, list[str]] = {}
    for clip in sorted(clips, key=lambda c: c.path):
        if clip.info is None:
            raise PlanError(f"{clip.name} has no media info")
        usable = settings.usable_area_for(clip.path)
        notes[clip.path] = [NO_RULE] if usable.rule is None else []
        framed = []
        for candidate in candidates(measures_for(clip), settings.analysis):
            framing = frame(
                candidate,
                clip.info,
                usable,
                settings.faces,
                limit,
                (wide.width, wide.height),
                (tall.width, tall.height),
            )
            if not framing.excluded:
                framed.append(
                    Option(
                        candidate, framing, candidate.total(settings.scoring, framing.face_penalty)
                    )
                )
        usable_spans[clip.path] = [o.span for o in framed]
        if not framed:
            notes[clip.path].append(NO_SHOTS)
        elif all(o.framing.crop_9x16 is None for o in framed):
            notes[clip.path].append(ONLY_16X9.format(limit=limit))
        history = used.get(clip.path, ())
        options += [o for o in framed if not any(overlaps(o.span, h) for h in history)]

    in_a_row = settings.variety.max_same_clip_in_a_row
    long = arrange(
        choose(options, wide.min_seconds, wide.max_seconds, settings, wide_name), in_a_row
    )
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
        taken = [*used.get(clip.path, ()), *(o.span for o in long if o.clip == clip.path)]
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
            )
        )

    long_seconds = round(sum(o.seconds for o in long), 3)
    left = sum(c.unused_seconds for c in plan_clips) / long_seconds
    warnings = []
    if left < settings.warn_below_plans:
        warnings.append(
            f"unused footage left: {left:.1f} plans (below {settings.warn_below_plans})"
        )
    return ShotPlan(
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
    return found


def used_spans(
    stored: Iterable[StoredPlan], date: dt.date, look_back_days: int
) -> dict[str, list[Span]]:
    """Per clip path, the shots of approved plans dated within `look_back_days` of `date`."""
    used: dict[str, list[Span]] = {}
    for item in stored:
        if not item.approved:
            continue
        if abs((dt.date.fromisoformat(item.plan.date) - date).days) > look_back_days:
            continue
        for shot in item.plan.shots:
            used.setdefault(shot.clip, []).append((shot.start, shot.end))
    return used


def next_plan_path(folder: Path, stored: Iterable[StoredPlan], date: dt.date) -> Path:
    """The file for a new plan of `date`; refused while one is approved or undecided."""
    same = [s for s in stored if s.plan.date == date.isoformat()]
    for item in same:
        if item.decision is None:
            raise PlanError(f"{item.path.name} is not decided yet: approve or reject it first")
        if item.approved:
            raise PlanError(f"{item.path.name} is already approved for {date.isoformat()}")
    numbers = [int(m.group(2)) for s in same if (m := PLAN_FILE.match(s.path.name))]
    return folder / f"shot-plan-{date.isoformat()}-{max(numbers, default=0) + 1:02d}.json"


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
