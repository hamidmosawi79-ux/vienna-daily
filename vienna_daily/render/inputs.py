"""What a render may start from, checked before any work (Stage 7a):

- the shot plan must be APPROVED (its decision names the plan file's SHA-256 as it is now);
- the Daily Fact of the plan's date must be APPROVED and unchanged since its approval
  (content.store.FactStore.approved; drafts are never rendered);
- every source clip the plan uses must be in the footage folder (config/ingest.yaml), which
  must be reachable (an external drive may be unplugged), and unchanged since the plan was
  made (its fingerprint). Sources are only ever read; proxies are never rendered.

Each check fails with RenderInputError and a plain message; nothing is written.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from vienna_daily.content.daily_fact import overlay_spec_of
from vienna_daily.content.store import FactStore, StoreError
from vienna_daily.contracts import ContractError, FileRef, ShotPlan
from vienna_daily.contracts.fact import fact_file_path
from vienna_daily.ingest.index import fingerprint
from vienna_daily.overlay import OverlaySpec
from vienna_daily.scenes.plan import PlanError, StoredPlan, stored_plans


class RenderInputError(Exception):
    """A render cannot start: an input is missing, unapproved or changed."""


@dataclass(frozen=True)
class ApprovedFact:
    spec: OverlaySpec  # the text to show
    file: FileRef  # the approved fact file, for the manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_plan(folder: Path, name: str) -> StoredPlan:
    """The plan file `name` of `folder` (a path is reduced to its name), only if approved."""
    wanted = Path(name).name
    try:
        found = next((s for s in stored_plans(folder) if s.path.name == wanted), None)
    except PlanError as exc:
        raise RenderInputError(str(exc)) from None
    if found is None:
        raise RenderInputError(f"no shot plan {wanted} in {folder}")
    if found.superseded_by is not None:
        raise RenderInputError(f"{wanted} is superseded by {found.superseded_by}: render that")
    if not found.approved:
        state = found.decision.decision if found.decision else "not decided"
        raise RenderInputError(f"{wanted} is {state}: only an APPROVED shot plan is rendered")
    return found


def plan_ref(item: StoredPlan) -> FileRef:
    return FileRef(role="shot_plan", path=str(item.path), size=item.path.stat().st_size,
                   sha256=item.sha256)  # fmt: skip


def approved_fact(plan: ShotPlan, store: FactStore, content_dir: Path) -> ApprovedFact:
    """The approved fact of the plan's date and its file; refuses a draft, a rejected or a
    changed fact. The file is hashed before and after the approval check: the manifest's hash
    is the one that was checked."""
    day = plan.date
    path = fact_file_path(content_dir, day)
    before = _sha256(path) if path.is_file() else ""
    try:
        fact = store.approved(day, content_dir)
    except (StoreError, ContractError) as exc:
        raise RenderInputError(f"the Daily Fact of {day} cannot be used: {exc}") from None
    if fact is None:
        raise RenderInputError(
            f"no APPROVED Daily Fact for {day}: make and approve one first (menu: Daily fact)"
        )
    after = _sha256(path)
    if after != before:
        raise RenderInputError(f"the fact file of {day} changed during the check: try again")
    ref = FileRef(role="fact", path=str(path), size=path.stat().st_size, sha256=after)
    return ApprovedFact(overlay_spec_of(fact), ref)


def check_sources(plan: ShotPlan, source_root: Path) -> dict[str, FileRef]:
    """Per clip path the plan's shots use: its FileRef (size, fingerprint), after checking the
    footage folder is reachable and each file is in it (after resolving "..", links and
    junctions), present and unchanged."""
    if not source_root.is_dir():
        raise RenderInputError(
            f"the footage folder {source_root} is not reachable: connect the drive and try again"
        )
    used = {shot.clip for shot in plan.shots}
    refs: dict[str, FileRef] = {}
    for clip in plan.clips:
        if clip.path not in used:
            continue
        path = Path(clip.path)
        if not path.resolve().is_relative_to(source_root.resolve()):
            raise RenderInputError(f"{path} is not in the footage folder {source_root}")
        if not path.is_file():
            raise RenderInputError(f"the source {path} is missing from {source_root}")
        size = path.stat().st_size
        if fingerprint(path, size) != clip.fingerprint:
            raise RenderInputError(
                f"the source {path.name} changed since the plan was made: make a new plan"
            )
        refs[clip.path] = FileRef(role="source", path=str(path), size=size,
                                  fingerprint=clip.fingerprint)  # fmt: skip
    return refs
