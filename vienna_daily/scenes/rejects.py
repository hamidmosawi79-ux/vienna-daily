r"""The lead's rejected time ranges of clips (an A-pillar, a wiper, ...): one create-only file
per rejection in <store_dir>/shot_rejects/ (`reject-<clip stem>-<start>-<end>.json`, a
ShotReject; in the store-files backup). A plan never picks a shot that overlaps one
(scenes/plan.py `build_plan`), so the next run picks a replacement.

    .venv\\Scripts\\python.exe -m vienna_daily.scenes --reject-range CLIP START END --reason TEXT
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from vienna_daily.contracts import ContractError, ShotReject
from vienna_daily.contracts.base import validate
from vienna_daily.contracts.clip import ClipRecord
from vienna_daily.scenes.plan import PlanError, Rejected, write_create_only

FOLDER = "shot_rejects"


def find_clip(records: Iterable[ClipRecord], wanted: str) -> ClipRecord:
    """The clip whose file name is `wanted`, or the only one whose name contains it (e.g.
    "0001" or "_0001_")."""
    records = list(records)
    exact = [r for r in records if r.name == wanted]
    if exact:
        return exact[0]
    found = [r for r in records if wanted in r.name]
    if len(found) != 1:
        names = ", ".join(sorted(r.name for r in found)) or "none"
        raise PlanError(f"{wanted!r} must name exactly one clip (matches: {names})")
    return found[0]


def file_name(clip: str, start: float, end: float) -> str:
    return f"reject-{Path(clip).stem}-{start:g}-{end:g}.json"


def write_reject(folder: Path, clip: ClipRecord, start: float, end: float, reason: str,
                 now: str) -> Path:  # fmt: skip
    """Store one rejection create-only (the same range twice is refused)."""
    if clip.info is not None and start >= clip.info.duration:
        raise PlanError(f"{clip.name} is only {clip.info.duration:.1f} s long")
    try:
        record = ShotReject(clip=clip.name, fingerprint=clip.fingerprint, start=start, end=end,
                            reason=reason.strip(), created_at=now)  # fmt: skip
    except ValueError as exc:
        raise PlanError(f"not a valid rejection: {exc}") from None
    target = folder / file_name(clip.name, start, end)
    text = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2) + chr(10)
    write_create_only(target, text)
    return target


def load_rejects(folder: Path) -> dict[str, list[Rejected]]:
    """Every stored rejection, per clip fingerprint, by start. An unreadable file stops the
    run (a rejection must never be silently ignored)."""
    found: dict[str, list[Rejected]] = {}
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("reject-*.json")):
        try:
            record = validate(ShotReject, json.loads(path.read_text(encoding="utf-8")), path.name)
        except (ContractError, ValueError, OSError) as exc:
            raise PlanError(f"cannot read the rejection {path.name}: {exc}") from None
        found.setdefault(record.fingerprint, []).append(
            Rejected(record.start, record.end, record.reason)
        )
    for items in found.values():
        items.sort(key=lambda r: (r.start, r.end))
    return found
