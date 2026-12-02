"""Contracts of the Daily Fact (docs/adr/0004).

- FactFile: data/store/content/<date>_daily_fact.json, written by the content stage and read
  by review (and later by render). Files written before contracts have no schema_version
  (version 0) and are upgraded in memory; they are never rewritten just to upgrade them.
- StoredFact: one row of content.db `facts` (and `facts_history`), as FactStore returns it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, Field

from vienna_daily.contracts.base import Contract, ContractError, validate

FactStatus = Literal["draft", "approved", "rejected", "published"]
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def _real_date(value: str) -> str:
    datetime.date.fromisoformat(value)  # ValueError for e.g. 2026-02-31
    return value


# YYYY-MM-DD and a real calendar day; kept as text (it is the key in files and content.db).
IsoDate = Annotated[str, Field(pattern=DATE_PATTERN), AfterValidator(_real_date)]


class SourceRef(Contract):
    CONTRACT: ClassVar[str] = "source_ref"
    VERSION: ClassVar[int] = 1

    title: str
    url: str
    resolved: bool  # False: `url` is still the grounding redirect link


class FactVerification(Contract):
    CONTRACT: ClassVar[str] = "fact_verification"
    VERSION: ClassVar[int] = 1

    verdict: str
    answer: str
    sources: tuple[SourceRef, ...]
    official_source: bool


def _fact_file_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 0 (before contracts): the same fields without schema_version."""
    return {**data, "schema_version": 1}


class FactFile(Contract):
    CONTRACT: ClassVar[str] = "fact_file"
    VERSION: ClassVar[int] = 1
    UPGRADES = (_fact_file_0_to_1,)

    schema_version: Literal[1] = 1
    date: IsoDate
    category: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    english: str = Field(min_length=1)
    persian: str = Field(min_length=1)
    research_answer: str
    sources: tuple[SourceRef, ...] = Field(min_length=1)
    screen_source: str = Field(min_length=1)
    verification: FactVerification
    models: dict[str, str]
    token_usage: dict[str, int]
    created_at: str = Field(min_length=1)
    status: FactStatus
    approved_at: str = ""  # set by a human approval (review)
    rejected_at: str = ""  # set by a human rejection (review)


class StoredFact(Contract):
    CONTRACT: ClassVar[str] = "stored_fact"
    VERSION: ClassVar[int] = 2  # 2: approved_sha256 (content.db migration 0002)

    date: IsoDate
    topic: str
    english: str
    persian: str
    sources: tuple[SourceRef, ...]
    status: FactStatus
    created_at: str  # ISO 8601
    research_answer: str = ""  # grounded answer the fact was written from (audit trail)
    verification: FactVerification | None = None
    approved_at: str = ""  # ISO 8601, set by a human approval
    rejected_at: str = ""  # ISO 8601, set by a human rejection
    # SHA-256 of the approved content (content_sha256); "" unless approved through review.
    approved_sha256: str = Field(default="", pattern=r"^([0-9a-f]{64})?$")


# The content a human approves: everything a viewer sees or that backs it up. Status, the
# approval/rejection times and the run's audit data (created_at, models, token_usage) are
# not part of it, so recording the decision does not change the hash.
CONTENT_FIELDS = (
    "date",
    "category",
    "topic",
    "english",
    "persian",
    "research_answer",
    "sources",
    "screen_source",
    "verification",
)
# The content fields content.db stores too (the row must match the file).
ROW_CONTENT_FIELDS = (
    "date",
    "topic",
    "english",
    "persian",
    "research_answer",
    "sources",
    "verification",
)


def canonical_content(fact: FactFile) -> bytes:
    """The canonical serialization of the fact's content: compact JSON, keys sorted, UTF-8."""
    content = fact.model_dump(mode="json", include=set(CONTENT_FIELDS))
    return json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def content_sha256(fact: FactFile) -> str:
    return hashlib.sha256(canonical_content(fact)).hexdigest()


def fact_file_path(content_dir: Path, day: str) -> Path:
    return content_dir / f"{day}_daily_fact.json"


def read_fact_file(path: Path) -> FactFile:
    """The fact file at `path`, validated (and upgraded in memory if it is older)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"{path}: cannot read the fact file ({exc})") from exc
    return validate(FactFile, data, str(path))


def write_fact_file(path: Path, fact: FactFile) -> None:
    """Write a validated fact (always the current version), atomically: the text goes to a
    new temporary file next to it, is flushed to disk, then replaces the old file in one
    step. A crash leaves the old file or the new one, never a half-written fact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(fact.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
