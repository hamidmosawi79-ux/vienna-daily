"""Contract of a run manifest (Stage 5.5 item 7, docs/adr/0004).

Every run of a stage that writes data records what it ran with and what it read and wrote,
in <stage's data folder>/runs/<stage>_<started>_<run id>.json (core/run_manifest.py):

- code: the git commit (+dirty), the package and Python versions;
- config: SHA-256 and config_version of every config/*.yaml, and one hash over all of them;
- contracts: the schema version of every stage contract; databases: PRAGMA user_version of
  the databases the run used; tools: e.g. the ffmpeg / ffprobe versions; models: model names;
- inputs and outputs: path, size and, where cheap enough, SHA-256 (or the stage's own
  fingerprint, e.g. size + mtime for source footage);
- status and exit code. The file is written at the start with status "running" and replaced
  when the run ends, so a run that died leaves "running" behind.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from vienna_daily.contracts.base import Contract

RunStatus = Literal["running", "ok", "partial", "failed", "interrupted"]
SHA256 = r"^[0-9a-f]{64}$"
STAGE_NAME = r"^[a-z][a-z0-9_]*$"


class FileRef(Contract):
    """One input or output file. sha256 is set when hashing it is cheap enough; fingerprint
    is the stage's own identity of the file when it is not (e.g. size + mtime)."""

    CONTRACT: ClassVar[str] = "file_ref"
    VERSION: ClassVar[int] = 1

    role: str = Field(min_length=1)  # e.g. "source", "clips_db", "proxy"
    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    sha256: str | None = Field(default=None, pattern=SHA256)
    fingerprint: str | None = None


class ConfigRef(Contract):
    """One config file as it was when the run started."""

    CONTRACT: ClassVar[str] = "config_ref"
    VERSION: ClassVar[int] = 1

    sha256: str = Field(pattern=SHA256)
    config_version: int | None = Field(ge=0)  # None: the file could not be read


def _manifest_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 0 never existed on disk; the step keeps the one-step-per-version rule."""
    return {**data, "schema_version": 1}


def _manifest_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 adds `details` (the stage's own structured notes); v1 had none."""
    return {**data, "schema_version": 2, "details": {}}


class RunManifest(Contract):
    CONTRACT: ClassVar[str] = "run_manifest"
    VERSION: ClassVar[int] = 2  # 2: details
    UPGRADES = (_manifest_0_to_1, _manifest_1_to_2)

    schema_version: Literal[2] = 2
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    stage: str = Field(pattern=STAGE_NAME)
    command: tuple[str, ...]
    status: RunStatus
    exit_code: int | None
    started_at: str = Field(min_length=1)  # ISO 8601 with the time zone offset
    finished_at: str | None
    code: str = Field(min_length=1)  # git commit, "+dirty" if tracked files differ
    package_version: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    config_sha256: str = Field(pattern=SHA256)  # over every config file, name by name
    config: dict[str, ConfigRef]
    contracts: dict[str, int]
    databases: dict[str, int]
    tools: dict[str, str]
    models: dict[str, tuple[str, ...]]
    inputs: tuple[FileRef, ...]
    outputs: tuple[FileRef, ...]
    summary: dict[str, int]  # the stage's own counts, e.g. {"indexed": 3, "skipped": 120}
    # The stage's own structured notes (JSON values), e.g. ingest's decode choice per clip.
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None  # the error that ended a failed run
