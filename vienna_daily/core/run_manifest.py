"""Run manifests (Stage 5.5 item 7): every run of a stage that writes data records what it ran
with and what it read and wrote, next to its outputs (contract: contracts/run.py).

    with RunRecorder("ingest", paths.work_dir / "runs", config.project_root, argv,
                     clock, databases={"clips.db": db_path}, tools=("ffprobe",)) as run:
        run.add_input(FileRef(...)); run.add_output(...); run.count("indexed", 3)
        run.exit_code = 1   # optional; 0 if the block ends normally

The manifest is written when the run starts (status "running") and replaced when it ends:
"ok" (exit code 0), "partial" (a non-zero exit code chosen by the stage, or `run.partial`
set: failures were allowed), "failed" (an
exception; its message is recorded) or "interrupted" (Ctrl+C). A run that died outright
leaves "running" behind. Exceptions are never swallowed. Each write goes to a temporary file
first and then replaces the manifest, so a manifest is never half-written. A manifest file is
created exclusively: two runs can never share one. A manifest that cannot be written is a
RunManifestError (with the stage's own error, it is only logged: the stage's error wins).

create_only=True (for data/store, which is precious): no file in runs_dir is ever
overwritten, renamed or deleted, not even this run's own. The start is recorded in
<name>.started.json and the end in <name>.json, each created exclusively and written once
(validated before the file is created). A run that died has only the .started.json file.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import sqlite3
import subprocess
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import vienna_daily
from vienna_daily.contracts import CONTRACTS, ContractError, validate
from vienna_daily.contracts.run import ConfigRef, FileRef, RunManifest, RunStatus
from vienna_daily.core.config_schema import VERSION_KEY, read_yaml
from vienna_daily.core.media_tools import ToolError, tool_version
from vienna_daily.core.migrations import read_only_uri
from vienna_daily.core.safe_files import sha256

STAGING_SUFFIX = ".incomplete"
STARTED_SUFFIX = ".started.json"
log = logging.getLogger("vienna_daily.core.run_manifest")


class RunManifestError(Exception):
    """A run manifest could not be written."""


def code_version(root: Path) -> str:
    """The git commit the code runs from ("+dirty" if tracked files differ).

    Inherited GIT_* variables are dropped: inside a git hook GIT_DIR / GIT_INDEX_FILE point at
    another repository, and `git -C root` would then report that repository's commit."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=env,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=env,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown (not a git checkout)"
    return f"{sha}+dirty" if dirty else sha


def config_refs(config_dir: Path) -> dict[str, ConfigRef]:
    """SHA-256 and config_version of every config/*.yaml (none if the folder is missing)."""
    refs = {}
    for path in sorted(config_dir.glob("*.yaml")) if config_dir.is_dir() else ():
        try:
            version = read_yaml(path, path.name, ValueError).get(VERSION_KEY, 0)
        except ValueError:
            version = None  # the stage's own loader reports what is wrong
        refs[path.name] = ConfigRef(
            sha256=sha256(path),
            config_version=(
                version
                if isinstance(version, int) and not isinstance(version, bool) and version >= 0
                else None
            ),
        )
    return refs


def combined_sha256(refs: Mapping[str, ConfigRef]) -> str:
    """One hash over every config file: changes when any file changes, is added or removed."""
    digest = hashlib.sha256()
    for name in sorted(refs):
        digest.update(f"{name}\0{refs[name].sha256}\n".encode())
    return digest.hexdigest()


def database_version(path: Path) -> int | None:
    """PRAGMA user_version of a database, read only (None if it does not exist, or if it
    cannot be read read-only right now, e.g. a hot journal left by a crash: the stage's own
    read-write open recovers it, so the manifest must not block the run)."""
    if not path.is_file():
        return None
    try:
        with contextlib.closing(sqlite3.connect(read_only_uri(path), uri=True)) as conn:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])
    except sqlite3.OperationalError as exc:
        log.warning("Version of %s not recorded (read-only open failed: %s)", path, exc)
        return None


def file_ref(role: str, path: Path, hashed: bool = True, fingerprint: str | None = None) -> FileRef:
    """A FileRef for an existing file; hashed=False for files too big to hash on every run."""
    return FileRef(
        role=role,
        path=str(path),
        size=path.stat().st_size,
        sha256=sha256(path) if hashed else None,
        fingerprint=fingerprint,
    )


def manifest_name(stage: str, started: datetime, run_id: str) -> str:
    return f"{stage}_{started.strftime('%Y%m%dT%H%M%S')}_{run_id[:8]}.json"


def read_manifest(path: Path) -> RunManifest:
    return validate(RunManifest, json.loads(path.read_text(encoding="utf-8")), str(path))


class RunRecorder:
    """Records one run; see the module docstring."""

    def __init__(
        self,
        stage: str,
        runs_dir: Path,
        project_root: Path,
        command: Sequence[str],
        clock: Callable[[], datetime],
        *,
        databases: Mapping[str, Path] | None = None,
        tools: Iterable[str] = (),
        models: Mapping[str, Sequence[str]] | None = None,
        version_of: Callable[[str], str] = tool_version,
        exit_codes: Mapping[type[BaseException], int] | None = None,
        code: str | None = None,
        create_only: bool = False,
    ) -> None:
        self.runs_dir = runs_dir
        self.clock = clock
        self._databases = dict(databases or {})
        self._inputs: list[FileRef] = []
        self._outputs: list[FileRef] = []
        self._summary: dict[str, int] = {}
        self._details: dict[str, Any] = {}
        self.exit_code: int | None = None
        self.partial = False  # set by a stage that allowed failures but still exits 0
        # The exit code the stage's main() returns for an exception (first match wins).
        self._exit_codes = dict(exit_codes or {})
        started = clock()
        run_id = uuid.uuid4().hex
        self.create_only = create_only
        self.path = runs_dir / manifest_name(stage, started, run_id)
        # create_only: the "running" record has its own file (see the module docstring).
        self.started_path = self.path.with_suffix(STARTED_SUFFIX) if create_only else self.path
        refs = config_refs(project_root / "config")
        self._data: dict[str, Any] = {
            "schema_version": RunManifest.VERSION,
            "run_id": run_id,
            "stage": stage,
            "command": tuple(command),
            "status": "running",
            "exit_code": None,
            "started_at": started.isoformat(),
            "finished_at": None,
            "code": code or code_version(project_root),
            "package_version": vienna_daily.__version__,
            "python_version": platform.python_version(),
            "config_sha256": combined_sha256(refs),
            "config": refs,
            "contracts": {model.CONTRACT: model.VERSION for model in CONTRACTS},
            "databases": {},
            "tools": {name: _version(name, version_of) for name in tools},
            "models": {key: tuple(names) for key, names in (models or {}).items()},
            "inputs": (),
            "outputs": (),
            "summary": {},
            "details": {},
            "error": None,
        }

    # ------------------------------------------------------------------ what the stage adds

    @property
    def run_id(self) -> str:
        return str(self._data["run_id"])

    def add_input(self, ref: FileRef) -> None:
        self._inputs.append(ref)

    def add_output(self, ref: FileRef) -> None:
        self._outputs.append(ref)

    def count(self, name: str, value: int) -> None:
        self._summary[name] = value

    def detail(self, name: str, value: Any) -> None:
        """A structured note (JSON values only), written under "details"."""
        self._details[name] = value

    # ------------------------------------------------------------------------- lifecycle

    def __enter__(self) -> Self:
        """Write the "running" manifest. RunManifestError if that fails: the stage has not
        started, so nothing else was changed."""
        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # also FileExistsError: a file where the folder should be
            raise RunManifestError(f"cannot create run manifest {self.path}: {exc}") from exc
        if self.create_only:
            self._create(self.started_path)
            return self
        try:
            self.path.open("x", encoding="utf-8").close()  # exclusive: never share a file
        except FileExistsError as exc:
            raise RunManifestError(f"{self.path} already exists; it was not touched") from exc
        except OSError as exc:
            raise RunManifestError(f"cannot create run manifest {self.path}: {exc}") from exc
        try:
            self._write()
        except RunManifestError:
            self.path.unlink(missing_ok=True)  # the empty file this run created
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        status: RunStatus
        if kind is None:
            code = 0 if self.exit_code is None else self.exit_code
            status = "ok" if code == 0 and not self.partial else "partial"
        elif issubclass(kind, KeyboardInterrupt):
            code, status = 130, "interrupted"
        elif isinstance(error, SystemExit) and not isinstance(error.code, str):
            code = error.code or 0
            status = "ok" if code == 0 else "failed"
        else:
            code, status = self._code_for(kind), "failed"
            self._data["error"] = f"{kind.__name__}: {error}"
        self._data["status"] = status
        self._data["exit_code"] = code
        self._data["finished_at"] = self.clock().isoformat()
        try:
            if self.create_only:
                self._create(self.path)
            else:
                self._write()
        except RunManifestError as exc:
            if kind is not None:  # the stage's own error must win; this one is only logged
                log.error("Could not record the end of the run: %s", exc)
                return
            raise RunManifestError(
                f"{exc}. The run itself finished (exit code {code}); only its manifest "
                "is incomplete"
            ) from exc

    def _code_for(self, kind: type[BaseException]) -> int:
        for known, code in self._exit_codes.items():
            if issubclass(kind, known):
                return code
        return self.exit_code or 1

    def _write(self) -> None:
        """Validate and write the manifest atomically; any failure is a RunManifestError."""
        staging = self.path.with_name(self.path.name + STAGING_SUFFIX)
        try:
            _write_text(staging, "w", self._render())
            staging.replace(self.path)
        except (OSError, sqlite3.Error, ContractError) as exc:
            staging.unlink(missing_ok=True)
            raise RunManifestError(f"cannot write run manifest {self.path}: {exc}") from exc

    def _create(self, path: Path) -> None:
        """create_only: validate first, then create `path` exclusively and write it once.
        Nothing is ever removed: a file that failed half-way stays (and is reported)."""
        try:
            text = self._render()
        except (OSError, sqlite3.Error, ContractError) as exc:
            raise RunManifestError(f"cannot write run manifest {path}: {exc}") from exc
        try:
            _write_text(path, "x", text)
        except FileExistsError as exc:
            raise RunManifestError(f"{path} already exists; it was not touched") from exc
        except OSError as exc:
            raise RunManifestError(
                f"cannot write run manifest {path}: {exc} (a partly written file is left "
                "there: runs folders in data/store are create-only)"
            ) from exc

    def _render(self) -> str:
        versions = {name: database_version(path) for name, path in self._databases.items()}
        data = {
            **self._data,
            "databases": {name: v for name, v in versions.items() if v is not None},
            "inputs": tuple(self._inputs),
            "outputs": tuple(self._outputs),
            "summary": dict(self._summary),
            "details": dict(self._details),
        }
        manifest = validate(RunManifest, _plain(data), f"run manifest {self.path.name}")
        return json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


def _write_text(path: Path, mode: str, text: str) -> None:
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _version(name: str, version_of: Callable[[str], str]) -> str:
    try:
        return version_of(name)
    except ToolError as exc:
        return f"unavailable ({exc})"


def _plain(data: Mapping[str, Any]) -> dict[str, Any]:
    """Contracts inside `data` as plain JSON values, for validate()."""

    def convert(value: Any) -> Any:
        if isinstance(value, FileRef | ConfigRef):
            return value.model_dump(mode="json")
        if isinstance(value, Mapping):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, tuple | list):
            return [convert(item) for item in value]
        return value

    return {key: convert(value) for key, value in data.items()}
