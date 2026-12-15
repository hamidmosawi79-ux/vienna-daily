"""Check that this machine can run the pipeline. Read only: it changes nothing.

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.doctor [--min-free-gb N]

Checks:
- settings.yaml, ingest.yaml and content.yaml load;
- plugins.yaml loads and every enabled plugin passes the registry's checks;
- render.yaml and flags.yaml load; which feature flags are on; whether real publishing is
  ON (dry_run false and the real_publish flag);
- ffmpeg and ffprobe are on PATH, with their versions;
- the data folders and the ingest source folder exist;
- each drive the data folders are on has at least --min-free-gb free;
- GEMINI_API_KEY is set in .env (the value is never shown);
- no fact data is left at its old place in work_dir (content runs refuse to start then);
- content.db, clips.db and publish.db are at the schema version this code needs
  (publish.db is created only by the first real publish);
- no stale publish lock is left from a crashed publish.

Each line is OK, WARN (works, but look at it) or FAIL (a run would fail). Exit code 1 if
any check FAILs, else 0.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vienna_daily.content.daily_fact import check_old_location
from vienna_daily.content.gemini import ENV_NAME
from vienna_daily.content.settings import ContentConfigError, load_content_settings
from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.content.store import StoreError
from vienna_daily.core import Config, ConfigError, load_config
from vienna_daily.core.credentials import CredentialError, read_credential
from vienna_daily.core.flags import FLAGS, FlagError, Flags, load_flags
from vienna_daily.core.media_tools import TOOLS, Runner, ToolError, tool_version
from vienna_daily.core.migrations import MIGRATE_COMMAND, Database, read_only_uri
from vienna_daily.edit.profiles import RenderProfileError, load_render_profiles
from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.index import DATABASE as CLIPS_DB
from vienna_daily.ingest.settings import load_ingest_settings
from vienna_daily.plugins.registry import PluginError, Registry, load_plugins
from vienna_daily.publish.core import is_real
from vienna_daily.publish.lock import LOCK_NAME, lock_state
from vienna_daily.publish.log import DATABASE as PUBLISH_DB

Status = Literal["OK", "WARN", "FAIL"]
FreeBytes = Callable[[Path], int]  # free bytes on the drive holding the path
DEFAULT_MIN_FREE_GB = 20.0
_GB = 1024**3


@dataclass(frozen=True)
class Check:
    status: Status
    name: str
    detail: str

    def line(self) -> str:
        return f"[{self.status:>4}] {self.name}: {self.detail}"


def check_plugins(load_registry: Callable[[], Registry]) -> Check:
    """plugins.yaml loads (each enabled plugin imports and matches its interface)."""
    try:
        registry = load_registry()
    except (PluginError, OSError) as exc:
        return Check("FAIL", "plugins.yaml", str(exc))
    active = ", ".join(f"{kind}={name}" for kind, name in sorted(registry.active.items()))
    return Check("OK", "plugins.yaml", f"loads (active: {active or 'none'})")


def check_publishers(
    config: Config,
    load_registry: Callable[[], Registry],
    read: Callable[[Config, str], str] = read_credential,
) -> list[Check]:
    """Each enabled publisher's credentials: set or not (never a value). A missing one is a
    warning: only a real upload needs it."""
    try:
        registry = load_registry()
        names = registry.enabled("publishers")
        plugins = [(name, registry.publisher(name)) for name in names]
    except (PluginError, OSError, KeyError):  # KeyError: a registry with no publishers kind
        return []  # check_plugins reports a broken plugins.yaml
    checks = []
    for name, plugin in plugins:
        for credential in plugin.credential_names:
            try:
                read(config, credential)
            except CredentialError:
                checks.append(
                    Check("WARN", f"{name}: {credential}", "not set (a real upload needs it)")
                )
            else:
                checks.append(Check("OK", f"{name}: {credential}", "set (value not shown)"))
    return checks


def check_tools(run: Runner = subprocess.run) -> list[Check]:
    checks = []
    for name in TOOLS:
        try:
            checks.append(Check("OK", name, tool_version(name, run)))
        except ToolError as exc:
            checks.append(Check("FAIL", name, str(exc)))
    return checks


def check_folders(config: Config, source: Path | None) -> list[Check]:
    checks = []
    for name, folder in (
        ("work_dir", config.work_dir),
        ("store_dir", config.store_dir),
        ("output_dir", config.output_dir),
    ):
        if folder.is_dir():
            checks.append(Check("OK", name, str(folder)))
        else:
            checks.append(Check("WARN", name, f"{folder} does not exist (a run creates it)"))
    backup = config.backup_dir
    if backup is not None:
        if backup.is_dir():
            checks.append(Check("OK", "backup_dir", str(backup)))
        else:
            checks.append(Check("WARN", "backup_dir", f"{backup} does not exist yet"))
    if source is not None:
        if source.is_dir():
            checks.append(Check("OK", "ingest source", f"{source} (read only)"))
        else:
            checks.append(Check("FAIL", "ingest source", f"{source} is not a folder"))
    return checks


def _existing(path: Path) -> Path:
    """`path`, or its nearest existing parent (a folder that a run would create later)."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return path


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def check_disk(
    config: Config, min_free_gb: float, free_bytes: FreeBytes = _free_bytes
) -> list[Check]:
    folders = [config.work_dir, config.store_dir, config.output_dir]
    if config.backup_dir is not None:
        folders.append(config.backup_dir)
    checks = []
    seen: set[str] = set()
    for folder in folders:
        anchor = _existing(folder)
        drive = anchor.anchor or str(anchor)
        if drive in seen:
            continue
        seen.add(drive)
        try:
            free = free_bytes(anchor) / _GB
        except OSError as exc:
            checks.append(Check("FAIL", f"disk {drive}", f"cannot read free space: {exc}"))
            continue
        status: Status = "OK" if free >= min_free_gb else "FAIL"
        checks.append(
            Check(status, f"disk {drive}", f"{free:.1f} GB free (need {min_free_gb:g} GB)")
        )
    return checks


def check_old_place(config: Config) -> list[Check]:
    """The same rule a content run applies before it starts (daily_fact.check_old_location)."""
    try:
        check_old_location(config.work_dir)
    except StoreError as exc:
        return [Check("FAIL", "fact data location", str(exc))]
    return [Check("OK", "fact data location", f"nothing left in {config.work_dir}")]


def check_credentials(config: Config) -> list[Check]:
    if (config.secrets.get(ENV_NAME) or "").strip():
        return [Check("OK", ENV_NAME, "set in .env (value not shown)")]
    return [Check("FAIL", ENV_NAME, "not set in .env (content runs need it)")]


def check_database(path: Path, database: Database, created_by: str = "") -> Check:
    """`created_by`: when set, a missing database is expected (OK) until that happens."""
    name = database.name
    if not path.is_file():
        if created_by:
            return Check("OK", name, f"not created yet ({created_by} creates it)")
        return Check(
            "WARN", name, f"{path} not created yet (a run creates it at v{database.latest})"
        )
    try:
        conn = sqlite3.connect(read_only_uri(path), uri=True)
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return Check("FAIL", name, f"cannot read {path}: {exc}")
    latest = database.latest
    if version == latest:
        return Check("OK", name, f"schema v{version} (current)")
    if version > latest:
        return Check("FAIL", name, f"schema v{version}, newer than this code (v{latest})")
    if database.auto_migrate:
        return Check("WARN", name, f"schema v{version}, migrates to v{latest} on the next run")
    return Check(
        "FAIL", name, f"schema v{version}, this code needs v{latest}: run {MIGRATE_COMMAND}"
    )


def check_flags(flags: Flags) -> Check:
    """Which feature flags are on (config/flags.yaml)."""
    on = flags.on()
    if on:
        return Check("OK", "feature flags", f"on: {', '.join(on)}")
    return Check("OK", "feature flags", f"all off ({len(FLAGS)} known)")


def check_publishing(
    config: Config,
    load_settings: Callable[[], Flags],
    load_profiles: Callable[[], object],
) -> list[Check]:
    checks = []
    try:
        load_profiles()
        checks.append(Check("OK", "render.yaml", "loads"))
    except (RenderProfileError, OSError) as exc:
        checks.append(Check("FAIL", "render.yaml", str(exc)))
    try:
        flags = load_settings()
    except (FlagError, OSError) as exc:
        return [*checks, Check("FAIL", "flags.yaml", str(exc))]
    checks.append(check_flags(flags))
    if is_real(config, flags):
        detail = "REAL publishing is ON (dry_run false and the real_publish flag on)"
        return [*checks, Check("WARN", "publishing", detail)]
    return [*checks, Check("OK", "publishing", "off (dry run; needs both switches)")]


def check_publish_lock(path: Path) -> Check:
    state = lock_state(path)
    if state.status == "free":
        return Check("OK", "publish lock", "free")
    if state.status == "running":
        return Check("WARN", "publish lock", f"a publish is running: {state.detail}")
    return Check("FAIL", "publish lock", f"STALE: {state.detail}; check, then delete it by hand")


def run_checks(
    min_free_gb: float,
    load: Callable[[], Config] = load_config,
    load_source: Callable[[], Path] = lambda: load_ingest_settings().source,
    load_content: Callable[[], object] = load_content_settings,
    load_registry: Callable[[], Registry] = load_plugins,
    load_flags: Callable[[], Flags] = load_flags,
    load_profiles: Callable[[], object] = load_render_profiles,
    run: Runner = subprocess.run,
    free_bytes: FreeBytes = _free_bytes,
    read_publisher_credential: Callable[[Config, str], str] = read_credential,
) -> list[Check]:
    try:
        config = load()
    except (ConfigError, OSError) as exc:  # OSError: settings.yaml or .env unreadable
        return [Check("FAIL", "settings.yaml", str(exc))]
    checks = [Check("OK", "settings.yaml", f"dry_run is {str(config.dry_run).lower()}")]
    source: Path | None = None
    try:
        source = load_source()
        checks.append(Check("OK", "ingest.yaml", "loads"))
    except (IngestConfigError, OSError) as exc:
        checks.append(Check("FAIL", "ingest.yaml", str(exc)))
    try:
        load_content()
        checks.append(Check("OK", "content.yaml", "loads"))
    except (ContentConfigError, OSError) as exc:
        checks.append(Check("FAIL", "content.yaml", str(exc)))
    checks.append(check_plugins(load_registry))
    checks += check_publishing(config, load_flags, load_profiles)
    checks += check_tools(run)
    checks += check_folders(config, source)
    checks += check_disk(config, min_free_gb, free_bytes)
    checks += check_old_place(config)
    checks += check_credentials(config)
    checks += check_publishers(config, load_registry, read_publisher_credential)
    checks.append(check_database(config.store_dir / CONTENT_DB.name, CONTENT_DB))
    checks.append(check_database(config.work_dir / CLIPS_DB.name, CLIPS_DB))
    checks.append(
        check_database(config.store_dir / PUBLISH_DB.name, PUBLISH_DB, "the first real publish")
    )
    checks.append(check_publish_lock(config.store_dir / LOCK_NAME))
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.doctor",
        description="Check that this machine can run the pipeline (read only).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help="free space needed on each data drive (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    checks = run_checks(args.min_free_gb)
    for check in checks:
        print(check.line())
    failed = sum(check.status == "FAIL" for check in checks)
    warned = sum(check.status == "WARN" for check in checks)
    print(f"{failed} failed, {warned} warnings, {len(checks)} checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
