"""Ingest CLI.

    .venv\\Scripts\\python.exe -m vienna_daily.ingest --scan [--proxies] [--allow-partial] [--prune]
    .venv\\Scripts\\python.exe -m vienna_daily.ingest --list

--scan indexes every source file (<work_dir>/clips.db); --proxies also makes proxies
(<work_dir>/proxies/); work_dir holds rebuildable data only. Sources are read only: the
size + mtime of every source file is checked before and after, and any change is a loud
error (exit code 2).

Each clip's proxy status (ok / failed / skipped + reason) is stored in clips.db. Any probe or
proxy failure gives exit code 1 unless --allow-partial is given; Ctrl+C gives 130.

A missing or empty source folder is an error and changes nothing. Clips that left the source
are marked "missing" and kept (later stages need the history); --prune deletes those rows.
Every run prints and logs the git commit it runs from. Every --scan writes a run manifest
(core/run_manifest.py) to <work_dir>/runs/: code, config hashes, contract and database
versions, ffprobe / ffmpeg versions, every source file (size + mtime, not hashed: footage is
large), clips.db (SHA-256) and every proxy, with the counts and the exit status.

Re-running is safe (idempotent) and resumes an interrupted run: unchanged files are skipped,
a proxy is rebuilt only if it is not confirmed for that exact source, and half-written proxies
are removed first.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from vienna_daily.contracts import ClipRecord, FileRef
from vienna_daily.core import ConfigError, build_paths, load_config, setup_logging
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.media_tools import tool_version
from vienna_daily.core.run_manifest import RunManifestError, RunRecorder, code_version, file_ref
from vienna_daily.ingest import hwaccel
from vienna_daily.ingest.errors import IngestError, SourceChangedError
from vienna_daily.ingest.index import (
    INTERRUPTED_PROBE,
    PROXY_FAILED,
    PROXY_OK,
    PROXY_SKIPPED,
    STATUS_OK,
    ClipIndex,
    ScanResult,
    scan,
)
from vienna_daily.ingest.probe import find_tool, probe_file
from vienna_daily.ingest.proxy import build_proxy, proxy_path, remove_stale_partials
from vienna_daily.ingest.safety import (
    ensure_outside,
    list_source_files,
    snapshot,
    verify_unchanged,
)
from vienna_daily.ingest.settings import IngestSettings, load_ingest_settings

log = logging.getLogger("vienna_daily.ingest.cli")
INTERRUPTED_PROXY = "interrupted before the proxy was finished"


def _mib(size: int) -> str:
    return f"{size / 1024 / 1024:,.1f} MiB"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def format_table(records: Sequence[ClipRecord]) -> str:
    header = (
        f"{'name':<32} {'status':<6} {'duration':>9} {'resolution':>11} {'fps':>7} {'codec':<6} "
        f"{'bits':>4} {'hdr':<3} {'4k':<3} {'audio':<5} {'proxy':>11}"
    )
    lines = [header, "-" * len(header)]
    for record in records:
        info = record.info
        if info is None:
            lines.append(f"{record.name:<32} {record.status:<6} {record.error}")
            continue
        proxy = _mib(record.proxy_bytes) if record.proxy_bytes else record.proxy_status or "-"
        lines.append(
            f"{record.name:<32} {record.status:<6} {info.duration:>8.1f}s "
            f"{f'{info.width}x{info.height}':>11} {info.fps or 0:>7.3f} {info.codec:<6} "
            f"{info.bit_depth:>4} {_yes(info.is_hdr):<3} {_yes(info.is_4k):<3} "
            f"{_yes(info.has_audio):<5} {proxy:>11}"
        )
    return "\n".join(lines)


@dataclass
class ProxyCounts:
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    # For the run manifest: how this run chose to decode, and what each made proxy used.
    decode: dict[str, Any] = field(default_factory=dict)


def run_scan(
    settings: IngestSettings,
    db_path: Path,
    proxies_dir: Path,
    proxies: bool,
    zone: ZoneInfo,
    allow_partial: bool = False,
    prune: bool = False,
    backup_dir: Path | None = None,
    run: RunRecorder | None = None,
) -> int:
    """Index (and optionally proxy) every source file. Returns the exit code.

    Any probe or proxy failure gives exit code 1, unless allow_partial is set. A missing or
    empty source folder is an error and changes nothing. Clips no longer in the source are
    marked "missing" (kept); prune=True deletes those rows. `run` (if given) records the
    inputs, outputs and counts in the run manifest.
    """
    sources = settings.sources
    ensure_outside(db_path, sources)
    ensure_outside(proxies_dir, sources)
    files = list_source_files(sources, settings.extensions)
    if not files:
        raise IngestError(
            f"No {'/'.join(settings.extensions)} files in {', '.join(map(str, sources))} "
            "(drive unplugged or wrong 'source' in config/ingest.yaml?); nothing was changed"
        )
    before = snapshot(files)
    if run is not None:
        for source, state in before.items():
            run.add_input(
                FileRef(
                    role="source",
                    path=str(source),
                    size=state.size,
                    fingerprint=f"size={state.size} mtime_ns={state.mtime_ns}",
                )
            )
    print(f"Sources: {', '.join(str(s) for s in sources)} ({len(files)} files, read only)")
    failures = 0
    try:
        with ClipIndex(db_path, backup_dir) as index:
            result = scan(
                index,
                files,
                probe=lambda path: probe_file(path, settings.probe_timeout),
                clock=lambda: datetime.now(zone),
            )
            for path in result.indexed:
                print(f"indexed  {Path(path).name}")
            for path in result.skipped:
                print(f"skipped  {Path(path).name} (unchanged)")
            for path, message in result.errors:
                print(f"ERROR    {Path(path).name}: {message}")
            for path in result.missing:
                print(f"missing  {Path(path).name} (no longer in the source; row kept)")
            if prune:
                for path in index.prune_missing():
                    print(f"pruned   {Path(path).name} (missing row deleted: --prune)")
                    log.warning("Pruned missing clip row %s", path)
            failures = len(result.errors)
            counts = ProxyCounts()
            if proxies:
                counts = _make_proxies(index, files, settings, proxies_dir)
                failures += counts.failed
                print(f"Proxies: {counts.ok} ok, {counts.failed} failed, {counts.skipped} skipped")
                for record in index.all():
                    if record.proxy_status in (PROXY_FAILED, PROXY_SKIPPED):
                        print(f"  {record.proxy_status:<7} {record.name}: {record.proxy_reason}")
            print()
            print(format_table(index.all()))
            if run is not None:
                _record(run, index, proxies, result, counts, failures)
        if run is not None:  # after closing: the file is complete
            run.add_output(file_ref("clips_db", db_path))
    finally:
        # Runs even if the scan failed or was interrupted: a changed source must never go
        # unnoticed (a SourceChangedError raised here replaces any other error).
        checked = verify_unchanged(before)
        print(f"\nSource check: {checked} files unchanged (size + mtime before and after)")
    if failures and allow_partial:
        print(f"--allow-partial: {failures} failure(s) allowed, exit code 0")
        if run is not None:
            run.partial = True
        return 0
    return 1 if failures else 0


def _record(
    run: RunRecorder,
    index: ClipIndex,
    proxies: bool,
    result: ScanResult,
    counts: ProxyCounts,
    failures: int,
) -> None:
    """Outputs and counts of one scan, for the run manifest."""
    for record in index.all():
        if proxies and record.proxy_status == PROXY_OK and record.proxy_path:
            proxy = Path(record.proxy_path)
            if proxy.is_file():  # sizes only: proxies are large, their source is fingerprinted
                run.add_output(
                    file_ref("proxy", proxy, hashed=False, fingerprint=record.fingerprint)
                )
    for name, value in (
        ("indexed", len(result.indexed)),
        ("skipped_unchanged", len(result.skipped)),
        ("errors", len(result.errors)),
        ("missing", len(result.missing)),
        ("proxies_ok", counts.ok),
        ("proxies_failed", counts.failed),
        ("proxies_skipped", counts.skipped),
        ("failures", failures),
    ):
        run.count(name, value)
    if counts.decode:
        run.detail("proxy_decode", counts.decode)


def _choose_hwaccel(
    index: ClipIndex, files: Sequence[Path], settings: IngestSettings, decode: dict[str, Any]
) -> str | None:
    """The decode method for this proxy run (proxy.hwaccel; "auto" measures it on the most
    demanding indexed clip: the most pixels per second). None: the CPU. Printed, logged and
    put in `decode` (setting, choice, sample clip and timings) for the run manifest."""
    setting = settings.proxy.hwaccel
    timings: dict[str, float | None] = {}
    indexed = [
        (path, record.info)
        for path in files
        if (record := index.get(path)) is not None
        and record.status == STATUS_OK
        and record.info is not None
    ]
    method: str | None = None
    if setting != "none" and indexed:
        infos = dict(indexed)
        sample = hwaccel.demanding(infos)
        info = infos[sample]
        if setting == "auto":
            decode["sample"] = sample.name
        try:
            method = hwaccel.choose(
                setting, find_tool("ffmpeg"), sample, info, settings.proxy, report=timings
            )
        except IngestError as exc:  # ffmpeg not found: the proxies report it per clip
            log.warning("hwaccel: cannot choose (%s); using the CPU", exc)
            decode["error"] = str(exc)
    decode.update(setting=setting, chosen=method or "cpu")
    if timings:
        decode["sample_seconds"] = timings
    print(f"decode   {method or 'cpu'} (proxy.hwaccel: {setting})")
    return method


def _note_decoder(clips: dict[str, dict[str, str]], clip: str, used: str, why: str | None) -> None:
    clips[clip] = {"decoder": used} | ({"fell_back_to_cpu": why} if why else {})


def _make_proxies(
    index: ClipIndex, files: Sequence[Path], settings: IngestSettings, proxies_dir: Path
) -> ProxyCounts:
    """Make a proxy per indexed clip and record ok / failed / skipped (+ reason) for each."""
    for stale in remove_stale_partials(proxies_dir):
        print(f"removed  {stale.name} (half-written proxy left by an earlier run)")
        log.warning("Removed stale partial proxy %s", stale)
    counts = ProxyCounts()
    total = 0
    method = _choose_hwaccel(index, files, settings, counts.decode)
    clips: dict[str, dict[str, str]] = {}
    counts.decode["clips"] = clips
    for path in files:
        record = index.get(path)
        if record is None or record.status != STATUS_OK or record.info is None:
            reason = f"not indexed: {record.error if record else 'missing from the index'}"
            index.set_proxy_status(path, PROXY_SKIPPED, reason)
            print(f"skipped  proxy {path.name}: {reason}")
            counts.skipped += 1
            continue
        output = proxy_path(proxies_dir, record.fingerprint)
        started = time.monotonic()
        try:
            if record.proxy_status != PROXY_OK and output.exists():
                # Not confirmed for this exact source (new, changed or touched): rebuild it.
                output.unlink()
                log.info("Removed unconfirmed proxy %s for %s", output.name, path)
            made = build_proxy(
                path,
                record.info,
                output,
                settings.proxy,
                settings.sources,
                probe=lambda p: probe_file(p, settings.probe_timeout),
                hwaccel=method,
                notify=lambda message: print(f"note     {message}"),
                decoded=partial(_note_decoder, clips, str(path)),
            )
        except (IngestError, OSError) as exc:
            index.set_proxy_status(path, PROXY_FAILED, str(exc))
            log.error("Proxy failed for %s: %s", path, exc)
            print(f"ERROR    proxy {path.name}: {exc}")
            counts.failed += 1
            continue
        except (KeyboardInterrupt, SystemExit):
            index.set_proxy_status(path, PROXY_FAILED, INTERRUPTED_PROXY)
            log.error("Proxy interrupted for %s", path)
            raise
        size = output.stat().st_size
        total += size
        index.set_proxy(path, output, size)
        state = f"made in {time.monotonic() - started:,.0f} s" if made else "present, valid"
        log.info("Proxy ok for %s: %s (%s)", path, output.name, state)
        print(f"proxy    {path.name}: {_mib(size)} ({state})")
        counts.ok += 1
    print(f"Proxies total: {_mib(total)} in {proxies_dir}")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.ingest",
        description="Index read-only source footage and make small proxies.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--scan", action="store_true", help="index every source file")
    action.add_argument("--list", action="store_true", help="show the indexed clips")
    parser.add_argument("--proxies", action="store_true", help="with --scan: make proxies")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="with --scan: exit 0 even if some files could not be probed or proxied",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="with --scan: delete rows of clips marked missing (default: keep them)",
    )
    args = parser.parse_args(argv)
    for flag in ("proxies", "allow_partial", "prune"):
        if getattr(args, flag) and not args.scan:
            parser.error(f"--{flag.replace('_', '-')} is only used with --scan")

    try:
        config = load_config()
        settings = load_ingest_settings()
        # Check every output location BEFORE anything is created (folders, log, database).
        paths = build_paths(config, create=False)
        db_path = paths.work_dir / "clips.db"
        proxies_dir = paths.work_dir / "proxies"
        runs_dir = paths.work_dir / "runs"
        for output in (*paths.outputs(), db_path, proxies_dir, runs_dir):
            ensure_outside(output, settings.sources)
        # Only the folders ingest writes to.
        for folder in (paths.work_dir, paths.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        setup_logging(paths.log_file)
        code = code_version(config.project_root)
        print(f"Code: {code}")
        log.info("ingest %s started, code %s", " ".join(argv or sys.argv[1:]), code)
        if args.list:
            with ClipIndex(db_path, config.backup_dir) as index:
                print(format_table(index.all()))
            return 0
        zone = ZoneInfo(config.timezone)
        job = "ingest " + " ".join(sys.argv[1:] if argv is None else argv)
        with (
            JobLock(lock_dir(config.project_root, paths.work_dir), job),
            RunRecorder(
                "ingest",
                runs_dir,
                config.project_root,
                ["vienna_daily.ingest", *(sys.argv[1:] if argv is None else argv)],
                lambda: datetime.now(zone),
                databases={"clips.db": db_path},
                tools=("ffprobe", "ffmpeg") if args.proxies else ("ffprobe",),
                version_of=lambda name: tool_version(name),
                exit_codes={SourceChangedError: 2},  # as below; any other error: 1
                code=code,
            ) as run,
        ):
            print(f"Run manifest: {run.path}")
            exit_code = run_scan(
                settings,
                db_path,
                proxies_dir,
                args.proxies,
                zone,
                allow_partial=args.allow_partial,
                prune=args.prune,
                backup_dir=config.backup_dir,
                run=run,
            )
            run.exit_code = exit_code
        return exit_code
    except KeyboardInterrupt:
        print(
            "error: interrupted; the clip in progress is recorded in clips.db "
            f"('{INTERRUPTED_PROBE}' or proxy '{INTERRUPTED_PROXY}')",
            file=sys.stderr,
        )
        return 130
    except SourceChangedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (IngestError, ConfigError, RunManifestError, JobLockError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
