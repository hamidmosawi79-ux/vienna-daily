"""Run one long job (e.g. ingest with proxies) detached from any Claude Code or terminal session.

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.run_detached ^
        --worktree D:\\ViennaDaily-wt\\<name> --log D:\\ViennaDaily-wt\\<name>.log ^
        -- vienna_daily.ingest --scan --proxies

The job is started through WMI (Win32_Process.Create), so it is NOT in the caller's process tree:
a session or terminal that ends cannot kill it. While it runs the PC does not sleep. The log
(UTF-8) starts with the worktree's commit SHA and ends with the exit code. The module runs with
the worktree as the current folder, so the worktree's code is imported (see CONTRIBUTING.md,
"Long-running jobs").

This file uses the standard library only and runs itself as a script in the detached process,
so it also works for worktrees whose commit does not contain it.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

LOCK_MODULE = "vienna_daily.core.job_lock"
LOCK_FILE = Path("vienna_daily") / "core" / "job_lock.py"
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def clean_env() -> dict[str, str]:
    """The environment without GIT_* variables: inherited ones (e.g. GIT_DIR or GIT_INDEX_FILE
    inside a git hook) would point git at another repository."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git(worktree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(worktree), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        env=clean_env(),
    ).stdout.strip()


def keep_awake(on: bool) -> None:
    """Block (on=True) or allow (on=False) system sleep for this thread (Windows only)."""
    windll: Any = getattr(ctypes, "windll", None)
    if windll is None:  # not Windows: nothing to do
        return
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
    windll.kernel32.SetThreadExecutionState(flags)


def run_job(
    worktree: Path,
    log: Path,
    module: str,
    args: Sequence[str],
    python: str = sys.executable,
    awake: Callable[[bool], None] | None = None,
) -> int:
    """Run `python -m module args` in `worktree`, logging everything to `log`. Returns its code."""
    awake = awake or keep_awake
    awake(True)
    try:
        with log.open("a", encoding="utf-8") as out:
            try:
                sha = _git(worktree, "rev-parse", "HEAD")
                dirty = bool(_git(worktree, "status", "--porcelain", "--untracked-files=no"))
            except (OSError, subprocess.SubprocessError) as exc:
                out.write(f"started={_now()} worktree={worktree} error=not a git worktree: {exc}\n")
                out.write(f"exit=1 finished={_now()}\n")
                return 1
            out.write(
                f"started={_now()} worktree={worktree} sha={sha} dirty={dirty} "
                f"module={module} args={' '.join(args)} python={python}\n"
            )
            out.flush()
            # The job holds the heavy-job lock of the worktree (core/job_lock); if another
            # heavy job runs, it refuses (exit 1, reason in this log).
            command = [python, "-X", "utf8", "-u", "-m", LOCK_MODULE, "run", "--", module, *args]
            try:
                code = subprocess.run(
                    command,
                    cwd=worktree,
                    stdin=subprocess.DEVNULL,  # a detached job must never wait for input
                    env=clean_env(),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            except OSError as exc:
                out.write(f"error=could not start {python}: {exc}\n")
                code = 1
            out.write(f"exit={code} finished={_now()}\n")
            return code
    finally:
        awake(False)


def wmi_command(worktree: Path, log: Path, module: str, args: Sequence[str], python: str) -> str:
    """The command line the detached process runs (this file as a script, --run mode)."""
    parts = [
        python,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--run",
        "--worktree",
        str(worktree),
        "--log",
        str(log),
        "--",
        module,
        *args,
    ]
    return subprocess.list2cmdline(parts)


def start_detached(command_line: str, cwd: Path, run: Callable[..., Any] = subprocess.run) -> int:
    """Create the process through WMI (outside the caller's process tree). Returns its PID."""

    def ps_quote(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    script = (
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
        f"@{{ CommandLine = {ps_quote(command_line)}; CurrentDirectory = {ps_quote(str(cwd))} }}; "
        "if ($r.ReturnValue -ne 0) { exit [int]$r.ReturnValue }; $r.ProcessId"
    )
    result = run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"WMI could not start the job (code {result.returncode})")
    return int(result.stdout.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.run_detached",
        description="Run `python -m MODULE ARGS` in a git worktree, detached from this session.",
    )
    parser.add_argument("--worktree", type=Path, required=True, help="git worktree to run in")
    parser.add_argument("--log", type=Path, required=True, help="log file (appended, UTF-8)")
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)  # detached side
    parser.add_argument("job", nargs="+", help="MODULE [ARGS...] (put -- before it)")
    ns = parser.parse_args(argv)
    module, args = ns.job[0], ns.job[1:]
    worktree, log = ns.worktree.resolve(), ns.log.resolve()
    if ns.run:
        return run_job(worktree, log, module, args)
    if not worktree.is_dir():
        print(f"error: worktree not found: {worktree}", file=sys.stderr)
        return 1
    if not (worktree / LOCK_FILE).is_file():
        print(
            f"error: {worktree} has no {LOCK_FILE} (an older commit): its job could not hold "
            "the heavy-job lock, so it is not started",
            file=sys.stderr,
        )
        return 1
    command_line = wmi_command(worktree, log, module, args, sys.executable)
    try:
        pid = start_detached(command_line, worktree)
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Started detached job pid={pid}; log: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
