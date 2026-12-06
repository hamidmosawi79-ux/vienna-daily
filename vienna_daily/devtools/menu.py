"""The launcher menu for Hamid: every common task by number, no commands to remember.

    vienna.bat   (in the project folder; it starts this module with the project's .venv)

Rules:
- Every action prints the exact command before it runs and its exit code after.
- Errors are shown in plain words; the traceback goes to data/output/logs/menu.log.
- Heavy actions (ingest, facts, backup, restore, tests, update, rollback, migrations) hold
  <work_dir>/menu-job.lock, so two menus never run two heavy jobs at once, and none starts
  while a publish holds publish.lock. A lock whose process is gone is taken over (logged).
- Risky actions need the exact word shown typed back (anything else: nothing runs);
  rollback --apply and migrate_db --apply also take a fresh store backup first.
- Restore goes only into a NEW, empty folder, never into data/store.
- Group 6 (later stages) lists only the stages whose command exists. Publish is never run
  with anything that bypasses dry_run or the real_publish flag.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.publish.lock import LOCK_NAME as PUBLISH_LOCK
from vienna_daily.publish.lock import lock_state, pid_alive

log = logging.getLogger("vienna_daily.devtools.menu")
LOCK_NAME = "menu-job.lock"
BACKUP_PREFIXES = ("store-files-", "db-")  # devtools/store_files, devtools/backup_db
TAG = re.compile(r"^v\d+\.\d+\.\d+$")
# Later stages: shown in group 6 only when `python -m <module>` exists. Each stage's own PR
# adds its entries (publish: never with an option that bypasses dry_run / real_publish).
LATER_STAGES = (("Scenes", "vienna_daily.scenes"), ("Render", "vienna_daily.render"))


class MenuError(Exception):
    """A plain-words reason why an action did not run."""


class Screen(Protocol):
    def ask(self, prompt: str) -> str: ...
    def say(self, text: str = "") -> None: ...


class Console:
    def ask(self, prompt: str) -> str:
        return input(prompt)

    def say(self, text: str = "") -> None:
        print(text, flush=True)


Run = Callable[[Sequence[str]], int]  # run a command in the project folder, return exit code
Git = Callable[[Sequence[str]], "str | None"]  # git <args> output (stripped); None if git fails


@dataclass
class Context:
    root: Path
    python: str
    work_dir: Path
    store_dir: Path
    backup_dir: Path | None
    log_file: Path
    screen: Screen
    run: Run
    git: Git
    flags_on: Callable[[], tuple[str, ...]]
    module_exists: Callable[[str], bool]
    today: Callable[[], date] = date.today
    alive: Callable[[int], bool] = pid_alive
    pid: int = field(default_factory=os.getpid)

    def py(self, *args: str) -> list[str]:
        return [self.python, *args]


@dataclass(frozen=True)
class Action:
    group: str
    label: str
    handler: Callable[[Context], None]
    heavy: bool = False


# --------------------------------------------------------------------------- running


def shown(command: Sequence[str], root: Path) -> str:
    """The command as the user would type it in the project folder."""
    parts = []
    for part in command:
        with contextlib.suppress(ValueError):
            part = str(Path(part).relative_to(root)) if Path(part).is_absolute() else part
        parts.append(part)
    return subprocess.list2cmdline(parts)


def execute(ctx: Context, command: Sequence[str]) -> int:
    ctx.screen.say(f"> {shown(command, ctx.root)}")
    code = ctx.run(command)
    ctx.screen.say(f"Exit code: {code}" + (" (OK)" if code == 0 else " (FAILED)"))
    return code


def run_all(ctx: Context, commands: Sequence[Sequence[str]]) -> bool:
    """Run commands in order; stop at the first one that fails."""
    for command in commands:
        if execute(ctx, command) != 0:
            ctx.screen.say("Stopped: the step above failed; nothing after it was run.")
            return False
    return True


def typed(ctx: Context, word: str, what: str) -> bool:
    """True only if the user types `word` exactly."""
    answer = ctx.screen.ask(f"{what}\nType {word} to continue (anything else cancels): ")
    if answer.strip() != word:
        ctx.screen.say("Cancelled: nothing was run.")
        return False
    return True


def ask_date(ctx: Context, default: date | None = None) -> str:
    hint = f" [{default.isoformat()}]" if default else ""
    text = ctx.screen.ask(f"Date (YYYY-MM-DD){hint}: ").strip()
    if not text and default:
        return default.isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise MenuError(f"'{text}' is not a date like 2026-12-31") from None


# ------------------------------------------------------------------------------ lock


@contextlib.contextmanager
def job_lock(ctx: Context) -> Iterator[None]:
    """One heavy job at a time (see the module docstring)."""
    publish = lock_state(ctx.store_dir / PUBLISH_LOCK, ctx.alive)
    if publish.status != "free":
        raise MenuError(f"publish.lock is {publish.status} ({publish.detail}); doctor shows it.")
    path = ctx.work_dir / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # The lock appears with its content in one step (a hard link to a finished temp file), so
    # another menu never sees it empty.
    temp = path.with_name(f"{LOCK_NAME}.{ctx.pid}.tmp")
    temp.write_text(json.dumps({"pid": ctx.pid}), encoding="utf-8")
    try:
        if not _link(temp, path):
            owner = _owner(path)
            if owner is not None and ctx.alive(owner):
                raise MenuError(
                    f"Another menu is running a job (process {owner}); wait until it ends."
                )
            log.warning("Taking over %s from process %s, which is gone", path, owner)
            if _owner(path) == owner:  # not replaced by another menu meanwhile
                path.unlink(missing_ok=True)
            if not _link(temp, path):
                raise MenuError("Another menu has just started a job; wait until it ends.")
    finally:
        temp.unlink(missing_ok=True)
    try:
        yield
    finally:
        if _owner(path) == ctx.pid:
            path.unlink(missing_ok=True)


def _link(temp: Path, path: Path) -> bool:
    try:
        os.link(temp, path)
    except FileExistsError:
        return False
    return True


def _owner(path: Path) -> int | None:
    try:
        pid = json.loads(path.read_text(encoding="utf-8"))["pid"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return pid if isinstance(pid, int) else None


# --------------------------------------------------------------------------- actions


def health_doctor(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.doctor"))


def health_version(ctx: Context) -> None:
    import vienna_daily

    branch = ctx.git(["branch", "--show-current"]) or "(none: a detached checkout)"
    commit = ctx.git(["rev-parse", "--short", "HEAD"]) or "unknown"
    dirty = " + uncommitted changes" if ctx.git(["status", "--porcelain"]) else ""
    ctx.screen.say(f"Version {vienna_daily.__version__}, branch {branch}, commit {commit}{dirty}")
    flags = ctx.flags_on()
    ctx.screen.say(f"Flags on: {', '.join(flags) if flags else 'none'}")


def footage_scan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--scan"))


def footage_list(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--list"))


def footage_proxies(ctx: Context) -> None:
    ctx.screen.say("Builds missing or outdated proxies (a full rebuild takes about 15 minutes).")
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--scan", "--proxies"))


def fact_make(ctx: Context) -> None:
    day = ask_date(ctx, ctx.today())
    if typed(ctx, "yes", f"Making the fact for {day} uses Gemini and costs tokens."):
        execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", "--date", day))


def fact_pending(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", "--pending"))


def fact_review(ctx: Context) -> None:
    day = ask_date(ctx)
    choice = ctx.screen.ask("a = approve, r = reject, anything else = cancel: ").strip().lower()
    flag = {"a": "--approve", "r": "--reject"}.get(choice)
    if flag is None:
        ctx.screen.say("Cancelled: nothing was run.")
        return
    execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", flag, day))


def backup_commands(ctx: Context) -> list[list[str]]:
    """The full backup: the files of data/store, then the databases (both verified)."""
    return [
        ctx.py("-m", "vienna_daily.devtools.store_files", "backup"),
        ctx.py("-m", "vienna_daily.devtools.backup_db"),
    ]


def safety_backup(ctx: Context) -> None:
    ctx.screen.say(
        "Copies the fact files and run records (data/store runs/, content/) and the databases "
        "(content.db, publish.db, clips.db) to the backup folder and checks every copy."
    )
    # Both run even if the first fails: they are independent (before rollback / migrate, a
    # failed backup stops everything instead: run_all).
    codes = [execute(ctx, command) for command in backup_commands(ctx)]
    if any(codes):
        ctx.screen.say("The backup is NOT complete: see the failed step above.")


def backups(ctx: Context) -> list[Path]:
    if ctx.backup_dir is None:
        raise MenuError("No backup folder is set (paths.backup_dir in config/settings.yaml).")
    if not ctx.backup_dir.is_dir():
        return []
    return sorted(
        p
        for p in ctx.backup_dir.iterdir()
        if p.is_dir()
        and p.name.startswith(BACKUP_PREFIXES)
        and not p.name.endswith(".incomplete")  # an unfinished backup
    )


def safety_list(ctx: Context) -> None:
    found = backups(ctx)
    ctx.screen.say(f"Backups in {ctx.backup_dir}: {len(found)}")
    for number, folder in enumerate(found, 1):
        ctx.screen.say(f"  {number:>2}  {folder.name}")


def safety_restore(ctx: Context) -> None:
    found = backups(ctx)
    if not found:
        raise MenuError("There is no backup to restore.")
    safety_list(ctx)
    text = ctx.screen.ask("Number of the backup to restore: ").strip()
    if not text.isdigit() or not 1 <= int(text) <= len(found):
        raise MenuError(f"'{text}' is not a number from the list")
    source = found[int(text) - 1]
    dest = Path(ctx.screen.ask("Restore into this NEW folder (full path): ").strip().strip('"'))
    if not dest.is_absolute():
        raise MenuError("Please give a full path, e.g. D:\\ViennaDaily-restore")
    resolved, store = dest.resolve(), ctx.store_dir.resolve()
    if resolved == store or store in resolved.parents or resolved in store.parents:
        raise MenuError("Restore never goes into (or around) data/store; choose a new folder.")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise MenuError(f"{dest} is not a new, empty folder.")
    if source.name.startswith("db-"):
        databases = sorted(source.glob("*.db"))
        if len(databases) != 1:
            raise MenuError(f"{source.name} should hold exactly one .db file; it is not restored.")
        command = ctx.py(
            "-m",
            "vienna_daily.devtools.restore_db",
            str(databases[0]),
            str(dest / databases[0].name),
        )
    else:
        command = ctx.py(
            "-m", "vienna_daily.devtools.store_files", "restore", str(source), str(dest)
        )
    if typed(ctx, "RESTORE", f"Restore {source.name} into {dest}."):
        execute(ctx, command)


def maint_tests(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "pytest"))


def maint_update(ctx: Context) -> None:
    branch = ctx.git(["branch", "--show-current"])
    if branch is None:
        raise MenuError("git does not answer here (is git installed?); nothing was changed.")
    if branch != "main":
        raise MenuError(f"Update runs only on main; this folder is on '{branch or 'no branch'}'.")
    status = ctx.git(["status", "--porcelain"])
    if status is None:
        raise MenuError("git status failed (e.g. a leftover .git/index.lock); nothing was changed.")
    if status:
        raise MenuError("Update needs a clean folder: there are uncommitted changes.")
    run_all(
        ctx,
        [
            ["git", "pull", "--ff-only"],
            ctx.py("-m", "pip", "install", "-c", "requirements.txt", "-e", ".[dev]"),
            ctx.py("-m", "vienna_daily.devtools.doctor"),
        ],
    )


def ask_tag(ctx: Context) -> str:
    tag = ctx.screen.ask("Release tag (e.g. v0.2.0): ").strip()
    if not TAG.match(tag):
        raise MenuError(f"'{tag}' is not a release tag like v0.2.0")
    return tag


def maint_rollback_plan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.rollback", ask_tag(ctx)))


def maint_rollback_apply(ctx: Context) -> None:
    tag = ask_tag(ctx)
    if execute(ctx, ctx.py("-m", "vienna_daily.devtools.rollback", tag)) != 0:
        raise MenuError("The rollback plan refused; nothing was changed.")
    if typed(
        ctx,
        tag,
        f"This switches the project to {tag}; a fresh backup (files + databases) is made first.",
    ):
        run_all(
            ctx,
            [*backup_commands(ctx), ctx.py("-m", "vienna_daily.devtools.rollback", tag, "--apply")],
        )


def maint_migrate_plan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.migrate_db"))


def maint_migrate_apply(ctx: Context) -> None:
    if execute(ctx, ctx.py("-m", "vienna_daily.devtools.migrate_db")) != 0:
        raise MenuError("The migration plan failed; nothing was changed.")
    if typed(
        ctx,
        "MIGRATE",
        "This migrates the real databases; a fresh backup (files + databases) is made first.",
    ):
        run_all(
            ctx,
            [*backup_commands(ctx), ctx.py("-m", "vienna_daily.devtools.migrate_db", "--apply")],
        )


def shortcut_command(root: Path) -> list[str]:
    def quoted(value: object) -> str:  # a PowerShell single-quoted string
        return "'" + str(value).replace("'", "''") + "'"

    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut("
        "[Environment]::GetFolderPath('Desktop') + '\\Vienna Daily.lnk'); "
        f"$s.TargetPath = {quoted(root / 'vienna.bat')}; "
        f"$s.WorkingDirectory = {quoted(root)}; $s.Save()"
    )
    return ["powershell", "-NoProfile", "-Command", script]


def maint_shortcut(ctx: Context) -> None:
    answer = ctx.screen.ask("Put a 'Vienna Daily' shortcut on the desktop? (y/N): ")
    if answer.strip().lower() == "y":
        execute(ctx, shortcut_command(ctx.root))
    else:
        ctx.screen.say("Cancelled: nothing was run.")


def later_stage(module: str) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        execute(ctx, ctx.py("-m", module))

    return run


def actions(ctx: Context) -> list[Action]:
    found = [
        Action("1 Health", "Check the setup (doctor)", health_doctor),
        Action("1 Health", "Version, branch, commit, flags that are on", health_version),
        Action("2 Footage", "Scan the footage folder", footage_scan, heavy=True),
        Action("2 Footage", "List the clips", footage_list),
        Action("2 Footage", "Build / refresh proxies", footage_proxies, heavy=True),
        Action(
            "3 Daily fact", "Make a fact for a date (Gemini, costs tokens)", fact_make, heavy=True
        ),
        Action("3 Daily fact", "List facts waiting for review", fact_pending),
        Action("3 Daily fact", "Approve or reject a fact", fact_review, heavy=True),
        Action(
            "4 Safety",
            "Back up data/store + databases (and check the copies)",
            safety_backup,
            heavy=True,
        ),
        Action("4 Safety", "List backups", safety_list),
        Action("4 Safety", "Restore a backup into a NEW folder", safety_restore, heavy=True),
        Action("5 Maintenance", "Run the tests", maint_tests, heavy=True),
        Action(
            "5 Maintenance", "Update (main only: pull, reinstall, doctor)", maint_update, heavy=True
        ),
        Action("5 Maintenance", "Rollback: show the plan for a release", maint_rollback_plan),
        Action("5 Maintenance", "Rollback: APPLY (backup first)", maint_rollback_apply, heavy=True),
        Action("5 Maintenance", "Database migration: show the plan", maint_migrate_plan),
        Action(
            "5 Maintenance",
            "Database migration: APPLY (backup first)",
            maint_migrate_apply,
            heavy=True,
        ),
        Action("5 Maintenance", "Create a desktop shortcut", maint_shortcut),
    ]
    for name, module in LATER_STAGES:
        if ctx.module_exists(f"{module}.__main__"):
            found.append(Action("6 Later stages", name, later_stage(module), heavy=True))
    return found


# ------------------------------------------------------------------------------ menu


def render(ctx: Context, items: Sequence[Action]) -> str:
    branch = ctx.git(["branch", "--show-current"]) or "detached"
    commit = ctx.git(["rev-parse", "--short", "HEAD"]) or "?"
    lines = ["", f"=== Vienna Daily ({branch} @ {commit}) ==="]
    group = ""
    for number, item in enumerate(items, 1):
        if item.group != group:
            group = item.group
            lines.append(f" {group[2:]}")
        lines.append(f"   {number:>2}  {item.label}")
    lines.append("    0  Exit")
    return "\n".join(lines)


def choose(text: str, count: int) -> int | None:
    """The chosen item number (0 = exit), or None if `text` is not one of them."""
    text = text.strip()
    if not text.isdigit():
        return None
    number = int(text)
    return number if 0 <= number <= count else None


def perform(ctx: Context, item: Action) -> None:
    """Run one action; any error is shown in plain words and logged with its traceback."""
    try:
        if item.heavy:
            with job_lock(ctx):
                item.handler(ctx)
        else:
            item.handler(ctx)
    except MenuError as exc:
        ctx.screen.say(f"Not done: {exc}")
    except KeyboardInterrupt:
        ctx.screen.say("Stopped (Ctrl+C).")
    except Exception as exc:  # the menu must survive any action's error
        _log_traceback(ctx.log_file)
        ctx.screen.say(f"Something went wrong: {exc}. Details are in {ctx.log_file}.")


def _log_traceback(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc() + "\n")


def loop(ctx: Context) -> int:
    items = actions(ctx)
    while True:
        ctx.screen.say(render(ctx, items))
        try:
            answer = ctx.screen.ask("Choose a number: ")
        except (EOFError, KeyboardInterrupt):
            return 0
        number = choose(answer, len(items))
        if number is None:
            ctx.screen.say(f"Please type a number from 0 to {len(items)}.")
            continue
        if number == 0:
            return 0
        item = items[number - 1]
        ctx.screen.say(f"\n--- {item.label} ---")
        perform(ctx, item)
        try:
            ctx.screen.ask("\nPress Enter to return to the menu...")
        except (EOFError, KeyboardInterrupt):
            return 0


def _run_in(root: Path) -> Run:
    def run(command: Sequence[str]) -> int:
        try:
            return subprocess.run(list(command), cwd=root, check=False).returncode
        except OSError as exc:
            raise MenuError(f"could not start {command[0]}: {exc}") from exc

    return run


def _git_in(root: Path) -> Git:
    def git(args: Sequence[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=False
            )
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    return git


def module_exists(name: str) -> bool:
    """Whether `python -m`-able module `name` exists (a missing parent package: False)."""
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def build_context(screen: Screen | None = None) -> Context:
    from vienna_daily.core.config import load_config
    from vienna_daily.core.flags import load_flags
    from vienna_daily.core.paths import build_paths

    config = load_config()
    paths = build_paths(config, create=False)
    root = config.project_root
    return Context(
        root=root,
        python=sys.executable,
        work_dir=paths.work_dir,
        store_dir=paths.store_dir,
        backup_dir=config.backup_dir,
        log_file=paths.output_dir / "logs" / "menu.log",
        screen=screen or Console(),
        run=_run_in(root),
        git=_git_in(root),
        flags_on=lambda: load_flags().on(),
        module_exists=module_exists,
    )


def main(argv: Sequence[str] | None = None) -> int:
    screen = Console()
    try:
        ctx = build_context(screen)
    except Exception as exc:  # shown in plain words, details in the log
        _log_traceback(PROJECT_ROOT / "data" / "output" / "logs" / "menu.log")
        screen.say(f"The menu cannot start: {exc}")
        return 1
    return loop(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
