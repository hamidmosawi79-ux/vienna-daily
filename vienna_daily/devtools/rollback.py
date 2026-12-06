"""Roll the code back to a release tag in one command (Stage 5.5 item 9b).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.rollback v0.1.0           # plan + checks
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.rollback v0.1.0 --apply   # roll back

Rolls back the CODE only: `git switch --detach <tag>`, then reinstalls .venv from that tag's
own lock file (requirements.txt, or requirements.lock before item 8). Data is never touched.

It refuses, and changes nothing, when:
- the tag is not a release tag (vX.Y.Z) or does not exist;
- tracked files have uncommitted changes (commit or stash them first);
- a database is at a newer schema version than the code at the tag knows. Old code must never
  run on a schema it does not know (v0.1.0 does not even check the version). Going back past
  a migration means restoring the pre-migration backup, by hand, with restore_db
  (docs/EXTENDING.md "Roll back a release").

Back to the latest code: `git switch main`, then reinstall with
`pip install -c requirements.txt -e ".[dev]"` (printed after --apply).
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from vienna_daily.content.store import DATABASE as CONTENT_DB
from vienna_daily.core import ConfigError, load_config
from vienna_daily.core.migrations import Database, read_only_uri
from vienna_daily.ingest.index import DATABASE as CLIPS_DB
from vienna_daily.publish.log import DATABASE as PUBLISH_DB

TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+")  # used with fullmatch
MIGRATION_FILE = re.compile(r"^\d{4}_[a-z0-9_]+\.sql$")
LOCK_FILES = ("requirements.txt", "requirements.lock")  # newest name first

# Every database: (definition, "store" or "work", the package folder with its migrations/).
DATABASES: tuple[tuple[Database, str, str], ...] = (
    (CONTENT_DB, "store", "vienna_daily/content"),
    (CLIPS_DB, "work", "vienna_daily/ingest"),
    (PUBLISH_DB, "store", "vienna_daily/publish"),
)

Git = Callable[[Sequence[str]], str]  # runs git with these arguments, returns stdout
Run = Callable[[Sequence[str]], int]  # runs a command, returns its exit code


class RollbackError(Exception):
    """The rollback refused or stopped; the message says what was (not) changed."""


@dataclass(frozen=True)
class DatabaseState:
    name: str
    folder: str  # "store" (precious) or "work" (rebuildable)
    path: Path
    version: int | None  # None: the file does not exist
    known_at_tag: int

    @property
    def too_new(self) -> bool:
        return self.version is not None and self.version > self.known_at_tag


@dataclass(frozen=True)
class Plan:
    tag: str
    commit: str  # the tag's commit
    current: str  # where HEAD is now: branch name, or a commit id when detached
    lock_file: str
    databases: tuple[DatabaseState, ...]

    def problems(self) -> list[str]:
        """Why the rollback must not run (empty: it may). Data is never changed here."""
        found = [
            f"{db.name} is at schema version {db.version}, but the code at {self.tag} knows "
            f"only up to {db.known_at_tag} ({db.path}). " + _remedy(db)
            for db in self.databases
            if db.too_new
        ]
        if found:
            found.append('Nothing was changed. See docs/EXTENDING.md, "Roll back a release".')
        return found


def _remedy(db: DatabaseState) -> str:
    if db.folder == "work":
        return "It is rebuildable: move it aside by hand and let the old code rebuild it."
    return "It holds precious data: restore a backup made before that migration first."


def git_in(root: Path) -> Git:
    """A Git runner for the repository at `root`."""

    def run_git(args: Sequence[str]) -> str:
        return _git(root, args)

    return run_git


def command_in(root: Path) -> Run:
    """A Run for commands started in `root` (pip install -e . needs the project folder)."""

    def run_command(args: Sequence[str]) -> int:
        return subprocess.run(list(args), cwd=root, check=False).returncode

    return run_command


def _git(root: Path, args: Sequence[str]) -> str:
    # No inherited GIT_* variables (a git hook's GIT_DIR would point elsewhere), no stdin and
    # GIT_ASK_YESNO=false: a "Should I try again? (y/n)" prompt cannot hang hidden.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_ASK_YESNO"] = "false"
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        raise RollbackError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def known_versions(git: Git, tag: str, package: str) -> int:
    """How many migrations the code at `tag` has for `package` (0: none, as in v0.1.0)."""
    # An empty listing (no error) if the folder or the whole package is missing at the tag.
    ref = f"refs/tags/{tag}"
    files = git(["ls-tree", "--name-only", ref, "--", f"{package}/migrations/"]).split()
    return sum(1 for path in files if MIGRATION_FILE.match(path.rsplit("/", 1)[-1]))


def schema_version(path: Path) -> int | None:
    """PRAGMA user_version, read only; None if the file does not exist."""
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(read_only_uri(path), uri=True)
        try:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise RollbackError(f"cannot read {path}: {exc}; nothing was changed") from exc


def make_plan(git: Git, tag: str, folders: dict[str, Path]) -> Plan:
    """Check everything and describe the rollback. Reads only; changes nothing."""
    if not TAG.fullmatch(tag):
        raise RollbackError(f"{tag!r} is not a release tag (vX.Y.Z); nothing was changed")
    if tag not in git(["tag", "--list", tag]).split():
        raise RollbackError(f"No tag {tag} in this repository; nothing was changed")
    ref = f"refs/tags/{tag}"  # never a branch of the same name
    commit = git(["rev-parse", f"{ref}^{{commit}}"]).strip()
    if git(["status", "--porcelain", "--untracked-files=no"]).strip():
        raise RollbackError(
            "Tracked files have uncommitted changes; commit or stash them first. "
            "Nothing was changed."
        )
    current = git(["rev-parse", "--abbrev-ref", "HEAD"]).strip()
    if current == "HEAD":
        current = git(["rev-parse", "HEAD"]).strip()
    files = git(["ls-tree", "--name-only", ref]).split()
    lock_file = next((name for name in LOCK_FILES if name in files), None)
    if lock_file is None:
        raise RollbackError(f"{tag} has no lock file ({', '.join(LOCK_FILES)}); nothing changed")
    databases = tuple(
        DatabaseState(
            name=database.name,
            folder=folder,
            path=folders[folder] / database.name,
            version=schema_version(folders[folder] / database.name),
            known_at_tag=known_versions(git, tag, package),
        )
        for database, folder, package in DATABASES
    )
    return Plan(tag, commit, current, lock_file, databases)


def apply(plan: Plan, git: Git, run: Run, python: str = sys.executable) -> None:
    """Switch the checkout to the tag, then reinstall .venv from the tag's lock file."""
    problems = plan.problems()
    if problems:
        raise RollbackError("\n".join(problems))
    git(["switch", "--detach", plan.commit])
    install = [python, "-m", "pip", "install", "-c", plan.lock_file, "-e", ".[dev]"]
    if run(install) != 0:
        raise RollbackError(
            f"The code is at {plan.tag}, but the reinstall failed. Run it again: "
            f"{' '.join(install)} (or go back: git switch {plan.current})"
        )


def in_project_venv(root: Path, prefix: str = sys.prefix) -> bool:
    """True if this Python is the project's .venv (the reinstall must go there)."""
    return Path(prefix).resolve() == (root / ".venv").resolve()


def describe(plan: Plan) -> list[str]:
    lines = [
        f"roll back to {plan.tag} ({plan.commit[:12]}), now at {plan.current}",
        f"reinstall .venv from {plan.tag}:{plan.lock_file}",
    ]
    for db in plan.databases:
        version = "not created" if db.version is None else f"schema v{db.version}"
        verdict = "TOO NEW" if db.too_new else "ok"
        lines.append(
            f"  {db.name}: {version}; {plan.tag} knows up to v{db.known_at_tag}: {verdict}"
        )
    return lines


def main(argv: Sequence[str] | None = None, git: Git | None = None, run: Run | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.rollback",
        description="Roll the code back to a release tag (data is never touched).",
    )
    parser.add_argument("tag", help="release tag, e.g. v0.1.0")
    parser.add_argument("--apply", action="store_true", help="roll back (default: plan only)")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        git = git or git_in(config.project_root)
        run = run or command_in(config.project_root)
        folders = {"store": config.store_dir, "work": config.work_dir}
        plan = make_plan(git, args.tag, folders)
        for line in describe(plan):
            print(line)
        problems = plan.problems()
        if problems:
            raise RollbackError("\n".join(problems))
        if not args.apply:
            print("Dry run: nothing changed. --apply rolls back.")
            return 0
        if not in_project_venv(config.project_root):
            raise RollbackError(
                f"Run this with the project's .venv Python, not {sys.executable}: the "
                "reinstall must go into .venv. Nothing was changed."
            )
        apply(plan, git, run)
    except (RollbackError, ConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"ROLLED BACK to {plan.tag}. Back to the latest code:")
    print(f"  git switch {plan.current}")
    print('  .venv\\Scripts\\python.exe -m pip install -c requirements.txt -e ".[dev]"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
