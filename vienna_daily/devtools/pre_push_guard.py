"""Git pre-push guard: refuse every push that would update or delete `main` (PRs only).

GitHub branch protection is not available for this repository (private, free plan), so this
local hook stands in for it (see CONTRIBUTING.md). Git passes one line per ref on stdin:

    <local ref> <local sha> <remote ref> <remote sha>

Every line is checked (pre-commit's own pre-push stage looks only at the first ref and skips
pushes whose commits are already on the remote, e.g. `git push origin feature:main`).
Tags and feature branches are allowed.

Install once per clone (run from the project root):

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.pre_push_guard --install

--install copies this file (standard library only) next to the hook, so the guard works the
same on every branch, including branches that do not contain this module.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

PROTECTED = ("refs/heads/main",)
GUARD_COPY = "pre_push_guard.py"

# Git for Windows runs hooks with its own sh from the repository root; `exec` hands stdin
# (the ref lines) to Python. A missing venv or copy makes the push fail (fail closed).
HOOK = f"""#!/bin/sh
# Installed by: python -m vienna_daily.devtools.pre_push_guard --install
# Blocks pushes to main (PRs only, see CONTRIBUTING.md). Never bypass with --no-verify.
exec ./.venv/Scripts/python.exe "$(dirname "$0")/{GUARD_COPY}" "$@"
"""


def blocked_refs(lines: Iterable[str]) -> list[str]:
    """The protected remote refs that these pre-push lines would update or delete."""
    blocked = []
    for line in lines:
        parts = line.split()
        if len(parts) != 4:
            continue
        remote_ref = parts[2]
        if remote_ref in PROTECTED and remote_ref not in blocked:
            blocked.append(remote_ref)
    return blocked


def hooks_dir() -> Path:
    """The repository's hooks folder (respects core.hooksPath and worktrees)."""
    result = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(result.stdout.strip())


def install(target: Path) -> Path:
    """Write the pre-push hook and a copy of this guard into `target` (a hooks folder).

    Returns the hook path."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__), target / GUARD_COPY)
    hook = target / "pre-push"
    hook.write_text(HOOK, encoding="utf-8", newline="\n")
    hook.chmod(0o755)
    return hook


def main(argv: Sequence[str] | None = None, stdin: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.pre_push_guard",
        description="Git pre-push hook that refuses pushes to main.",
    )
    parser.add_argument("--install", action="store_true", help="install the pre-push hook")
    parser.add_argument("remote", nargs="?", help="(from git) remote name")
    parser.add_argument("url", nargs="?", help="(from git) remote URL")
    args = parser.parse_args(argv)

    if args.install:
        print(f"Installed {install(hooks_dir())}")
        return 0

    blocked = blocked_refs(stdin if stdin is not None else sys.stdin)
    if blocked:
        print(
            f"error: push to {', '.join(blocked)} refused. main changes only through a pull "
            "request with green CI (see CONTRIBUTING.md). Push a feature branch instead.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
