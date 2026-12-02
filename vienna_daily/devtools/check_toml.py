"""Pre-commit check: every given TOML file parses (same check as pre-commit-hooks' check-toml).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.check_toml FILE...

It replaces the upstream hook because Windows Smart App Control blocks that hook's unsigned
check-toml.exe launcher (WinError 4551, 2026-12-02); CLAUDE.md rule 12 says to run tools as
`python -m`. The check itself is unchanged: a file that is not valid TOML fails the commit.
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    failed = 0
    for name in sys.argv[1:] if argv is None else argv:
        try:
            with Path(name).open("rb") as handle:
                tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = 1
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
