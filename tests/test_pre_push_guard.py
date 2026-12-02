"""Tests for vienna_daily.devtools.pre_push_guard (the local 'PRs only' hook)."""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from vienna_daily.devtools import pre_push_guard
from vienna_daily.devtools.pre_push_guard import (
    HOOK,
    MARKER,
    InstallError,
    blocked_refs,
    install,
    main,
)

SHA = "1" * 40
ZERO = "0" * 40


def _line(remote_ref: str, local_ref: str = "refs/heads/feature", local_sha: str = SHA) -> str:
    return f"{local_ref} {local_sha} {remote_ref} {ZERO}\n"


def test_feature_branches_and_tags_are_allowed() -> None:
    lines = [_line("refs/heads/feature"), _line("refs/tags/v0.1.0", "refs/tags/v0.1.0")]
    assert blocked_refs(lines) == []
    assert main(["origin", "url"], stdin=lines) == 0


@pytest.mark.parametrize(
    "lines",
    [
        [_line("refs/heads/main", "refs/heads/main")],  # git push origin main
        [_line("refs/heads/main")],  # git push origin feature:main
        [_line("refs/heads/main", "(delete)", ZERO)],  # git push origin :main
        # main as the second ref (pre-commit's pre-push stage only looks at the first)
        [_line("refs/heads/feature"), _line("refs/heads/main", "refs/heads/main")],
    ],
)
def test_any_push_to_main_is_refused(lines: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert blocked_refs(lines) == ["refs/heads/main"]
    assert main(["origin", "url"], stdin=lines) == 1
    assert "push to refs/heads/main refused" in capsys.readouterr().err


def test_malformed_lines_are_ignored() -> None:
    assert blocked_refs(["", "garbage\n", _line("refs/heads/main") + " extra"]) == []


def test_reads_stdin_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", [_line("refs/heads/main")])
    assert main([]) == 1


def test_install_writes_an_lf_hook_and_a_standalone_copy(tmp_path: Path) -> None:
    hook = install(tmp_path / "hooks")
    assert hook == tmp_path / "hooks" / "pre-push"
    data = hook.read_bytes()
    assert data == HOOK.encode() and b"\r\n" not in data
    assert b'"$(dirname "$0")/pre_push_guard.py"' in data
    copy = tmp_path / "hooks" / "pre_push_guard.py"
    assert copy.read_bytes() == Path(pre_push_guard.__file__).read_bytes()


@pytest.mark.parametrize(("remote_ref", "code"), [("refs/heads/main", 1), ("refs/heads/x", 0)])
def test_installed_copy_runs_without_the_package(
    tmp_path: Path, remote_ref: str, code: int
) -> None:
    """The copy must work on branches that do not contain vienna_daily.devtools."""
    install(tmp_path)
    result = subprocess.run(
        [sys.executable, "-I", str(tmp_path / "pre_push_guard.py"), "origin", "url"],
        input=_line(remote_ref),
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert result.returncode == code, result.stderr


def test_install_never_replaces_a_foreign_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    foreign = tmp_path / "pre-push"
    foreign.write_text("#!/bin/sh\nrun-other-checks\n", encoding="utf-8")
    with pytest.raises(InstallError, match="was not installed by this guard"):
        install(tmp_path)
    assert foreign.read_text(encoding="utf-8") == "#!/bin/sh\nrun-other-checks\n"
    assert not (tmp_path / "pre_push_guard.py").exists()
    monkeypatch.setattr(pre_push_guard, "hooks_dir", lambda: tmp_path)
    assert main(["--install"]) == 1
    assert "Nothing was changed" in capsys.readouterr().err


def test_reinstall_over_its_own_hook(tmp_path: Path) -> None:
    install(tmp_path)
    (tmp_path / "pre-push").write_text(MARKER + "\nold version\n", encoding="utf-8")
    assert install(tmp_path).read_text(encoding="utf-8") == HOOK


def test_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pre_push_guard, "hooks_dir", lambda: tmp_path)
    assert main(["--install"]) == 0
    assert (tmp_path / "pre-push").is_file()
    assert f"Installed {tmp_path / 'pre-push'}" in capsys.readouterr().out


def test_hooks_dir_asks_git(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=".git/hooks\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert pre_push_guard.hooks_dir() == Path(".git/hooks")
    assert calls == [["git", "rev-parse", "--git-path", "hooks"]]


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["pre_push_guard", "origin", "url"])
    monkeypatch.setattr(sys, "stdin", [_line("refs/heads/feature")])
    # Run it fresh, as `python -m` does (avoids runpy's "found in sys.modules" warning).
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.pre_push_guard")
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("vienna_daily.devtools.pre_push_guard", run_name="__main__")
    assert caught.value.code == 0
