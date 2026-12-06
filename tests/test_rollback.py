"""devtools.rollback: one-command code rollback to a release tag (item 9b).

Git is faked: no test creates a repository or switches a checkout."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from vienna_daily.core.config import Config
from vienna_daily.devtools import rollback
from vienna_daily.devtools.rollback import (
    DATABASES,
    Plan,
    RollbackError,
    apply,
    known_versions,
    make_plan,
)

TAG_COMMIT = "a" * 40


class FakeGit:
    """Answers the git commands rollback uses; records every call."""

    def __init__(
        self,
        tags: Sequence[str] = ("v0.1.0", "v0.2.0"),
        dirty: bool = False,
        branch: str = "main",
        root_files: Sequence[str] = ("pyproject.toml", "requirements.txt"),
        migrations: dict[str, int] | None = None,
    ) -> None:
        self.tags = tags
        self.dirty = dirty
        self.branch = branch
        self.root_files = root_files
        self.migrations = migrations or {}
        self.calls: list[list[str]] = []

    def __call__(self, args: Sequence[str]) -> str:
        args = list(args)
        self.calls.append(args)
        match args:
            case ["tag", "--list", tag]:
                return f"{tag}\n" if tag in self.tags else ""
            case ["rev-parse", ref] if ref.endswith("^{commit}"):
                return TAG_COMMIT + "\n"
            case ["status", "--porcelain", "--untracked-files=no"]:
                return " M vienna_daily/x.py\n" if self.dirty else ""
            case ["rev-parse", "--abbrev-ref", "HEAD"]:
                return self.branch + "\n"
            case ["rev-parse", "HEAD"]:
                return "b" * 40 + "\n"
            case ["ls-tree", "--name-only", _tag]:
                return "\n".join(self.root_files) + "\n"
            case ["ls-tree", "--name-only", _tag, "--", folder]:
                package = folder.removesuffix("/migrations/")
                count = self.migrations.get(package, 0)
                names = [f"{folder}__init__.py"]
                names += [f"{folder}{n:04d}_step_{n}.sql" for n in range(1, count + 1)]
                return "\n".join(names) + "\n"
            case ["switch", "--detach", _tag]:
                return ""
        raise AssertionError(f"unexpected git call: {args}")


CURRENT = {package: database.latest for database, _, package in DATABASES}


def folders(tmp_path: Path) -> dict[str, Path]:
    made = {"store": tmp_path / "store", "work": tmp_path / "work"}
    for folder in made.values():
        folder.mkdir(exist_ok=True)
    return made


def make_db(path: Path, version: int) -> None:
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {version}")
    conn.close()


def test_the_database_list_matches_the_code() -> None:
    # Each package folder really holds that database's migrations (counted like at a tag).
    root = Path(__file__).resolve().parents[1]
    for database, _, package in DATABASES:
        files = (root / package / "migrations").glob("*.sql")
        assert sum(1 for f in files if rollback.MIGRATION_FILE.match(f.name)) == database.latest
    assert {name for _, name, _ in DATABASES} <= {"store", "work"}


def test_a_plan_with_current_databases_is_clean(tmp_path: Path) -> None:
    dirs = folders(tmp_path)
    content, clips, _publish = (database for database, _, _ in DATABASES)
    make_db(dirs["store"] / content.name, content.latest)
    make_db(dirs["work"] / clips.name, clips.latest)
    plan = make_plan(FakeGit(migrations=CURRENT), "v0.2.0", dirs)
    assert plan.commit == TAG_COMMIT and plan.current == "main"
    assert plan.lock_file == "requirements.txt"
    assert plan.problems() == []
    by_name = {db.name: db for db in plan.databases}
    assert by_name["publish.db"].version is None  # not created: never a problem
    lines = rollback.describe(plan)
    assert "not created" in "\n".join(lines) and "TOO NEW" not in "\n".join(lines)


def test_a_database_newer_than_the_tag_blocks_the_rollback(tmp_path: Path) -> None:
    # v0.1.0 has no migrations at all; today's content.db is at v2.
    dirs = folders(tmp_path)
    make_db(dirs["store"] / "content.db", 2)
    plan = make_plan(FakeGit(root_files=("requirements.lock",)), "v0.1.0", dirs)
    assert plan.lock_file == "requirements.lock"
    problem, footer = plan.problems()
    assert "content.db is at schema version 2" in problem and "knows only up to 0" in problem
    assert "precious data: restore a backup" in problem and "Nothing was changed" in footer
    assert "TOO NEW" in "\n".join(rollback.describe(plan))
    git = FakeGit()
    with pytest.raises(RollbackError, match="restore a backup"):
        apply(plan, git, lambda _: 0)
    assert git.calls == []  # nothing switched


def test_a_too_new_work_database_is_called_rebuildable(tmp_path: Path) -> None:
    dirs = folders(tmp_path)
    make_db(dirs["work"] / "clips.db", 1)
    problem, _ = make_plan(FakeGit(), "v0.1.0", dirs).problems()
    assert "clips.db is at schema version 1" in problem and "rebuildable" in problem


@pytest.mark.parametrize(
    "tag",
    [
        "main",
        "v1",
        "v1.2",
        "1.2.3",
        "v1.2.3-rc1",
        "v1.2.3; rm",
        "v1.2.3\n",
        "v\u0661.2.3",  # an Arabic-Indic digit one
    ],
)
def test_only_release_tags_are_accepted(tmp_path: Path, tag: str) -> None:
    with pytest.raises(RollbackError, match="not a release tag"):
        make_plan(FakeGit(), tag, folders(tmp_path))


def test_a_missing_tag_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RollbackError, match=r"No tag v9\.9\.9"):
        make_plan(FakeGit(), "v9.9.9", folders(tmp_path))


def test_uncommitted_changes_are_refused(tmp_path: Path) -> None:
    with pytest.raises(RollbackError, match="uncommitted changes"):
        make_plan(FakeGit(dirty=True), "v0.1.0", folders(tmp_path))


def test_a_detached_head_is_named_by_its_commit(tmp_path: Path) -> None:
    plan = make_plan(FakeGit(branch="HEAD"), "v0.2.0", folders(tmp_path))
    assert plan.current == "b" * 40


def test_a_tag_without_a_lock_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RollbackError, match="no lock file"):
        make_plan(FakeGit(root_files=("pyproject.toml",)), "v0.1.0", folders(tmp_path))


def test_an_unreadable_database_is_refused(tmp_path: Path) -> None:
    dirs = folders(tmp_path)
    (dirs["store"] / "content.db").write_bytes(b"not a database" * 100)
    with pytest.raises(RollbackError, match="cannot read"):
        make_plan(FakeGit(), "v0.1.0", dirs)


def test_known_versions_counts_only_numbered_sql_files() -> None:
    git = FakeGit(migrations={"vienna_daily/content": 2})
    assert known_versions(git, "v0.2.0", "vienna_daily/content") == 2
    assert known_versions(git, "v0.2.0", "vienna_daily/missing") == 0


def plan_for(tmp_path: Path) -> Plan:
    return make_plan(FakeGit(), "v0.2.0", folders(tmp_path))


def test_apply_switches_then_reinstalls_from_the_tags_lock(tmp_path: Path) -> None:
    plan = plan_for(tmp_path)
    git = FakeGit()
    commands: list[list[str]] = []

    def run(args: Sequence[str]) -> int:
        commands.append(list(args))
        return 0

    apply(plan, git, run, python="py")
    assert git.calls == [["switch", "--detach", TAG_COMMIT]]
    assert commands == [["py", "-m", "pip", "install", "-c", "requirements.txt", "-e", ".[dev]"]]


def test_a_failed_reinstall_says_how_to_repeat_it(tmp_path: Path) -> None:
    with pytest.raises(RollbackError, match=r"reinstall failed\. Run it again: py -m pip"):
        apply(plan_for(tmp_path), FakeGit(), lambda _: 1, python="py")
    with pytest.raises(RollbackError, match="go back: git switch main"):
        apply(plan_for(tmp_path), FakeGit(), lambda _: 1, python="py")


def config_for(tmp_path: Path) -> Config:
    dirs = folders(tmp_path)
    return Config(
        project_root=tmp_path,
        data_dir=tmp_path,
        work_dir=dirs["work"],
        store_dir=dirs["store"],
        output_dir=tmp_path / "out",
        timezone="Europe/Vienna",
    )


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config = config_for(tmp_path)
    monkeypatch.setattr(rollback, "load_config", lambda: config)
    monkeypatch.setattr(rollback, "in_project_venv", lambda root: root == tmp_path)
    return tmp_path


def test_in_project_venv(tmp_path: Path) -> None:
    assert rollback.in_project_venv(tmp_path, str(tmp_path / ".venv"))
    assert not rollback.in_project_venv(tmp_path, str(tmp_path / "other"))


def test_cli_apply_needs_the_project_venv(
    cli: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(rollback, "in_project_venv", lambda root: False)
    git = FakeGit()
    assert rollback.main(["v0.2.0", "--apply"], git, lambda _: 0) == 1
    assert ["switch", "--detach", TAG_COMMIT] not in git.calls
    assert "project's .venv Python" in capsys.readouterr().err


def test_cli_dry_run_changes_nothing(cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    git = FakeGit()
    assert rollback.main(["v0.2.0"], git, lambda _: pytest.fail("must not run")) == 0
    assert ["switch", "--detach", TAG_COMMIT] not in git.calls
    assert "Dry run: nothing changed" in capsys.readouterr().out


def test_cli_apply_rolls_back_and_says_how_to_return(
    cli: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git = FakeGit(branch="item-x")
    assert rollback.main(["v0.2.0", "--apply"], git, lambda _: 0) == 0
    assert ["switch", "--detach", TAG_COMMIT] in git.calls
    out = capsys.readouterr().out
    assert "ROLLED BACK to v0.2.0" in out and "git switch item-x" in out


def test_cli_refuses_a_too_new_database(cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_db(cli / "store" / "content.db", 2)
    git = FakeGit()
    assert rollback.main(["v0.1.0", "--apply"], git, lambda _: 0) == 1
    assert ["switch", "--detach", TAG_COMMIT] not in git.calls
    assert "content.db is at schema version 2" in capsys.readouterr().err


def test_cli_reports_errors(cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert rollback.main(["v9.9.9"], FakeGit(), lambda _: 0) == 1
    assert "error: No tag v9.9.9" in capsys.readouterr().err


def test_the_real_runners_use_the_project_folder(tmp_path: Path) -> None:
    # Only commands that touch no repository (a test may run inside a git hook).
    assert rollback.git_in(tmp_path)(["--version"]).startswith("git version")
    with pytest.raises(RollbackError, match="git no-such-command failed"):
        rollback.git_in(tmp_path)(["no-such-command"])
    assert rollback.command_in(tmp_path)(["git", "--version"]) == 0


def git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No GIT_* from a surrounding hook; a fixed identity for the throwaway repository."""
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)


def test_against_a_real_throwaway_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A tiny repository in tmp_path (never the project's): checks the git commands FakeGit
    # imitates, a same-named branch, a package missing at the tag, and the switch itself.
    git_env(monkeypatch)
    repo = tmp_path / "repo"
    (repo / "vienna_daily" / "content" / "migrations").mkdir(parents=True)
    (repo / "vienna_daily" / "content" / "migrations" / "0001_baseline.sql").write_text("-- 1\n")
    (repo / "vienna_daily" / "content" / "migrations" / "__init__.py").write_text("")
    (repo / "requirements.lock").write_text("pyyaml==6.0.4\n")
    git = rollback.git_in(repo)
    git(["init", "-q", "-b", "main"])
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    git(["add", "-A"])
    git([*identity, "commit", "-q", "-m", "v1"])
    git(["tag", "v1.0.0"])
    git(["branch", "v1.0.0"])  # same name as the tag: the tag must win, without a warning
    (repo / "vienna_daily" / "content" / "migrations" / "0002_more.sql").write_text("-- 2\n")
    git(["add", "-A"])
    git([*identity, "commit", "-q", "-m", "v2"])

    dirs = folders(tmp_path)
    make_db(dirs["store"] / "content.db", 1)
    plan = make_plan(git, "v1.0.0", dirs)
    assert plan.current == "main" and plan.lock_file == "requirements.lock"
    by_name = {db.name: db for db in plan.databases}
    assert by_name["content.db"].known_at_tag == 1 and not by_name["content.db"].too_new
    assert by_name["clips.db"].known_at_tag == 0  # vienna_daily/ingest missing at the tag
    with pytest.raises(RollbackError, match=r"No tag v9\.9\.9"):
        make_plan(git, "v9.9.9", dirs)

    apply(plan, git, lambda _: 0, python="py")
    assert git(["rev-parse", "HEAD"]).strip() == plan.commit
    assert not (repo / "vienna_daily" / "content" / "migrations" / "0002_more.sql").exists()
