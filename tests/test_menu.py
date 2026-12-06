"""devtools.menu: Hamid's launcher menu. Screen, commands and git are faked; nothing real runs."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.core.job_lock import LOCK_NAME, TOKEN_ENV, lock_state
from vienna_daily.devtools import menu

PY = "D:/proj/.venv/Scripts/python.exe"


class Screen:
    def __init__(self, answers: Sequence[str] = ()) -> None:
        self.answers = list(answers)
        self.out: list[str] = []

    def ask(self, prompt: str) -> str:
        self.out.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def say(self, text: str = "") -> None:
        self.out.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.out)


class World:
    """Recorded commands, exit codes per command prefix, git answers."""

    def __init__(
        self, tmp: Path, codes: dict[str, int] | None = None, git: dict[str, str] | None = None
    ) -> None:
        self.ran: list[list[str]] = []
        self.codes = codes or {}
        self.git_answers = {"branch --show-current": "main", "rev-parse --short HEAD": "abc1234"}
        self.git_answers.update(git or {})
        self.tmp = tmp

    def run(self, command: Sequence[str]) -> int:
        self.ran.append(list(command))
        joined = " ".join(command)
        return next((code for key, code in self.codes.items() if key in joined), 0)

    def git(self, args: Sequence[str]) -> str:
        return self.git_answers.get(" ".join(args), "")

    def modules(self) -> list[str]:
        return [" ".join(c[1:]) if c[0] == PY else " ".join(c) for c in self.ran]


def context(
    tmp_path: Path, answers: Sequence[str] = (), **world: Any
) -> tuple[menu.Context, Screen, World]:
    screen, fake = Screen(answers), World(tmp_path, **world)
    backup_dir = tmp_path / "backups"
    ctx = menu.Context(
        root=Path("D:/proj"),
        python=PY,
        work_dir=tmp_path / "work",
        lock_dir=tmp_path / "lock",
        store_dir=tmp_path / "store",
        backup_dir=backup_dir,
        log_file=tmp_path / "output" / "logs" / "menu.log",
        screen=screen,
        run=fake.run,
        git=fake.git,
        flags_on=lambda: ("real_publish",),
        module_exists=lambda name: False,
        today=lambda: date(2026, 12, 7),
        alive=lambda pid: pid == 4242,
        pid=1111,
    )
    return ctx, screen, fake


def by_label(ctx: menu.Context, words: str) -> menu.Action:
    return next(item for item in menu.actions(ctx) if words in item.label)


# ------------------------------------------------------------------------ the menu itself


def test_choose_accepts_only_listed_numbers() -> None:
    assert menu.choose(" 3 ", 18) == 3
    assert menu.choose("0", 18) == 0
    assert menu.choose("19", 18) is None
    assert (
        menu.choose("x", 18) is None
        and menu.choose("", 18) is None
        and menu.choose("-1", 18) is None
    )


def test_the_menu_is_grouped_and_numbered(tmp_path: Path) -> None:
    ctx, _, _ = context(tmp_path)
    text = menu.render(ctx, menu.actions(ctx))
    assert "=== Vienna Daily (main @ abc1234) ===" in text
    for group in ("Health", "Footage", "Daily fact", "Safety", "Maintenance"):
        assert f"\n {group}\n" in text
    assert "    1  Check the setup (doctor)" in text and "    0  Exit" in text
    assert "Later stages" not in text  # nothing exists yet


def test_later_stages_appear_only_when_their_command_exists(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path)
    ctx.module_exists = lambda name: name == "vienna_daily.scenes.__main__"
    items = menu.actions(ctx)
    assert [i.label for i in items if i.group == "6 Later stages"] == ["Scenes"]
    menu.perform(ctx, items[-1])
    assert fake.modules() == ["-m vienna_daily.scenes"]


def test_the_loop_returns_to_the_menu_and_0_exits(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["abc", "1", "", "99", "0"])
    assert menu.loop(ctx) == 0
    assert fake.modules() == ["-m vienna_daily.devtools.doctor"]
    assert screen.text.count("=== Vienna Daily") == 4  # shown before each of the 4 choices
    assert "Please type a number from 0 to 19." in screen.text
    assert "Press Enter to return to the menu" in screen.text


def test_end_of_input_leaves_the_loop(tmp_path: Path) -> None:
    ctx, _, _ = context(tmp_path, [])
    assert menu.loop(ctx) == 0


# --------------------------------------------------------------------- what each action runs


@pytest.mark.parametrize(
    ("label", "answers", "expected"),
    [
        ("doctor", [], ["-m vienna_daily.devtools.doctor"]),
        ("Scan the footage", [], ["-m vienna_daily.ingest --scan"]),
        ("List the clips", [], ["-m vienna_daily.ingest --list"]),
        ("proxies", [], ["-m vienna_daily.ingest --scan --proxies"]),
        (
            "Make a fact",
            ["2026-12-10", "yes"],
            ["-m vienna_daily.content.daily_fact --date 2026-12-10"],
        ),
        ("Make a fact", ["", "yes"], ["-m vienna_daily.content.daily_fact --date 2026-12-07"]),
        ("waiting for review", [], ["-m vienna_daily.content.daily_fact --pending"]),
        (
            "Approve or reject",
            ["2026-12-10", "a"],
            ["-m vienna_daily.content.daily_fact --approve 2026-12-10"],
        ),
        (
            "Approve or reject",
            ["2026-12-10", "R"],
            ["-m vienna_daily.content.daily_fact --reject 2026-12-10"],
        ),
        (
            "Back up",
            [],
            ["-m vienna_daily.devtools.store_files backup", "-m vienna_daily.devtools.backup_db"],
        ),
        ("Run the tests", [], ["-m pytest"]),
        ("Rollback: show", ["v0.2.0"], ["-m vienna_daily.devtools.rollback v0.2.0"]),
        ("migration: show", [], ["-m vienna_daily.devtools.migrate_db"]),
        (
            "Rollback: APPLY",
            ["v0.2.0", "v0.2.0"],
            [
                "-m vienna_daily.devtools.rollback v0.2.0",
                "-m vienna_daily.devtools.store_files backup",
                "-m vienna_daily.devtools.backup_db",
                "-m vienna_daily.devtools.rollback v0.2.0 --apply",
            ],
        ),
        (
            "migration: APPLY",
            ["MIGRATE"],
            [
                "-m vienna_daily.devtools.migrate_db",
                "-m vienna_daily.devtools.store_files backup",
                "-m vienna_daily.devtools.backup_db",
                "-m vienna_daily.devtools.migrate_db --apply",
            ],
        ),
    ],
)
def test_each_action_runs_the_right_command(
    tmp_path: Path, label: str, answers: list[str], expected: list[str]
) -> None:
    ctx, screen, fake = context(tmp_path, answers)
    menu.perform(ctx, by_label(ctx, label))
    assert fake.modules() == expected
    assert "Exit code: 0 (OK)" in screen.text


def test_the_command_is_shown_before_and_the_exit_code_after(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path, codes={"doctor": 3})
    ctx.root = Path(PY).parents[2]
    menu.perform(ctx, by_label(ctx, "doctor"))
    shown = screen.out.index(next(line for line in screen.out if line.startswith("> ")))
    assert (
        screen.out[shown] == f"> {Path('.venv/Scripts/python.exe')} -m vienna_daily.devtools.doctor"
    )
    assert screen.out[shown + 1] == "Exit code: 3 (FAILED)"


@pytest.mark.parametrize(
    ("label", "answers"),
    [
        ("Make a fact", ["2026-12-10", "y"]),  # "y" is not "yes"
        ("Rollback: APPLY", ["v0.2.0", "v0.2"]),
        ("migration: APPLY", ["migrate"]),
        ("Approve or reject", ["2026-12-10", "x"]),
        ("desktop shortcut", ["n"]),
    ],
)
def test_a_wrong_confirmation_runs_nothing_risky(
    tmp_path: Path, label: str, answers: list[str]
) -> None:
    ctx, screen, fake = context(tmp_path, answers)
    menu.perform(ctx, by_label(ctx, label))
    assert "Cancelled: nothing was run." in screen.text
    risky = ("--date", "--apply", "--approve", "--reject", "store_files", "powershell")
    assert not any(word in " ".join(c) for c in fake.ran for word in risky)


def test_rollback_apply_stops_when_the_plan_or_the_backup_fails(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["v0.2.0"], codes={"rollback v0.2.0": 1})
    menu.perform(ctx, by_label(ctx, "Rollback: APPLY"))
    assert fake.modules() == ["-m vienna_daily.devtools.rollback v0.2.0"]
    assert "Not done: The rollback plan refused" in screen.text
    ctx, screen, fake = context(tmp_path, ["v0.2.0", "v0.2.0"], codes={"store_files backup": 2})
    menu.perform(ctx, by_label(ctx, "Rollback: APPLY"))
    assert not any("--apply" in " ".join(c) for c in fake.ran)
    assert "Stopped: the step above failed" in screen.text


def test_bad_tags_and_dates_are_refused_in_plain_words(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["latest"])
    menu.perform(ctx, by_label(ctx, "Rollback: show"))
    ctx2, screen2, _ = context(tmp_path, ["31.12.2026"])
    menu.perform(ctx2, by_label(ctx2, "Make a fact"))
    assert fake.ran == []
    assert "Not done: 'latest' is not a release tag like v0.2.0" in screen.text
    assert "Not done: '31.12.2026' is not a date like 2026-12-31" in screen2.text


def test_migrate_apply_stops_when_the_plan_fails(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["MIGRATE"], codes={"migrate_db": 1})
    menu.perform(ctx, by_label(ctx, "migration: APPLY"))
    assert fake.modules() == ["-m vienna_daily.devtools.migrate_db"]
    assert "The migration plan failed" in screen.text


# ---------------------------------------------------------------------------------- update


def test_update_runs_pull_reinstall_doctor_on_a_clean_main(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "Update"))
    assert fake.modules() == [
        "git pull --ff-only",
        "-m pip install -c requirements.txt -e .[dev]",
        "-m vienna_daily.devtools.doctor",
    ]


@pytest.mark.parametrize(
    ("git", "message"),
    [
        ({"branch --show-current": "stage-6b"}, "only on main; this folder is on 'stage-6b'"),
        ({"branch --show-current": ""}, "on 'no branch'"),
        ({"status --porcelain": " M README.md"}, "uncommitted changes"),
    ],
)
def test_update_refuses_another_branch_or_a_dirty_folder(
    tmp_path: Path, git: dict[str, str], message: str
) -> None:
    ctx, screen, fake = context(tmp_path, git=git)
    menu.perform(ctx, by_label(ctx, "Update"))
    assert fake.ran == [] and message in screen.text


def test_a_failed_pull_stops_the_update(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, codes={"git pull": 1})
    menu.perform(ctx, by_label(ctx, "Update"))
    assert fake.modules() == ["git pull --ff-only"]


# ----------------------------------------------------------------------- backups / restore


def make_backups(ctx: menu.Context, *names: str) -> None:
    assert ctx.backup_dir is not None
    for name in names:
        (ctx.backup_dir / name).mkdir(parents=True)
    (ctx.backup_dir / "notes.txt").write_text("x")


def test_list_backups(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "List backups"))
    assert "Backups in" in screen.text and ": 0" in screen.text
    make_backups(ctx, "store-files-20261206T1000", "store-files-20261207T0900", "other")
    menu.perform(ctx, by_label(ctx, "List backups"))
    assert "   1  store-files-20261206T1000" in screen.text
    assert "   2  store-files-20261207T0900" in screen.text and "other" not in screen.text


def test_restore_goes_only_into_a_new_empty_folder_with_the_typed_word(tmp_path: Path) -> None:
    dest = tmp_path / "restored"
    ctx, _, fake = context(tmp_path, ["2", str(dest), "RESTORE"])
    make_backups(ctx, "store-files-a", "store-files-b")
    menu.perform(ctx, by_label(ctx, "Restore"))
    backup = tmp_path / "backups" / "store-files-b"
    assert fake.ran == [[PY, "-m", "vienna_daily.devtools.store_files", "restore",
                         str(backup), str(dest)]]  # fmt: skip


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        (["7"], "'7' is not a number from the list"),
        (["1", "relative\\folder"], "full path"),
        (["1", "{store}"], "never goes into"),
        (["1", "{store}/sub"], "never goes into"),
        (["1", "{full}"], "is not a new, empty folder"),
        (["1", "{new}", "restore"], "Cancelled"),
    ],
)
def test_restore_refusals(tmp_path: Path, answers: list[str], message: str) -> None:
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x")
    names = {"store": str(tmp_path / "store"), "full": str(full), "new": str(tmp_path / "new")}
    ctx, screen, fake = context(tmp_path, [a.format(**names) for a in answers])
    make_backups(ctx, "store-files-a")
    menu.perform(ctx, by_label(ctx, "Restore"))
    assert message in screen.text and fake.ran == []


def test_restore_without_backups_or_a_backup_folder(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "Restore"))
    assert "There is no backup to restore." in screen.text
    ctx.backup_dir = None
    menu.perform(ctx, by_label(ctx, "List backups"))
    assert "No backup folder is set" in screen.text


# -------------------------------------------------------------------------------- the lock


def test_an_unexpected_error_is_shown_plainly_and_logged(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)

    def broken(c: menu.Context) -> None:
        raise ValueError("disk on fire")

    menu.perform(ctx, menu.Action("1 Health", "x", broken))
    assert f"Something went wrong: disk on fire. Details are in {ctx.log_file}." in screen.text
    assert "Traceback" not in screen.text
    assert "ValueError: disk on fire" in ctx.log_file.read_text(encoding="utf-8")


def test_ctrl_c_in_an_action_returns_to_the_menu(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)

    def stop(c: menu.Context) -> None:
        raise KeyboardInterrupt

    menu.perform(ctx, menu.Action("1 Health", "x", stop))
    assert "Stopped (Ctrl+C)." in screen.text


def test_health_shows_version_branch_commit_and_flags(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path, git={"status --porcelain": " M x"})
    menu.perform(ctx, by_label(ctx, "Version"))
    import vienna_daily

    assert (
        f"Version {vienna_daily.__version__}, branch main, commit abc1234 + uncommitted changes"
        in screen.text
    )
    assert "Flags on: real_publish" in screen.text
    ctx.flags_on = lambda: ()
    ctx.git = lambda args: ""
    menu.perform(ctx, by_label(ctx, "Version"))
    assert (
        "branch (none: a detached checkout), commit unknown" in screen.text
        and "Flags on: none" in screen.text
    )


def test_the_shortcut_command_points_at_vienna_bat(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["y"])
    menu.perform(ctx, by_label(ctx, "desktop shortcut"))
    (command,) = fake.ran
    assert command[:3] == ["powershell", "-NoProfile", "-Command"]
    assert str(Path("D:/proj") / "vienna.bat") in command[3] and "Vienna Daily.lnk" in command[3]


# --------------------------------------------------------------------- real helpers / main


def test_the_real_runner_and_git_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A git hook run from a worktree exports GIT_DIR etc.; without this, git would find the
    # repository even in tmp_path.
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    run = menu._run_in(tmp_path)
    assert run([sys.executable, "-c", "import sys; sys.exit(4)"]) == 4
    with pytest.raises(menu.MenuError, match="could not start"):
        run([str(tmp_path / "missing.exe")])
    git = menu._git_in(tmp_path)  # not a repository: git fails -> None
    assert git(["rev-parse", "HEAD"]) is None


def test_the_real_context_builds_from_the_project_config() -> None:
    ctx = menu.build_context(Screen())
    assert ctx.python == sys.executable and ctx.log_file.name == "menu.log"
    assert ctx.module_exists("vienna_daily.ingest.__main__")
    assert not ctx.module_exists("vienna_daily.render.__main__")  # no parent package yet
    assert not ctx.module_exists("vienna_daily.ingest.nothing")
    assert isinstance(ctx.flags_on(), tuple)


def test_main_reports_a_broken_setup_plainly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def broken(screen: object = None) -> menu.Context:
        raise RuntimeError("settings.yaml is broken")

    monkeypatch.setattr(menu, "build_context", broken)
    monkeypatch.setattr(menu, "PROJECT_ROOT", tmp_path)
    assert menu.main([]) == 1
    assert "The menu cannot start: settings.yaml is broken" in capsys.readouterr().out
    assert (tmp_path / "data" / "output" / "logs" / "menu.log").is_file()
    monkeypatch.setattr(menu, "build_context", lambda screen=None: context(tmp_path, ["0"])[0])
    assert menu.main([]) == 0


def test_console_reads_and_prints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "7")
    console = menu.Console()
    assert console.ask("? ") == "7"
    console.say("hello")
    assert capsys.readouterr().out == "hello\n"


def test_vienna_bat_checks_the_folder_and_starts_the_menu() -> None:
    bat = (Path(menu.__file__).parents[2] / "vienna.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"")  # CRLF only
    text = bat.decode("ascii")
    assert 'cd /d "%~dp0"' in text and 'if not exist "pyproject.toml"' in text
    assert '".venv\\Scripts\\python.exe" -m vienna_daily.devtools.menu' in text
    assert len(text.splitlines()) < 30  # all logic is in Python


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe")
def test_vienna_bat_refuses_a_missing_venv(tmp_path: Path) -> None:
    root = Path(menu.__file__).parents[2]
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "vienna_daily" / "devtools").mkdir(parents=True)
    (tmp_path / "vienna_daily" / "devtools" / "menu.py").write_text("")
    (tmp_path / "vienna.bat").write_bytes((root / "vienna.bat").read_bytes())
    result = subprocess.run(
        ["cmd", "/c", str(tmp_path / "vienna.bat")],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip
    assert result.returncode == 1 and "The .venv folder is missing" in result.stdout


# ------------------------------------------------------------------- review fixes (PR #24)


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ({"branch --show-current": None}, "git does not answer here"),
        ({"status --porcelain": None}, "git status failed"),
    ],
)
def test_update_refuses_when_git_fails(
    tmp_path: Path, answers: dict[str, Any], message: str
) -> None:
    ctx, screen, fake = context(tmp_path)
    fake.git_answers.update(answers)
    ctx.git = lambda args: fake.git_answers.get(" ".join(args), "")
    menu.perform(ctx, by_label(ctx, "Update"))
    assert fake.ran == [] and message in screen.text


def test_the_shortcut_quotes_a_path_with_an_apostrophe() -> None:
    command = menu.shortcut_command(Path("D:/Hamid's/ViennaDaily"))
    expected = str(Path("D:/Hamid's/ViennaDaily")).replace("'", "''")
    assert f"$s.WorkingDirectory = '{expected}'" in command[3]
    assert "Hamid's" not in command[3]


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_ctrl_c_or_end_of_input_at_the_pause_leaves_quietly(
    tmp_path: Path, error: type[BaseException]
) -> None:
    class PauseFails(Screen):
        def ask(self, prompt: str) -> str:
            if prompt.startswith("\nPress Enter"):
                raise error
            return super().ask(prompt)

    ctx, _, fake = context(tmp_path)
    ctx.screen = PauseFails(["1"])
    assert menu.loop(ctx) == 0
    assert fake.modules() == ["-m vienna_daily.devtools.doctor"]


def test_the_backup_runs_both_parts_and_says_when_one_failed(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, codes={"store_files backup": 1})
    menu.perform(ctx, by_label(ctx, "Back up"))
    assert "content.db, publish.db, clips.db" in screen.text
    assert fake.modules() == [
        "-m vienna_daily.devtools.store_files backup",
        "-m vienna_daily.devtools.backup_db",  # independent: still attempted
    ]
    assert "The backup is NOT complete" in screen.text
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "Back up"))
    assert "NOT complete" not in screen.text


def test_an_unfinished_backup_folder_is_not_listed(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    make_backups(ctx, "db-content-20261207-090000", "db-content-20261207-090100.incomplete")
    menu.perform(ctx, by_label(ctx, "List backups"))
    assert "db-content-20261207-090000" in screen.text and ".incomplete" not in screen.text


def test_a_database_backup_is_restored_with_restore_db(tmp_path: Path) -> None:
    dest = tmp_path / "restored"
    ctx, screen, fake = context(tmp_path, ["1", str(dest), "1", str(dest), "RESTORE"])
    make_backups(ctx, "db-content-20261207-090000")
    folder = tmp_path / "backups" / "db-content-20261207-090000"
    menu.perform(ctx, by_label(ctx, "Restore"))
    assert "should hold exactly one .db file" in screen.text and fake.ran == []
    (folder / "content.db").write_bytes(b"x")
    menu.perform(ctx, by_label(ctx, "Restore"))
    assert fake.ran == [
        [PY, "-m", "vienna_daily.devtools.restore_db", str(folder / "content.db"),
         str(dest / "content.db")]
    ]  # fmt: skip


def test_vienna_bat_pauses_after_an_error() -> None:
    text = (Path(menu.__file__).parents[2] / "vienna.bat").read_text(encoding="ascii")
    assert 'if not "%code%"=="0" pause' in text and "exit /b %code%" in text


# ------------------------------------------------- the shared heavy-job lock (core/job_lock)


def lock_owner(ctx: menu.Context, pid: int, host: str | None = None, token: str = "t") -> None:
    ctx.lock_dir.mkdir(parents=True, exist_ok=True)
    owner = {"host": host or socket.gethostname(), "started": "2026-12-06T10:00:00",
             "job": "ingest --scan --proxies", "token": token,
             "holders": [{"pid": pid, "created": ""}]}  # fmt: skip
    (ctx.lock_dir / LOCK_NAME).write_text(json.dumps(owner), encoding="utf-8")


def test_a_heavy_job_holds_the_shared_lock_and_passes_its_token(tmp_path: Path) -> None:
    ctx, _, _ = context(tmp_path)
    ctx.alive = lambda pid: pid in (1111, 4242)
    seen: list[tuple[str, str | None]] = []

    def job(c: menu.Context) -> None:
        state = lock_state(c.lock_dir / LOCK_NAME, c.alive)
        seen.append((state.detail, os.environ.get(TOKEN_ENV)))
        assert state.token == os.environ[TOKEN_ENV]  # children (ingest) share the lock

    menu.perform(ctx, menu.Action("2 Footage", "Scan", job, heavy=True))
    assert seen and seen[0][0].startswith("'menu: Scan' (process 1111")
    assert not (ctx.lock_dir / LOCK_NAME).exists() and TOKEN_ENV not in os.environ


def test_a_running_job_or_a_publish_blocks_heavy_jobs(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path)
    lock_owner(ctx, 4242)  # alive
    menu.perform(ctx, by_label(ctx, "Scan the footage"))
    assert (
        fake.ran == [] and "Another heavy job is running: 'ingest --scan --proxies'" in screen.text
    )
    menu.perform(ctx, by_label(ctx, "List the clips"))  # light actions still work
    assert fake.modules() == ["-m vienna_daily.ingest --list"]
    (ctx.lock_dir / LOCK_NAME).unlink()
    ctx.store_dir.mkdir(parents=True)
    (ctx.store_dir / "publish.lock").write_text(
        json.dumps({"pid": 4242, "host": socket.gethostname(), "started": "now"})
    )
    menu.perform(ctx, by_label(ctx, "Scan the footage"))
    assert "publish.lock is running" in screen.text and len(fake.ran) == 1


def test_a_stale_lock_is_reported_and_left_in_place(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path)
    lock_owner(ctx, 99)  # gone: a crashed job
    menu.perform(ctx, by_label(ctx, "Scan the footage"))
    assert fake.ran == [] and "Stale job lock: 'ingest --scan --proxies'" in screen.text
    assert "job_lock clear" in screen.text
    assert (ctx.lock_dir / LOCK_NAME).exists()  # never removed automatically


@pytest.mark.parametrize(
    ("status", "answers", "expected", "message"),
    [
        (0, [], ["-m vienna_daily.core.job_lock status"], "nothing to clear"),
        (
            1,
            ["CLEAR"],
            ["-m vienna_daily.core.job_lock status", "-m vienna_daily.core.job_lock clear"],
            "",
        ),
        (1, ["clear"], ["-m vienna_daily.core.job_lock status"], "Cancelled"),
    ],
)
def test_clearing_a_stale_lock_needs_the_typed_word(
    tmp_path: Path, status: int, answers: list[str], expected: list[str], message: str
) -> None:
    ctx, screen, fake = context(tmp_path, answers, codes={"job_lock status": status})
    menu.perform(ctx, by_label(ctx, "stale job lock"))
    assert fake.modules() == expected and message in screen.text
