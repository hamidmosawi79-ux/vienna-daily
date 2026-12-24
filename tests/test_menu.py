"""devtools.menu: Hamid's launcher menu. Screen, commands and git are faked; nothing real runs."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from rich.text import Text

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
        output_dir=tmp_path / "output",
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
    available = {
        "vienna_daily.scenes.__main__",
        "vienna_daily.render.proof",
        "vienna_daily.render.__main__",
        "vienna_daily.review.__main__",
    }
    ctx.module_exists = lambda name: name in available
    page = menu.menu_tree(ctx)
    text = menu.render(ctx, page)
    expected = [
        "اسکن و حریم خصوصی (Ingest, Scene Analysis & Privacy Proofs Review)",
        "مدیریت محتوا و پلان (Content Fact Approval & Shot Plans)",
        "رندر و تدوین نهایی (Render Chain Stage 7d, Final Render & QA)",
        "آپلود و انتشار (Upload & Publish)",
        "وضعیت و تنظیمات (Status, Reports & Settings)",
    ]
    assert "=== منوی Vienna Daily (main @ abc1234) ===" in text
    assert len(page.entries) == 5
    assert [entry.label for entry in page.entries] == expected
    assert all(isinstance(entry, menu.Submenu) for entry in page.entries)
    scan, content, render, publish, _ = page.entries
    assert isinstance(scan, menu.Submenu)
    assert "ساخت برگه‌های بررسی حریم خصوصی" in [
        entry.label for entry in scan.entries if isinstance(entry, menu.Submenu)
    ]
    assert isinstance(content, menu.Submenu)
    assert [entry.label for entry in content.entries if isinstance(entry, menu.Submenu)] == [
        "تولید و تأیید Fact روزانه",
        "ساخت و تأیید پلان نماها",
    ]
    assert isinstance(render, menu.Submenu)
    assert [entry.label for entry in render.entries if isinstance(entry, menu.Submenu)] == [
        "رندر نهایی و QA"
    ]
    assert isinstance(publish, menu.Submenu)
    assert [entry.label for entry in publish.entries if isinstance(entry, menu.Submenu)] == [
        "یوتیوب (YouTube)",
        "اینستاگرام (Instagram)",
        "تیک‌تاک (TikTok)",
        "فیسبوک (Facebook)",
        "بستهٔ بازبینی Stage 8 / would-upload",
    ]
    assert "    0. خروج" in text
    assert "doctor" not in text and "proxy" not in text


def test_menu_box_keeps_rtl_text_separate_from_rich_styles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[Text] = []

    class RichSink:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {"markup": False, "highlight": False, "soft_wrap": True}

        def print(self, value: Text) -> None:
            captured.append(value)

    monkeypatch.setattr(menu, "RichConsole", RichSink)
    ctx, _, _ = context(tmp_path)
    menu.Console().say(menu.render(ctx, menu.menu_tree(ctx)))

    assert len(captured) == 1
    styled = captured[0]
    assert styled.plain.startswith("\n╭")
    assert styled.plain.endswith("╯")
    assert "\x1b[" not in styled.plain
    colors = {str(span.style) for span in styled.spans}
    assert {"yellow", "cyan", "green", "red"} <= colors


def test_every_existing_action_is_in_exactly_one_submenu(tmp_path: Path) -> None:
    ctx, _, _ = context(tmp_path)
    ctx.module_exists = lambda name: (
        name
        in {
            "vienna_daily.scenes.__main__",
            "vienna_daily.render.proof",
            "vienna_daily.render.__main__",
            "vienna_daily.review.__main__",
        }
    )
    tree = menu.menu_tree(ctx)

    def walk(entries: Sequence[menu.MenuEntry]) -> list[menu.Action]:
        found: list[menu.Action] = []
        for entry in entries:
            if isinstance(entry, menu.Action):
                found.append(entry)
            elif isinstance(entry, menu.Submenu):
                found.extend(walk(entry.entries))
        return found

    expected = Counter((action.group, action.label) for action in menu.actions(ctx))
    placed = Counter((action.group, action.label) for action in walk(tree.entries))
    assert placed == expected


def test_publish_platform_menu_requires_confirmation_and_never_uploads(
    tmp_path: Path,
) -> None:
    ctx, screen, fake = context(tmp_path, ["4", "1", "1", "2026-12-07", "no", "", "0"])
    ctx.module_exists = lambda name: name == "vienna_daily.review.__main__"
    assert menu.loop(ctx) == 0
    assert fake.ran == []
    assert screen.text.count("=== منوی Vienna Daily") == 2
    assert "یوتیوب (YouTube)" in screen.text
    assert "هیچ API یا کلیدی خوانده نمی‌شود" in screen.text
    assert "لغو شد؛ هیچ کاری اجرا نشد." in screen.text


def test_review_menu_prepares_and_decides_one_platform_output(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["2026-12-07", "PREPARE"])
    ctx.module_exists = lambda name: name == "vienna_daily.review.__main__"
    prepare = next(
        action
        for action in menu.actions(ctx)
        if action.group == "10 بررسی انتشار youtube"
        and action.label == "ساخت بستهٔ بازبینی (بدون آپلود)"
    )
    menu.perform(ctx, prepare)
    assert fake.modules() == ["-m vienna_daily.review --date 2026-12-07 --platform youtube"]

    ctx, _, fake = context(
        tmp_path,
        [
            "data/output/youtube/daily_fact_2026-12-07/publish_plan_long_16x9.json",
            "a",
            "APPROVE",
        ],
    )
    ctx.module_exists = lambda name: name == "vienna_daily.review.__main__"
    decide = next(
        action
        for action in menu.actions(ctx)
        if action.group == "10 بررسی انتشار youtube"
        and action.label == "تأیید یا رد یک خروجی به‌صورت مستقل"
    )
    menu.perform(ctx, decide)
    assert fake.modules() == [
        "-m vienna_daily.review --approve "
        "data/output/youtube/daily_fact_2026-12-07/publish_plan_long_16x9.json "
        "--confirm APPROVE --platform youtube"
    ]


def test_rendered_video_list_counts_only_outputs_with_matching_successful_qa(
    tmp_path: Path,
) -> None:
    from vienna_daily.contracts import FileRef, RenderManifest, validate
    from vienna_daily.edit.profiles import load_render_profiles

    ctx, screen, _ = context(tmp_path)
    video_dir = ctx.output_dir / "video"
    video_dir.mkdir(parents=True)
    ready = video_dir / "daily_fact_2026-12-08_vertical_9x16.mp4"
    ready.write_bytes(b"finished video")
    test_crops = ctx.output_dir / "test_crops"
    test_crops.mkdir()
    unverified = test_crops / "daily_fact_2026-12-08_long_16x9.mp4"
    unverified.write_bytes(b"missing render report")
    stale = video_dir / "daily_fact_2026-12-07_vertical_9x16.mp4"
    stale.write_bytes(b"manifest is out of date")
    failed_qa = video_dir / "daily_fact_2026-12-06_vertical_9x16.mp4"
    failed_qa.write_bytes(b"quality check failed")
    sha = hashlib.sha256(ready.read_bytes()).hexdigest()

    def file_ref(role: str, path: Path | str, size: int, checksum: str) -> dict[str, object]:
        return FileRef(role=role, path=str(path), size=size, sha256=checksum).model_dump(
            mode="json"
        )

    data = {
        "schema_version": 1,
        "date": "2026-12-08",
        "created_at": "2026-12-08T12:00:00+01:00",
        "code": "test",
        "config_sha256": "a" * 64,
        "versions": {"ffmpeg": "8.0"},
        "profile": load_render_profiles()["vertical_9x16"].model_dump(mode="json"),
        "encoder": "libx264",
        "plan": file_ref("shot_plan", "plan.json", 1, "b" * 64),
        "fact": file_ref("fact", "fact.json", 1, "c" * 64),
        "sources": [
            FileRef(role="source", path="source.mp4", size=1, fingerprint="d" * 64).model_dump(
                mode="json"
            )
        ],
        "shots": [{"id": "s001", "clip": "source.mp4", "start": 0, "end": 6}],
        "output": file_ref("video", ready, ready.stat().st_size, sha),
        "qa": [{"name": "profile", "ok": True}],
    }
    manifest = validate(RenderManifest, data, "test render manifest")
    ready.with_suffix(".json").write_text(manifest.model_dump_json(), encoding="utf-8")
    stale_data = {
        **data,
        "output": file_ref("video", stale, stale.stat().st_size, sha),
    }
    stale_manifest = validate(RenderManifest, stale_data, "stale render manifest")
    stale.with_suffix(".json").write_text(stale_manifest.model_dump_json(), encoding="utf-8")
    failed_qa_data = {
        **data,
        "output": file_ref(
            "video",
            failed_qa,
            failed_qa.stat().st_size,
            hashlib.sha256(failed_qa.read_bytes()).hexdigest(),
        ),
        "qa": [{"name": "duration", "ok": False}],
    }
    failed_qa_manifest = validate(RenderManifest, failed_qa_data, "failed QA manifest")
    failed_qa.with_suffix(".json").write_text(
        failed_qa_manifest.model_dump_json(), encoding="utf-8"
    )

    menu.rendered_video_list(ctx)

    assert "تعداد ویدیوهای رندرشده: 4" in screen.text
    assert "آمادهٔ بازبینی با گزارش و QA موفق: 1" in screen.text
    assert (
        ready.name in screen.text
        and unverified.name in screen.text
        and stale.name in screen.text
        and failed_qa.name in screen.text
    )
    assert "test_crops/daily_fact_2026-12-08_long_16x9.mp4" in screen.text
    assert "گزارش رندر کنار فایل پیدا نشد." in screen.text
    assert "اندازه یا checksum ویدیو با گزارش رندر مطابقت ندارد." in screen.text
    assert "کنترل کیفیت ناموفق: duration" in screen.text


def test_rendered_video_list_reports_zero_without_output_directory(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)

    menu.rendered_video_list(ctx)

    assert "تعداد ویدیوهای رندرشده: 0" in screen.text
    assert "آمادهٔ بازبینی با گزارش و QA موفق: 0" in screen.text


def test_later_stages_appear_only_when_their_command_exists(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path)
    ctx.module_exists = lambda name: name == "vienna_daily.scenes.__main__"
    items = menu.actions(ctx)
    assert [i.label for i in items if i.group == "6 طرح صحنه"] == [
        "ساخت طرح نماها یا اجرای dry-run",
        "تأیید یا رد طرح نماها",
        "بازسازی برگهٔ نماها",
        "رد بازه‌ای از کلیپ",
        "ساخت برش آزمایشی 9:16",
    ]
    assert not [i for i in items if i.group == "7 بررسی حریم خصوصی"]
    assert fake.modules() == []


def test_privacy_proof_and_render_appear_only_when_their_entry_points_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(menu, "privacy_blur_on", lambda: True)
    ctx, _, fake = context(tmp_path, answers=("plan.json", "REVIEWED", "RENDER"))
    available = {
        "vienna_daily.scenes.__main__",
        "vienna_daily.render.proof",
        "vienna_daily.render.__main__",
        "vienna_daily.review.__main__",
    }
    ctx.module_exists = lambda name: name in available
    items = menu.actions(ctx)
    assert [i.label for i in items if i.group == "7 بررسی حریم خصوصی"] == [
        "ساخت برگه‌های بررسی حریم خصوصی برای طرح تأییدشده"
    ]
    assert [i.label for i in items if i.group == "8 مراحل بعدی"] == [
        "رندر جداگانه — یوتیوب",
        "رندر جداگانه — اینستاگرام",
        "رندر جداگانه — تیک‌تاک",
        "رندر جداگانه — فیسبوک",
        "رندر برای همهٔ پلتفرم‌ها",
    ]
    youtube = next(item for item in items if item.label == "رندر جداگانه — یوتیوب")
    menu.perform(ctx, youtube)
    assert fake.modules() == [
        "-m vienna_daily.render --plan plan.json --privacy-proof-reviewed --platform youtube"
    ]
    assert [i.label for i in items if i.group == "10 بررسی انتشار youtube"] == [
        "ساخت بستهٔ بازبینی (بدون آپلود)",
        "تأیید یا رد یک خروجی به‌صورت مستقل",
    ]


def scene_context(ctx: menu.Context, modules: set[str] | None = None) -> menu.Context:
    available = modules if modules is not None else {"vienna_daily.scenes.__main__"}
    ctx.module_exists = lambda name: name in available
    return ctx


def test_scene_dry_run_and_draft_plan_commands(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["2026-12-10", "d"])
    menu.perform(scene_context(ctx), by_label(scene_context(ctx), "ساخت طرح نماها"))
    assert fake.modules() == ["-m vienna_daily.scenes --date 2026-12-10 --dry-run"]

    ctx, _, fake = context(tmp_path, ["2026-12-10", "p", "", "PLAN"])
    menu.perform(scene_context(ctx), by_label(scene_context(ctx), "ساخت طرح نماها"))
    assert fake.modules() == ["-m vienna_daily.scenes --date 2026-12-10"]


def test_scene_plan_supersede_requires_a_reason_and_confirmation(tmp_path: Path) -> None:
    ctx, screen, fake = context(
        tmp_path, ["2026-12-10", "p", "approved-plan.json", "new source clip", "PLAN"]
    )
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "ساخت طرح نماها"))
    assert fake.modules() == [
        "-m vienna_daily.scenes --date 2026-12-10 --supersede approved-plan.json "
        "--reason new source clip"
    ]
    assert "PLAN را دقیقاً وارد کنید" in screen.text


def test_scene_decision_requires_confirmation_and_preserves_a_note(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["plan.json", "a", "matches the reviewed footage", "APPROVE"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "تأیید یا رد طرح نماها"))
    assert fake.modules() == [
        "-m vienna_daily.scenes --approve plan.json --note matches the reviewed footage"
    ]

    ctx, screen, fake = context(tmp_path, ["plan.json", "r", "", "no"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "تأیید یا رد طرح نماها"))
    assert fake.modules() == [] and "لغو شد" in screen.text


def test_scene_sheet_crop_and_rejected_range_commands(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["plan.json"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "بازسازی برگه"))
    assert fake.modules() == ["-m vienna_daily.scenes --sheet plan.json"]

    ctx, _, fake = context(tmp_path, ["plan.json", "s003", "12.5"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "برش آزمایشی"))
    assert fake.modules() == [
        "-m vienna_daily.scenes --test-crop plan.json --shot s003 --seconds 12.5"
    ]

    ctx, _, fake = context(tmp_path, ["clip_001.MP4", "230", "262", "wiper", "REJECT"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "رد بازه"))
    assert fake.modules() == [
        "-m vienna_daily.scenes --reject-range clip_001.MP4 230 262 --reason wiper"
    ]


def test_bad_scene_ranges_and_crop_lengths_do_not_run(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["clip_001.MP4", "262", "230", "wiper"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "رد بازه"))
    assert fake.modules() == []
    assert "start >= 0 و end > start" in screen.text

    ctx, screen, fake = context(tmp_path, ["plan.json", "s003", "61"])
    ctx = scene_context(ctx)
    menu.perform(ctx, by_label(ctx, "برش آزمایشی"))
    assert fake.modules() == []
    assert "بیشتر از 0 و حداکثر 60 ثانیه" in screen.text


def test_privacy_proof_requires_an_approved_plan_and_confirmation(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["plan.json", "PROVE"])
    scene_context(ctx, {"vienna_daily.scenes.__main__", "vienna_daily.render.proof"})
    menu.perform(ctx, by_label(ctx, "برگه‌های بررسی حریم خصوصی"))
    assert fake.modules() == ["-m vienna_daily.render.proof --plan plan.json"]


def test_the_loop_returns_to_the_menu_and_0_exits(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["abc", "1", "1", "99", "1", "", "0", "0"])
    assert menu.loop(ctx) == 0
    assert fake.modules() == ["-m vienna_daily.ingest --scan"]
    assert screen.text.count("=== منوی Vienna Daily") == 3
    assert "عددی بین 0 تا 5" in screen.text
    assert "عددی بین 0 تا 3" in screen.text
    assert "برای بازگشت به این فهرست Enter بزنید" in screen.text


def test_end_of_input_leaves_the_loop(tmp_path: Path) -> None:
    ctx, _, _ = context(tmp_path, [])
    assert menu.loop(ctx) == 0


# --------------------------------------------------------------------- what each action runs


@pytest.mark.parametrize(
    ("label", "answers", "expected"),
    [
        ("doctor", [], ["-m vienna_daily.devtools.doctor"]),
        ("پویش پوشه", [], ["-m vienna_daily.ingest --scan"]),
        ("فهرست کلیپ", [], ["-m vienna_daily.ingest --list"]),
        ("proxyها", [], ["-m vienna_daily.ingest --scan --proxies"]),
        (
            "ساخت Fact",
            ["2026-12-10", "yes"],
            ["-m vienna_daily.content.daily_fact --date 2026-12-10"],
        ),
        ("ساخت Fact", ["", "yes"], ["-m vienna_daily.content.daily_fact --date 2026-12-07"]),
        ("منتظر بررسی", [], ["-m vienna_daily.content.daily_fact --pending"]),
        (
            "تأیید یا رد Fact",
            ["2026-12-10", "a"],
            ["-m vienna_daily.content.daily_fact --approve 2026-12-10"],
        ),
        (
            "تأیید یا رد Fact",
            ["2026-12-10", "R"],
            ["-m vienna_daily.content.daily_fact --reject 2026-12-10"],
        ),
        (
            "تهیهٔ نسخهٔ پشتیبان",
            [],
            ["-m vienna_daily.devtools.store_files backup", "-m vienna_daily.devtools.backup_db"],
        ),
        ("اجرای تست‌ها", [], ["-m pytest"]),
        ("نمایش طرح بازگشت", ["v0.2.0"], ["-m vienna_daily.devtools.rollback v0.2.0"]),
        ("نمایش طرح مهاجرت", [], ["-m vienna_daily.devtools.migrate_db"]),
        (
            "اجرای بازگشت",
            ["v0.2.0", "v0.2.0"],
            [
                "-m vienna_daily.devtools.rollback v0.2.0",
                "-m vienna_daily.devtools.store_files backup",
                "-m vienna_daily.devtools.backup_db",
                "-m vienna_daily.devtools.rollback v0.2.0 --apply",
            ],
        ),
        (
            "اجرای مهاجرت",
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
    assert "کد خروج: 0 (موفق)" in screen.text


def test_the_command_is_shown_before_and_the_exit_code_after(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path, codes={"doctor": 3})
    ctx.root = Path(PY).parents[2]
    menu.perform(ctx, by_label(ctx, "doctor"))
    shown = screen.out.index(next(line for line in screen.out if line.startswith("> ")))
    assert (
        screen.out[shown] == f"> {Path('.venv/Scripts/python.exe')} -m vienna_daily.devtools.doctor"
    )
    assert screen.out[shown + 1] == "کد خروج: 3 (ناموفق)"


@pytest.mark.parametrize(
    ("label", "answers"),
    [
        ("ساخت Fact", ["2026-12-10", "y"]),  # "y" is not "yes"
        ("اجرای بازگشت", ["v0.2.0", "v0.2"]),
        ("اجرای مهاجرت", ["migrate"]),
        ("تأیید یا رد Fact", ["2026-12-10", "x"]),
        ("میان‌بر روی دسکتاپ", ["n"]),
    ],
)
def test_a_wrong_confirmation_runs_nothing_risky(
    tmp_path: Path, label: str, answers: list[str]
) -> None:
    ctx, screen, fake = context(tmp_path, answers)
    menu.perform(ctx, by_label(ctx, label))
    assert "لغو شد" in screen.text
    risky = ("--date", "--apply", "--approve", "--reject", "store_files", "powershell")
    assert not any(word in " ".join(c) for c in fake.ran for word in risky)


def test_rollback_apply_stops_when_the_plan_or_the_backup_fails(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["v0.2.0"], codes={"rollback v0.2.0": 1})
    menu.perform(ctx, by_label(ctx, "اجرای بازگشت"))
    assert fake.modules() == ["-m vienna_daily.devtools.rollback v0.2.0"]
    assert "انجام نشد: طرح بازگشت رد شد" in screen.text
    ctx, screen, fake = context(tmp_path, ["v0.2.0", "v0.2.0"], codes={"store_files backup": 2})
    menu.perform(ctx, by_label(ctx, "اجرای بازگشت"))
    assert not any("--apply" in " ".join(c) for c in fake.ran)
    assert "توقف: مرحلهٔ بالا ناموفق بود" in screen.text


def test_bad_tags_and_dates_are_refused_in_plain_words(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["latest"])
    menu.perform(ctx, by_label(ctx, "نمایش طرح بازگشت"))
    ctx2, screen2, _ = context(tmp_path, ["31.12.2026"])
    menu.perform(ctx2, by_label(ctx2, "ساخت Fact"))
    assert fake.ran == []
    assert "«latest» برچسب انتشار معتبری نیست" in screen.text
    assert "«31.12.2026» تاریخ معتبری نیست" in screen2.text


def test_migrate_apply_stops_when_the_plan_fails(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, ["MIGRATE"], codes={"migrate_db": 1})
    menu.perform(ctx, by_label(ctx, "اجرای مهاجرت"))
    assert fake.modules() == ["-m vienna_daily.devtools.migrate_db"]
    assert "طرح مهاجرت ناموفق بود" in screen.text


# ---------------------------------------------------------------------------------- update


def test_update_runs_pull_reinstall_doctor_on_a_clean_main(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "فقط main"))
    assert fake.modules() == [
        "git pull --ff-only",
        "-m pip install -c requirements.txt -e .[dev]",
        "-m vienna_daily.devtools.doctor",
    ]


@pytest.mark.parametrize(
    ("git", "message"),
    [
        ({"branch --show-current": "stage-6b"}, "فقط روی main انجام می‌شود"),
        ({"branch --show-current": ""}, "شاخهٔ فعلی"),
        ({"status --porcelain": " M README.md"}, "تغییر ثبت‌نشده"),
    ],
)
def test_update_refuses_another_branch_or_a_dirty_folder(
    tmp_path: Path, git: dict[str, str], message: str
) -> None:
    ctx, screen, fake = context(tmp_path, git=git)
    menu.perform(ctx, by_label(ctx, "فقط main"))
    assert fake.ran == [] and message in screen.text


def test_a_failed_pull_stops_the_update(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, codes={"git pull": 1})
    menu.perform(ctx, by_label(ctx, "فقط main"))
    assert fake.modules() == ["git pull --ff-only"]


# ----------------------------------------------------------------------- backups / restore


def make_backups(ctx: menu.Context, *names: str) -> None:
    assert ctx.backup_dir is not None
    for name in names:
        (ctx.backup_dir / name).mkdir(parents=True)
    (ctx.backup_dir / "notes.txt").write_text("x")


def test_list_backups(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "فهرست نسخه‌های پشتیبان"))
    assert "نسخه‌های پشتیبان در" in screen.text and ": 0" in screen.text
    make_backups(ctx, "store-files-20261206T1000", "store-files-20261207T0900", "other")
    menu.perform(ctx, by_label(ctx, "فهرست نسخه‌های پشتیبان"))
    assert "   1  store-files-20261206T1000" in screen.text
    assert "   2  store-files-20261207T0900" in screen.text and "other" not in screen.text


def test_restore_goes_only_into_a_new_empty_folder_with_the_typed_word(tmp_path: Path) -> None:
    dest = tmp_path / "restored"
    ctx, _, fake = context(tmp_path, ["2", str(dest), "RESTORE"])
    make_backups(ctx, "store-files-a", "store-files-b")
    menu.perform(ctx, by_label(ctx, "بازیابی نسخه"))
    backup = tmp_path / "backups" / "store-files-b"
    assert fake.ran == [[PY, "-m", "vienna_daily.devtools.store_files", "restore",
                         str(backup), str(dest)]]  # fmt: skip


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        (["7"], "شماره‌ای معتبر از فهرست نیست"),
        (["1", "relative\\folder"], "مسیر کامل"),
        (["1", "{store}"], "نباید داخل data/store"),
        (["1", "{store}/sub"], "نباید داخل data/store"),
        (["1", "{full}"], "پوشه‌ای جدید و خالی نیست"),
        (["1", "{new}", "restore"], "لغو شد"),
    ],
)
def test_restore_refusals(tmp_path: Path, answers: list[str], message: str) -> None:
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x")
    names = {"store": str(tmp_path / "store"), "full": str(full), "new": str(tmp_path / "new")}
    ctx, screen, fake = context(tmp_path, [a.format(**names) for a in answers])
    make_backups(ctx, "store-files-a")
    menu.perform(ctx, by_label(ctx, "بازیابی نسخه"))
    assert message in screen.text and fake.ran == []


def test_restore_without_backups_or_a_backup_folder(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "بازیابی نسخه"))
    assert "نسخهٔ پشتیبانی برای بازیابی وجود ندارد" in screen.text
    ctx.backup_dir = None
    menu.perform(ctx, by_label(ctx, "فهرست نسخه‌های پشتیبان"))
    assert "پوشهٔ پشتیبان تنظیم نشده است" in screen.text


# -------------------------------------------------------------------------------- the lock


def test_an_unexpected_error_is_shown_plainly_and_logged(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)

    def broken(c: menu.Context) -> None:
        raise ValueError("disk on fire")

    menu.perform(ctx, menu.Action("1 Health", "x", broken))
    assert "خطای پیش‌بینی‌نشده رخ داد" in screen.text and str(ctx.log_file) in screen.text
    assert "Traceback" not in screen.text
    assert "ValueError: disk on fire" in ctx.log_file.read_text(encoding="utf-8")


def test_an_unexpected_error_reports_when_traceback_cannot_be_logged(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    ctx.log_file.mkdir(parents=True)

    def broken(c: menu.Context) -> None:
        raise ValueError("disk on fire")

    menu.perform(ctx, menu.Action("1 Health", "x", broken))

    assert "ثبت جزئیات" in screen.text
    assert "ناموفق بود" in screen.text
    assert str(ctx.log_file) in screen.text


def test_ctrl_c_in_an_action_returns_to_the_menu(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)

    def stop(c: menu.Context) -> None:
        raise KeyboardInterrupt

    menu.perform(ctx, menu.Action("1 Health", "x", stop))
    assert "عملیات با Ctrl+C متوقف شد" in screen.text


def test_health_shows_version_branch_commit_and_flags(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path, git={"status --porcelain": " M x"})
    menu.perform(ctx, by_label(ctx, "نمایش نسخه"))
    import vienna_daily

    assert (
        f"نسخه {vienna_daily.__version__}، شاخه main، commit abc1234 + تغییرات ثبت‌نشده"
        in screen.text
    )
    assert "قابلیت‌های فعال: real_publish" in screen.text
    ctx.flags_on = lambda: ()
    ctx.git = lambda args: ""
    menu.perform(ctx, by_label(ctx, "نمایش نسخه"))
    assert (
        "شاخه HEAD جداشده، commit نامشخص" in screen.text
        and "قابلیت‌های فعال: هیچ‌کدام" in screen.text
    )


def test_the_shortcut_command_points_at_vienna_bat(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, ["y"])
    menu.perform(ctx, by_label(ctx, "میان‌بر روی دسکتاپ"))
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
    with pytest.raises(menu.MenuError, match="آغاز نشد"):
        run([str(tmp_path / "missing.exe")])
    git = menu._git_in(tmp_path)  # not a repository: git fails -> None
    assert git(["rev-parse", "HEAD"]) is None


def test_the_real_context_builds_from_the_project_config() -> None:
    ctx = menu.build_context(Screen())
    assert ctx.python == sys.executable and ctx.log_file.name == "menu.log"
    assert ctx.module_exists("vienna_daily.ingest.__main__")
    assert ctx.module_exists("vienna_daily.render.__main__")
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
    assert menu.display_text("منو آغاز نشد") in capsys.readouterr().out
    assert (tmp_path / "data" / "output" / "logs" / "menu.log").is_file()
    monkeypatch.setattr(menu, "build_context", lambda screen=None: context(tmp_path, ["0"])[0])
    assert menu.main([]) == 0


def test_console_reads_and_prints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return "7"

    monkeypatch.setattr("builtins.input", read)
    console = menu.Console()
    prompt = "گزینه (option 1): "
    assert console.ask(prompt) == "7"
    assert prompts == [menu.display_text(prompt)]
    text = "آزمایش Vienna Daily: test-123"
    console.say(text)
    output = capsys.readouterr().out
    assert output == f"{menu.display_text(text)}\n"
    assert output != f"{text}\n"
    assert "Vienna Daily" in output and "test-123" in output


def test_console_configuration_uses_utf8_for_all_standard_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stream:
        encoding: str | None = None

        def reconfigure(self, *, encoding: str) -> None:
            self.encoding = encoding

    streams = [Stream(), Stream(), Stream()]
    monkeypatch.setattr(sys, "stdin", streams[0])
    monkeypatch.setattr(sys, "stdout", streams[1])
    monkeypatch.setattr(sys, "stderr", streams[2])
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

    menu.configure_console()

    assert [stream.encoding for stream in streams] == ["utf-8"] * 3
    assert os.environ["PYTHONIOENCODING"] == "utf-8"


def test_vienna_bat_checks_the_folder_and_starts_the_menu() -> None:
    bat = (Path(menu.__file__).parents[2] / "vienna.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"")  # CRLF only
    text = bat.decode("ascii")
    assert "chcp 65001 >nul" in text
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
        ({"branch --show-current": None}, "git در دسترس نیست"),
        ({"status --porcelain": None}, "دریافت وضعیت git ناموفق بود"),
    ],
)
def test_update_refuses_when_git_fails(
    tmp_path: Path, answers: dict[str, Any], message: str
) -> None:
    ctx, screen, fake = context(tmp_path)
    fake.git_answers.update(answers)
    ctx.git = lambda args: fake.git_answers.get(" ".join(args), "")
    menu.perform(ctx, by_label(ctx, "فقط main"))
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
            if prompt.startswith("\nبرای بازگشت به این فهرست"):
                raise error
            return super().ask(prompt)

    ctx, _, fake = context(tmp_path)
    ctx.screen = PauseFails(["5", "1", "1"])
    assert menu.loop(ctx) == 0
    assert fake.modules() == ["-m vienna_daily.devtools.doctor"]


def test_the_backup_runs_both_parts_and_says_when_one_failed(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path, codes={"store_files backup": 1})
    menu.perform(ctx, by_label(ctx, "تهیهٔ نسخهٔ پشتیبان"))
    assert "content.db، publish.db، clips.db" in screen.text
    assert fake.modules() == [
        "-m vienna_daily.devtools.store_files backup",
        "-m vienna_daily.devtools.backup_db",  # independent: still attempted
    ]
    assert "نسخهٔ پشتیبان کامل نیست" in screen.text
    ctx, screen, _ = context(tmp_path)
    menu.perform(ctx, by_label(ctx, "تهیهٔ نسخهٔ پشتیبان"))
    assert "کامل نیست" not in screen.text


def test_an_unfinished_backup_folder_is_not_listed(tmp_path: Path) -> None:
    ctx, screen, _ = context(tmp_path)
    make_backups(ctx, "db-content-20261207-090000", "db-content-20261207-090100.incomplete")
    menu.perform(ctx, by_label(ctx, "فهرست نسخه‌های پشتیبان"))
    assert "db-content-20261207-090000" in screen.text and ".incomplete" not in screen.text


def test_a_database_backup_is_restored_with_restore_db(tmp_path: Path) -> None:
    dest = tmp_path / "restored"
    ctx, screen, fake = context(tmp_path, ["1", str(dest), "1", str(dest), "RESTORE"])
    make_backups(ctx, "db-content-20261207-090000")
    folder = tmp_path / "backups" / "db-content-20261207-090000"
    menu.perform(ctx, by_label(ctx, "بازیابی نسخه"))
    assert "باید دقیقاً یک فایل .db داشته باشد" in screen.text and fake.ran == []
    (folder / "content.db").write_bytes(b"x")
    menu.perform(ctx, by_label(ctx, "بازیابی نسخه"))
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
    menu.perform(ctx, by_label(ctx, "پویش پوشه"))
    assert fake.ran == [] and "کار سنگین دیگری در حال اجرا است" in screen.text
    menu.perform(ctx, by_label(ctx, "فهرست کلیپ"))  # light actions still work
    assert fake.modules() == ["-m vienna_daily.ingest --list"]
    (ctx.lock_dir / LOCK_NAME).unlink()
    ctx.store_dir.mkdir(parents=True)
    (ctx.store_dir / "publish.lock").write_text(
        json.dumps({"pid": 4242, "host": socket.gethostname(), "started": "now"})
    )
    menu.perform(ctx, by_label(ctx, "پویش پوشه"))
    assert "قفل انتشار در وضعیت در حال اجرا است" in screen.text and len(fake.ran) == 1


def test_a_stale_lock_is_reported_and_left_in_place(tmp_path: Path) -> None:
    ctx, screen, fake = context(tmp_path)
    lock_owner(ctx, 99)  # gone: a crashed job
    menu.perform(ctx, by_label(ctx, "پویش پوشه"))
    assert fake.ran == [] and "قفل کار منقضی شده است" in screen.text
    assert "گزینهٔ پاک‌کردن قفل منقضی‌شده" in screen.text
    assert (ctx.lock_dir / LOCK_NAME).exists()  # never removed automatically


@pytest.mark.parametrize(
    ("status", "answers", "expected", "message"),
    [
        (0, [], ["-m vienna_daily.core.job_lock status"], "قفل کار آزاد است"),
        (
            1,
            ["CLEAR"],
            ["-m vienna_daily.core.job_lock status", "-m vienna_daily.core.job_lock clear"],
            "",
        ),
        (1, ["clear"], ["-m vienna_daily.core.job_lock status"], "لغو شد"),
    ],
)
def test_clearing_a_stale_lock_needs_the_typed_word(
    tmp_path: Path, status: int, answers: list[str], expected: list[str], message: str
) -> None:
    ctx, screen, fake = context(tmp_path, answers, codes={"job_lock status": status})
    menu.perform(ctx, by_label(ctx, "قفل منقضی‌شده"))
    assert fake.modules() == expected and message in screen.text


def test_health_pipeline_shows_one_date(tmp_path: Path) -> None:
    ctx, _, fake = context(tmp_path, answers=("",))
    menu.health_pipeline(ctx)
    assert fake.modules() == ["-m vienna_daily.pipeline --date 2026-12-07"]


@pytest.mark.parametrize(
    ("answers", "commands"),
    [
        (("p.json", "d"), ["-m vienna_daily.publish --plan p.json"]),
        (("p.json", "u", "PUBLISH"), ["-m vienna_daily.publish --plan p.json --confirm PUBLISH"]),
        (("p.json", "u", "no"), []),
        (("p.json", "x"), []),
    ],
)
def test_publishing_from_the_menu_is_a_dry_run_unless_confirmed(
    tmp_path: Path, answers: tuple[str, ...], commands: list[str]
) -> None:
    ctx, _, fake = context(tmp_path, answers=answers)
    ctx.module_exists = lambda name: name == "vienna_daily.publish.__main__"
    (item,) = [i for i in menu.actions(ctx) if i.label == "انتشار یک خروجی تأییدشده"]
    item.handler(ctx)
    assert fake.modules() == commands


def test_with_the_blur_off_the_render_asks_for_no_proof_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(menu, "privacy_blur_on", lambda: False)
    ctx, _, fake = context(tmp_path, answers=("plan.json", "RENDER"))
    menu.final_render(ctx, "tiktok")
    assert fake.modules() == ["-m vienna_daily.render --plan plan.json --platform tiktok"]


def test_a_broken_privacy_file_is_a_menu_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from vienna_daily.render import privacy_settings

    def broken() -> None:
        raise privacy_settings.PrivacyConfigError("bad file")

    monkeypatch.setattr(privacy_settings, "load_privacy_settings", broken)
    with pytest.raises(menu.MenuError, match="bad file"):
        menu.privacy_blur_on()
