"""The launcher menu for Hamid: every common task by number, no commands to remember.

    vienna.bat   (in the project folder; it starts this module with the project's .venv)

Rules:
- Every action prints the exact command before it runs and its exit code after.
- Errors are shown in plain words; the traceback goes to data/output/logs/menu.log.
- Heavy actions (ingest, facts, backup, restore, tests, update, rollback, migrations) hold
  menu-job.lock (core/job_lock, in .git; also taken by ingest --scan and run_detached), so
  no two heavy jobs run at once, and none starts while a publish holds publish.lock. A stale
  lock (its job crashed) is reported; the "Clear a stale job lock" item removes it.
- Risky actions need the exact word shown typed back (anything else: nothing runs);
  rollback --apply and migrate_db --apply also take a fresh store backup first.
- Restore goes only into a NEW, empty folder, never into data/store.
- Scene, privacy-proof and later-stage actions appear only when their commands exist. Publish is
  never run with anything that bypasses dry_run or the real_publish flag.
- Menu prompts and statuses are Persian; commands and tool output remain unchanged.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import math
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

import arabic_reshaper
from bidi import get_display
from rich.console import Console as RichConsole
from rich.text import Text

from vienna_daily.contracts import ContractError, RenderManifest, validate
from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.job_lock import (
    LOCK_NAME as JOB_LOCK_NAME,
)
from vienna_daily.core.job_lock import (
    JobLock,
    JobLockError,
    lock_dir,
    pid_alive,
)
from vienna_daily.core.job_lock import (
    lock_state as job_lock_state,
)
from vienna_daily.publish.core import file_sha256
from vienna_daily.publish.lock import LOCK_NAME as PUBLISH_LOCK
from vienna_daily.publish.lock import lock_state as publish_lock_state

log = logging.getLogger("vienna_daily.devtools.menu")
BACKUP_PREFIXES = ("store-files-", "db-")  # devtools/store_files, devtools/backup_db
TAG = re.compile(r"^v\d+\.\d+\.\d+$")
# Later stages: shown only when their `python -m` entry point exists.
SCENES = "vienna_daily.scenes"
PROOF = "vienna_daily.render.proof"
RENDER = "vienna_daily.render"
REVIEW = "vienna_daily.review"
PUBLISH = "vienna_daily.publish"
LATER_STAGES = ()


class MenuError(Exception):
    """A plain-words reason why an action did not run."""


class Screen(Protocol):
    def ask(self, prompt: str) -> str: ...
    def say(self, text: str = "") -> None: ...


class Console:
    def ask(self, prompt: str) -> str:
        return input(display_text(prompt))

    def say(self, text: str = "") -> None:
        if text.startswith("\n╭") and text.rstrip().endswith("╯"):
            RichConsole(markup=False, highlight=False, soft_wrap=True).print(_styled_menu(text))
            return
        print(display_text(text), flush=True)


def _styled_menu(text: str) -> Text:
    styled = Text()
    for index, line in enumerate(text.splitlines()):
        if index:
            styled.append("\n")
        if line.startswith(("╭", "├", "╰")):
            styled.append(line, style="yellow")
        elif line.startswith("│") and line.endswith("│"):
            content = line[1:-1]
            label = content.lstrip()
            color = (
                "cyan"
                if label.startswith("===")
                else "red"
                if label.startswith("0.")
                else "green"
                if re.match(r"\d+\.", label)
                else "yellow"
            )
            styled.append("│", style="yellow")
            styled.append(display_text(content), style=color)
            styled.append("│", style="yellow")
        else:
            styled.append(display_text(line))
    return styled


def display_text(text: str) -> str:
    """Shape Persian and reorder bidirectional text for a left-to-right console."""
    if not any("\u0600" <= char <= "\u06ff" for char in text):
        return text
    reshaped = str(arabic_reshaper.reshape(text))
    return str(get_display(reshaped, base_dir="R"))


def configure_console() -> None:
    """Use UTF-8 for this menu and Python commands started from it."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    os.environ["PYTHONIOENCODING"] = "utf-8"


Run = Callable[[Sequence[str]], int]  # run a command in the project folder, return exit code
Git = Callable[[Sequence[str]], "str | None"]  # git <args> output (stripped); None if git fails


@dataclass
class Context:
    root: Path
    python: str
    work_dir: Path
    output_dir: Path
    lock_dir: Path  # core/job_lock: the repository's .git folder (shared by worktrees)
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


@dataclass(frozen=True)
class Notice:
    label: str
    message: str


@dataclass(frozen=True)
class Submenu:
    label: str
    entries: tuple[MenuEntry, ...]


MenuEntry = Action | Notice | Submenu


@dataclass(frozen=True)
class MenuPage:
    title: str
    entries: tuple[MenuEntry, ...]
    is_root: bool = False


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
    result = "موفق" if code == 0 else "ناموفق"
    ctx.screen.say(f"کد خروج: {code} ({result})")
    return code


def run_all(ctx: Context, commands: Sequence[Sequence[str]]) -> bool:
    """Run commands in order; stop at the first one that fails."""
    for command in commands:
        if execute(ctx, command) != 0:
            ctx.screen.say("توقف: مرحلهٔ بالا ناموفق بود؛ مراحل بعدی اجرا نشدند.")
            return False
    return True


def typed(ctx: Context, word: str, what: str) -> bool:
    """True only if the user types `word` exactly."""
    answer = ctx.screen.ask(
        f"{what}\nبرای ادامه، {word} را دقیقاً وارد کنید؛ در غیر این صورت لغو می‌شود: "
    )
    if answer.strip() != word:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")
        return False
    return True


def ask_date(ctx: Context, default: date | None = None) -> str:
    hint = f" [{default.isoformat()}]" if default else ""
    text = ctx.screen.ask(f"تاریخ (YYYY-MM-DD){hint}: ").strip()
    if not text and default:
        return default.isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise MenuError(f"«{text}» تاریخ معتبری نیست؛ قالب نمونه: 2026-12-31") from None


# ------------------------------------------------------------------------------ lock


@contextlib.contextmanager
def job_lock(ctx: Context, job: str) -> Iterator[None]:
    """One heavy job at a time, shared with ingest and run_detached (core/job_lock)."""
    publish = publish_lock_state(ctx.store_dir / PUBLISH_LOCK, ctx.alive)
    if publish.status != "free":
        status = {"running": "در حال اجرا", "stale": "منقضی‌شده"}.get(publish.status, publish.status)
        raise MenuError(
            f"قفل انتشار در وضعیت {status} است ({publish.detail})؛ doctor جزئیات را نشان می‌دهد."
        )
    try:
        with JobLock(ctx.lock_dir, f"menu: {job}", alive=ctx.alive, pid=ctx.pid):
            yield
    except JobLockError:
        state = job_lock_state(ctx.lock_dir / JOB_LOCK_NAME, ctx.alive)
        if state.status == "running":
            raise MenuError(
                f"کار سنگین دیگری در حال اجرا است: {state.detail}. پس از پایان آن دوباره تلاش کنید."
            ) from None
        if state.status == "stale":
            raise MenuError(
                f"قفل کار منقضی شده است: {state.detail}. پس از بررسی کار نیمه‌تمام، "
                "گزینهٔ پاک‌کردن قفل منقضی‌شده را اجرا کنید."
            ) from None
        raise MenuError(
            "گرفتن قفل کار ناموفق بود؛ وضعیت قفل را بررسی و دوباره تلاش کنید."
        ) from None


# --------------------------------------------------------------------------- actions


def health_doctor(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.doctor"))


def health_pipeline(ctx: Context) -> None:
    day = ask_date(ctx, ctx.today())
    execute(ctx, ctx.py("-m", "vienna_daily.pipeline", "--date", day))


def health_version(ctx: Context) -> None:
    import vienna_daily

    branch = ctx.git(["branch", "--show-current"]) or "HEAD جداشده"
    commit = ctx.git(["rev-parse", "--short", "HEAD"]) or "نامشخص"
    dirty = " + تغییرات ثبت‌نشده" if ctx.git(["status", "--porcelain"]) else ""
    ctx.screen.say(f"نسخه {vienna_daily.__version__}، شاخه {branch}، commit {commit}{dirty}")
    flags = ctx.flags_on()
    ctx.screen.say(f"قابلیت‌های فعال: {', '.join(flags) if flags else 'هیچ‌کدام'}")


def footage_scan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--scan"))


def footage_list(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--list"))


def footage_proxies(ctx: Context) -> None:
    ctx.screen.say("پروکسی‌های غایب یا قدیمی ساخته می‌شوند؛ بازسازی کامل حدود 15 دقیقه زمان می‌برد.")
    execute(ctx, ctx.py("-m", "vienna_daily.ingest", "--scan", "--proxies"))


def rendered_video_status(ctx: Context, video: Path) -> tuple[bool, str]:
    manifest_path = video.with_suffix(".json")
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = validate(RenderManifest, manifest_data, str(manifest_path))
    except FileNotFoundError:
        return False, "گزارش رندر کنار فایل پیدا نشد."
    except (OSError, UnicodeError, json.JSONDecodeError, ContractError) as exc:
        return False, f"گزارش رندر قابل‌استفاده نیست: {exc}"

    output = Path(manifest.output.path)
    if not output.is_absolute():
        output = ctx.root / output
    if output.resolve() != video.resolve():
        return False, "مسیر فایل در گزارش رندر با این ویدیو مطابقت ندارد."
    if manifest.output.role != "video":
        return False, "نقش خروجی در گزارش رندر «video» نیست."
    if manifest.output.sha256 is None:
        return False, "گزارش رندر checksum ویدیو را ندارد."

    try:
        before = video.stat()
        checksum = file_sha256(video)
        after = video.stat()
    except OSError as exc:
        return False, f"خواندن فایل ویدیو ممکن نشد: {exc}"
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        return False, "فایل هنگام بررسی تغییر کرد."
    if after.st_size != manifest.output.size or checksum != manifest.output.sha256:
        return False, "اندازه یا checksum ویدیو با گزارش رندر مطابقت ندارد."
    if not manifest.qa:
        return False, "کنترل کیفیت در گزارش رندر ثبت نشده است."
    failed = [check.name for check in manifest.qa if not check.ok]
    if failed:
        return False, f"کنترل کیفیت ناموفق: {', '.join(failed)}"
    return True, "همهٔ کنترل‌های QA موفق هستند."


def rendered_video_list(ctx: Context) -> None:
    try:
        videos = sorted(
            (
                path
                for path in ctx.output_dir.rglob("*")
                if path.is_file() and path.suffix.lower() == ".mp4"
            ),
            key=lambda path: path.relative_to(ctx.output_dir).as_posix().casefold(),
        )
    except FileNotFoundError:
        videos = []
    except OSError as exc:
        raise MenuError(f"فهرست ویدیوهای {ctx.output_dir} خوانده نشد: {exc}") from exc

    statuses = [(video, *rendered_video_status(ctx, video)) for video in videos]
    ready = sum(is_ready for _, is_ready, _ in statuses)
    ctx.screen.say("مسیر پوشهٔ خروجی:")
    ctx.screen.say(str(ctx.output_dir))
    ctx.screen.say(f"تعداد ویدیوهای رندرشده: {len(videos)}")
    ctx.screen.say(f"آمادهٔ بازبینی با گزارش و QA موفق: {ready}")
    if not videos:
        ctx.screen.say("هنوز فایل MP4 رندرشده‌ای در پوشهٔ خروجی وجود ندارد.")
        return
    for video, is_ready, detail in statuses:
        ctx.screen.say(video.relative_to(ctx.output_dir).as_posix())
        state = "آمادهٔ بازبینی" if is_ready else "نیازمند بررسی"
        ctx.screen.say(f"وضعیت: {state} — {detail}")


def fact_make(ctx: Context) -> None:
    day = ask_date(ctx, ctx.today())
    if typed(ctx, "yes", f"ساخت Fact برای {day} از Gemini استفاده می‌کند و هزینهٔ توکنی دارد."):
        execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", "--date", day))


def fact_pending(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", "--pending"))


def fact_review(ctx: Context) -> None:
    day = ask_date(ctx)
    choice = ctx.screen.ask("a = تأیید، r = رد؛ هر ورودی دیگری لغو می‌کند: ").strip().lower()
    flag = {"a": "--approve", "r": "--reject"}.get(choice)
    if flag is None:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")
        return
    execute(ctx, ctx.py("-m", "vienna_daily.content.daily_fact", flag, day))


def required(ctx: Context, prompt: str, what: str) -> str:
    value = ctx.screen.ask(prompt).strip()
    if not value:
        raise MenuError(f"وارد کردن «{what}» الزامی است.")
    return value


def scene_make(ctx: Context) -> None:
    day = ask_date(ctx, ctx.today())
    mode = ctx.screen.ask("d = فقط dry-run، p = ساخت طرح پیشنهادی؛ هر ورودی دیگری لغو می‌کند: ")
    if mode.strip().lower() == "d":
        execute(ctx, ctx.py("-m", SCENES, "--date", day, "--dry-run"))
        return
    if mode.strip().lower() != "p":
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")
        return

    command = ctx.py("-m", SCENES, "--date", day)
    supersede = ctx.screen.ask("طرح تأییدشده جایگزین شود؟ نام فایل را وارد کنید یا خالی بگذارید: ")
    if supersede.strip():
        reason = required(ctx, "دلیل جایگزینی طرح: ", "دلیل")
        command.extend(("--supersede", supersede.strip(), "--reason", reason))
    if typed(ctx, "PLAN", f"ساخت طرح پیشنهادی نماها برای {day}."):
        execute(ctx, command)


def scene_decision(ctx: Context) -> None:
    plan = required(ctx, "نام فایل طرح نماها: ", "نام فایل طرح")
    choice = ctx.screen.ask("a = تأیید، r = رد؛ هر ورودی دیگری لغو می‌کند: ").strip().lower()
    flag, confirmation = {
        "a": ("--approve", "APPROVE"),
        "r": ("--reject", "REJECT"),
    }.get(choice, (None, None))
    if flag is None or confirmation is None:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")
        return
    note = ctx.screen.ask("یادداشت بررسی (برای رد کردن Enter بزنید): ").strip()
    command = ctx.py("-m", SCENES, flag, plan)
    if note:
        command.extend(("--note", note))
    decision = "تأیید" if flag == "--approve" else "رد"
    if typed(ctx, confirmation, f"{decision} طرح {plan}."):
        execute(ctx, command)


def scene_sheet(ctx: Context) -> None:
    plan = required(ctx, "نام فایل طرح نماها: ", "نام فایل طرح")
    execute(ctx, ctx.py("-m", SCENES, "--sheet", plan))


def scene_reject_range(ctx: Context) -> None:
    clip = required(ctx, "نام فایل کلیپ یا بخشی یکتا از آن: ", "کلیپ")
    start = required(ctx, "زمان شروع برحسب ثانیه: ", "زمان شروع")
    end = required(ctx, "زمان پایان برحسب ثانیه: ", "زمان پایان")
    try:
        start_value, end_value = float(start), float(end)
    except ValueError:
        raise MenuError("زمان شروع و پایان باید برحسب ثانیه باشند؛ برای نمونه 230 و 262.") from None
    if (
        not math.isfinite(start_value)
        or not math.isfinite(end_value)
        or not (0 <= start_value < end_value)
    ):
        raise MenuError("بازه باید متناهی باشد و شرط‌های start >= 0 و end > start را رعایت کند.")
    reason = required(ctx, "دلیل رد این بازه: ", "دلیل")
    command = ctx.py("-m", SCENES, "--reject-range", clip, start, end, "--reason", reason)
    if typed(ctx, "REJECT", f"رد بازهٔ کلیپ {clip} از {start} تا {end} ثانیه."):
        execute(ctx, command)


def scene_test_crop(ctx: Context) -> None:
    plan = required(ctx, "نام فایل طرح نماها: ", "نام فایل طرح")
    shot = required(ctx, "شناسهٔ نما (برای نمونه s003): ", "شناسهٔ نما")
    seconds = ctx.screen.ask("مدت پیش‌نمایش برحسب ثانیه (خالی = 10): ").strip()
    command = ctx.py("-m", SCENES, "--test-crop", plan, "--shot", shot)
    if seconds:
        try:
            length = float(seconds)
        except ValueError:
            raise MenuError("مدت پیش‌نمایش باید عددی بین 0 و 60 ثانیه باشد.") from None
        if not math.isfinite(length) or not 0 < length <= 60:
            raise MenuError("مدت پیش‌نمایش باید بیشتر از 0 و حداکثر 60 ثانیه باشد.")
        command.extend(("--seconds", seconds))
    execute(ctx, command)


def privacy_proof(ctx: Context) -> None:
    plan = required(ctx, "نام فایل طرح تأییدشده: ", "نام فایل طرح")
    if typed(
        ctx,
        "PROVE",
        f"تحلیل طرح تأییدشدهٔ {plan}؛ پیش از رندر، همهٔ برگه‌های بررسی را بازبینی کنید.",
    ):
        execute(ctx, ctx.py("-m", PROOF, "--plan", plan))


def privacy_blur_on() -> bool:
    from vienna_daily.render.privacy_settings import PrivacyConfigError, load_privacy_settings

    try:
        return load_privacy_settings().enabled
    except PrivacyConfigError as exc:
        raise MenuError(str(exc)) from None


def final_render(ctx: Context, platform: str | None = None) -> None:
    plan = required(ctx, "نام فایل طرح تأییدشده: ", "نام فایل طرح")
    target = f" پلتفرم {platform}" if platform else " همهٔ پلتفرم‌ها"
    blur = privacy_blur_on()
    if not blur:
        ctx.screen.say(
            "محوسازی حریم خصوصی خاموش است (enabled: false در config/privacy.yaml)؛ "
            "چهره‌ها و پلاک‌ها در ویدیو دیده می‌شوند."
        )
    if blur and not typed(
        ctx,
        "REVIEWED",
        "همهٔ برگه‌های privacy proof این طرح را شخصاً بازبینی کرده‌اید؟",
    ):
        return
    if typed(
        ctx,
        "RENDER",
        f"رندر نهایی برای{target} از طرح تأییدشدهٔ {plan}. خروجی‌های قبلی جایگزین نمی‌شوند.",
    ):
        command = ctx.py("-m", RENDER, "--plan", plan)
        if blur:
            command.append("--privacy-proof-reviewed")
        if platform:
            command.extend(["--platform", platform])
        execute(ctx, command)


def final_render_platform(platform: str | None) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        final_render(ctx, platform)

    return run


def review_prepare(ctx: Context, platform: str | None = None) -> None:
    day = ask_date(ctx, ctx.today())
    target = f" پلتفرم {platform}" if platform else " همهٔ پلتفرم‌های پیکربندی‌شده"
    if typed(
        ctx,
        "PREPARE",
        f"بستهٔ بازبینی Stage 8 برای {day} و{target} ساخته می‌شود؛ "
        "فقط ویدیوهای دارای Manifest معتبر و QA موفق پذیرفته می‌شوند. "
        "هیچ API یا کلیدی خوانده نمی‌شود و چیزی آپلود نخواهد شد.",
    ):
        command = ctx.py("-m", REVIEW, "--date", day)
        if platform:
            command.extend(["--platform", platform])
        execute(ctx, command)


def review_prepare_platform(platform: str | None) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        review_prepare(ctx, platform)

    return run


def review_decide(ctx: Context, platform: str | None = None) -> None:
    plan = required(ctx, "مسیر فایل publish_plan_*.json: ", "فایل طرح انتشار")
    choice = ctx.screen.ask("a = تأیید همین خروجی، r = رد همین خروجی؛ هر ورودی دیگری لغو می‌کند: ")
    flag, confirmation = {
        "a": ("--approve", "APPROVE"),
        "r": ("--reject", "REJECT"),
    }.get(choice.strip().lower(), (None, None))
    if flag is None or confirmation is None:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")
        return
    action = "تأیید" if flag == "--approve" else "رد"
    target = f"پلتفرم {platform}" if platform else "پلتفرم درج‌شده در طرح"
    if typed(
        ctx,
        confirmation,
        f"{action} فقط همین خروجی {target}؛ تصمیم جداگانه برای هر پروفایل ثبت می‌شود. "
        "هیچ چیزی آپلود نخواهد شد.",
    ):
        command = ctx.py("-m", REVIEW, flag, plan, "--confirm", confirmation)
        if platform:
            command.extend(["--platform", platform])
        execute(ctx, command)


def review_decide_platform(platform: str | None) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        review_decide(ctx, platform)

    return run


def publish_output(ctx: Context) -> None:
    """The publish command itself decides between a dry run and a real upload."""
    plan = required(ctx, "مسیر فایل publish_plan_*.json تأییدشده: ", "فایل طرح انتشار")
    command = ctx.py("-m", PUBLISH, "--plan", plan)
    choice = ctx.screen.ask("d = اجرای آزمایشی (بدون آپلود)، u = آپلود واقعی: ").strip().lower()
    if choice == "d":
        execute(ctx, command)
    elif choice == "u":
        if typed(
            ctx,
            "PUBLISH",
            "آپلود واقعی همین یک خروجی. فقط وقتی انجام می‌شود که dry_run خاموش، real_publish "
            "روشن و این خروجی تأیید شده باشد. در اینستاگرام ویدیو بلافاصله عمومی می‌شود.",
        ):
            execute(ctx, [*command, "--confirm", "PUBLISH"])
    else:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")


def backup_commands(ctx: Context) -> list[list[str]]:
    """The full backup: the files of data/store, then the databases (both verified)."""
    return [
        ctx.py("-m", "vienna_daily.devtools.store_files", "backup"),
        ctx.py("-m", "vienna_daily.devtools.backup_db"),
    ]


def safety_backup(ctx: Context) -> None:
    ctx.screen.say(
        "از فایل‌های Fact، سوابق اجرا، طرح نماها و بازه‌های ردشده "
        "(data/store/runs/، content/، shot_plans/، shot_rejects/) و پایگاه‌های داده "
        "(content.db، publish.db، clips.db) نسخهٔ پشتیبان می‌گیرد و هر نسخه را بررسی می‌کند."
    )
    # Both run even if the first fails: they are independent (before rollback / migrate, a
    # failed backup stops everything instead: run_all).
    codes = [execute(ctx, command) for command in backup_commands(ctx)]
    if any(codes):
        ctx.screen.say("نسخهٔ پشتیبان کامل نیست؛ مرحلهٔ ناموفق را در بالا ببینید.")


def backups(ctx: Context) -> list[Path]:
    if ctx.backup_dir is None:
        raise MenuError("پوشهٔ پشتیبان تنظیم نشده است (paths.backup_dir در config/settings.yaml).")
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
    ctx.screen.say(f"نسخه‌های پشتیبان در {ctx.backup_dir}: {len(found)}")
    for number, folder in enumerate(found, 1):
        ctx.screen.say(f"  {number:>2}  {folder.name}")


def safety_restore(ctx: Context) -> None:
    found = backups(ctx)
    if not found:
        raise MenuError("نسخهٔ پشتیبانی برای بازیابی وجود ندارد.")
    safety_list(ctx)
    text = ctx.screen.ask("شمارهٔ نسخهٔ پشتیبانی را که می‌خواهید بازیابی شود وارد کنید: ").strip()
    if not text.isdigit() or not 1 <= int(text) <= len(found):
        raise MenuError(f"«{text}» شماره‌ای معتبر از فهرست نیست.")
    source = found[int(text) - 1]
    dest = Path(ctx.screen.ask("مسیر کامل یک پوشهٔ جدید برای بازیابی: ").strip().strip('"'))
    if not dest.is_absolute():
        raise MenuError("مسیر کامل وارد کنید؛ برای نمونه D:\\ViennaDaily-restore")
    resolved, store = dest.resolve(), ctx.store_dir.resolve()
    if resolved == store or store in resolved.parents or resolved in store.parents:
        raise MenuError(
            "بازیابی نباید داخل data/store یا پوشه‌های والد آن انجام شود؛ پوشهٔ دیگری انتخاب کنید."
        )
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise MenuError(f"{dest} پوشه‌ای جدید و خالی نیست.")
    if source.name.startswith("db-"):
        databases = sorted(source.glob("*.db"))
        if len(databases) != 1:
            raise MenuError(f"{source.name} باید دقیقاً یک فایل .db داشته باشد؛ بازیابی انجام نشد.")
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
    if typed(ctx, "RESTORE", f"بازیابی {source.name} در {dest}."):
        execute(ctx, command)


def maint_tests(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "pytest"))


def maint_update(ctx: Context) -> None:
    branch = ctx.git(["branch", "--show-current"])
    if branch is None:
        raise MenuError("git در دسترس نیست؛ بررسی کنید نصب شده باشد. هیچ تغییری اعمال نشد.")
    if branch != "main":
        raise MenuError(
            f"به‌روزرسانی فقط روی main انجام می‌شود؛ شاخهٔ فعلی «{branch or 'بدون شاخه'}» است."
        )
    status = ctx.git(["status", "--porcelain"])
    if status is None:
        raise MenuError("دریافت وضعیت git ناموفق بود؛ هیچ تغییری اعمال نشد.")
    if status:
        raise MenuError("برای به‌روزرسانی، پوشه باید بدون تغییر ثبت‌نشده باشد.")
    run_all(
        ctx,
        [
            ["git", "pull", "--ff-only"],
            ctx.py("-m", "pip", "install", "-c", "requirements.txt", "-e", ".[dev]"),
            ctx.py("-m", "vienna_daily.devtools.doctor"),
        ],
    )


def ask_tag(ctx: Context) -> str:
    tag = ctx.screen.ask("برچسب انتشار (برای نمونه v0.2.0): ").strip()
    if not TAG.match(tag):
        raise MenuError(f"«{tag}» برچسب انتشار معتبری نیست؛ نمونه: v0.2.0")
    return tag


def maint_rollback_plan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.rollback", ask_tag(ctx)))


def maint_rollback_apply(ctx: Context) -> None:
    tag = ask_tag(ctx)
    if execute(ctx, ctx.py("-m", "vienna_daily.devtools.rollback", tag)) != 0:
        raise MenuError("طرح بازگشت رد شد؛ هیچ تغییری اعمال نشد.")
    if typed(
        ctx,
        tag,
        f"پروژه به {tag} برمی‌گردد؛ ابتدا از فایل‌ها و پایگاه‌های داده نسخهٔ پشتیبان تازه می‌گیریم.",
    ):
        run_all(
            ctx,
            [*backup_commands(ctx), ctx.py("-m", "vienna_daily.devtools.rollback", tag, "--apply")],
        )


def maint_migrate_plan(ctx: Context) -> None:
    execute(ctx, ctx.py("-m", "vienna_daily.devtools.migrate_db"))


def maint_migrate_apply(ctx: Context) -> None:
    if execute(ctx, ctx.py("-m", "vienna_daily.devtools.migrate_db")) != 0:
        raise MenuError("طرح مهاجرت ناموفق بود؛ هیچ تغییری اعمال نشد.")
    if typed(
        ctx,
        "MIGRATE",
        "پایگاه‌های دادهٔ اصلی مهاجرت می‌کنند؛ ابتدا از فایل‌ها و پایگاه‌های داده نسخهٔ پشتیبان می‌گیریم.",
    ):
        run_all(
            ctx,
            [*backup_commands(ctx), ctx.py("-m", "vienna_daily.devtools.migrate_db", "--apply")],
        )


def maint_clear_lock(ctx: Context) -> None:
    status = ctx.py("-m", "vienna_daily.core.job_lock", "status")
    if execute(ctx, status) == 0:
        ctx.screen.say("قفل کار آزاد است؛ چیزی برای پاک‌کردن وجود ندارد.")
        return
    if typed(
        ctx,
        "CLEAR",
        "قفل کار را فقط زمانی پاک کنید که منقضی شده باشد (کار متوقف شده) و نتیجهٔ نیمه‌کارهٔ "
        "آن را بررسی کرده باشید. قفل کارِ در حال اجرا هرگز پاک نمی‌شود.",
    ):
        execute(ctx, ctx.py("-m", "vienna_daily.core.job_lock", "clear"))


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
    answer = ctx.screen.ask("میان‌بر «Vienna Daily» روی دسکتاپ ساخته شود؟ (y/N): ")
    if answer.strip().lower() == "y":
        execute(ctx, shortcut_command(ctx.root))
    else:
        ctx.screen.say("لغو شد؛ هیچ کاری اجرا نشد.")


def later_stage(module: str) -> Callable[[Context], None]:
    def run(ctx: Context) -> None:
        execute(ctx, ctx.py("-m", module))

    return run


def actions(ctx: Context) -> list[Action]:
    found = [
        Action("1 سلامت", "بررسی نصب (doctor)", health_doctor),
        Action("1 سلامت", "نمایش نسخه، شاخه، commit و قابلیت‌های فعال", health_version),
        Action("1 سلامت", "وضعیت یک تاریخ در خط تولید و قدم بعدی (pipeline)", health_pipeline),
        Action(
            "9 ویدیوهای آماده",
            "فهرست ویدیوهای رندرشده و آمادهٔ بازبینی",
            rendered_video_list,
        ),
        Action("2 ویدیوها", "پویش پوشهٔ ویدیوها", footage_scan, heavy=True),
        Action("2 ویدیوها", "فهرست کلیپ‌ها", footage_list),
        Action("2 ویدیوها", "ساخت یا به‌روزرسانی proxyها", footage_proxies, heavy=True),
        Action(
            "3 Fact روزانه", "ساخت Fact برای یک تاریخ (Gemini، هزینه‌دار)", fact_make, heavy=True
        ),
        Action("3 Fact روزانه", "فهرست Factهای منتظر بررسی", fact_pending),
        Action("3 Fact روزانه", "تأیید یا رد Fact", fact_review, heavy=True),
        Action(
            "4 ایمنی",
            "تهیهٔ نسخهٔ پشتیبان از data/store و پایگاه‌های داده",
            safety_backup,
            heavy=True,
        ),
        Action("4 ایمنی", "فهرست نسخه‌های پشتیبان", safety_list),
        Action("4 ایمنی", "بازیابی نسخهٔ پشتیبان در پوشه‌ای جدید", safety_restore, heavy=True),
        Action("5 نگهداری", "اجرای تست‌ها", maint_tests, heavy=True),
        Action(
            "5 نگهداری", "به‌روزرسانی (فقط main: pull، نصب دوباره، doctor)", maint_update, heavy=True
        ),
        Action("5 نگهداری", "نمایش طرح بازگشت به یک انتشار", maint_rollback_plan),
        Action("5 نگهداری", "اجرای بازگشت (ابتدا پشتیبان‌گیری)", maint_rollback_apply, heavy=True),
        Action("5 نگهداری", "نمایش طرح مهاجرت پایگاه داده", maint_migrate_plan),
        Action(
            "5 نگهداری",
            "اجرای مهاجرت پایگاه داده (ابتدا پشتیبان‌گیری)",
            maint_migrate_apply,
            heavy=True,
        ),
        Action("5 نگهداری", "پاک‌کردن قفل منقضی‌شدهٔ کار (پس از توقف)", maint_clear_lock),
        Action("5 نگهداری", "ساخت میان‌بر روی دسکتاپ", maint_shortcut),
    ]
    if ctx.module_exists(f"{SCENES}.__main__"):
        found.extend(
            [
                Action("6 طرح صحنه", "ساخت طرح نماها یا اجرای dry-run", scene_make, heavy=True),
                Action(
                    "6 طرح صحنه",
                    "تأیید یا رد طرح نماها",
                    scene_decision,
                    heavy=True,
                ),
                Action("6 طرح صحنه", "بازسازی برگهٔ نماها", scene_sheet, heavy=True),
                Action(
                    "6 طرح صحنه",
                    "رد بازه‌ای از کلیپ",
                    scene_reject_range,
                    heavy=True,
                ),
                Action("6 طرح صحنه", "ساخت برش آزمایشی 9:16", scene_test_crop, heavy=True),
            ]
        )
    if ctx.module_exists(PROOF):
        found.append(
            Action(
                "7 بررسی حریم خصوصی",
                "ساخت برگه‌های بررسی حریم خصوصی برای طرح تأییدشده",
                privacy_proof,
                heavy=True,
            )
        )
    if ctx.module_exists(f"{RENDER}.__main__"):
        found.extend(
            [
                Action(
                    "8 مراحل بعدی",
                    "رندر جداگانه — یوتیوب",
                    final_render_platform("youtube"),
                    heavy=True,
                ),
                Action(
                    "8 مراحل بعدی",
                    "رندر جداگانه — اینستاگرام",
                    final_render_platform("instagram"),
                    heavy=True,
                ),
                Action(
                    "8 مراحل بعدی",
                    "رندر جداگانه — تیک‌تاک",
                    final_render_platform("tiktok"),
                    heavy=True,
                ),
                Action(
                    "8 مراحل بعدی",
                    "رندر جداگانه — فیسبوک",
                    final_render_platform("facebook"),
                    heavy=True,
                ),
                Action(
                    "8 مراحل بعدی",
                    "رندر برای همهٔ پلتفرم‌ها",
                    final_render_platform(None),
                    heavy=True,
                ),
            ]
        )
    if ctx.module_exists(f"{REVIEW}.__main__"):
        for platform in ("youtube", "instagram", "tiktok", "facebook"):
            found.append(
                Action(
                    f"10 بررسی انتشار {platform}",
                    "ساخت بستهٔ بازبینی (بدون آپلود)",
                    review_prepare_platform(platform),
                    heavy=True,
                )
            )
            found.append(
                Action(
                    f"10 بررسی انتشار {platform}",
                    "تأیید یا رد یک خروجی به‌صورت مستقل",
                    review_decide_platform(platform),
                    heavy=True,
                )
            )
        found.append(
            Action(
                "10 بررسی انتشار all",
                "ساخت بستهٔ بازبینی برای همهٔ پلتفرم‌ها",
                review_prepare_platform(None),
                heavy=True,
            )
        )
        found.append(
            Action(
                "10 بررسی انتشار all",
                "تأیید یا رد یک خروجی مشخص",
                review_decide_platform(None),
                heavy=True,
            )
        )
    if ctx.module_exists(f"{PUBLISH}.__main__"):
        found.append(Action("10 بررسی انتشار all", "انتشار یک خروجی تأییدشده", publish_output))
    return found


def menu_tree(ctx: Context) -> MenuPage:
    grouped: dict[str, list[Action]] = {}
    for action in actions(ctx):
        grouped.setdefault(action.group, []).append(action)

    def action_submenu(
        group: str, label: str, selected_entries: Sequence[MenuEntry] | None = None
    ) -> Submenu | None:
        entries = tuple(grouped.get(group, ()) if selected_entries is None else selected_entries)
        return Submenu(label, entries) if entries else None

    def platform_submenu(label: str, platform: str) -> Submenu | Notice:
        group = f"10 بررسی انتشار {platform}"
        entries = tuple(grouped.get(group, ()))
        if entries:
            return Submenu(
                label,
                (
                    *entries,
                    Notice(
                        "انتشار واقعی هنوز فعال نیست",
                        "اتصال API رسمی این پلتفرم پیاده‌سازی نشده است؛ "
                        "این بخش فقط بستهٔ بازبینی Stage 8 را می‌سازد و چیزی آپلود نمی‌کند.",
                    ),
                ),
            )
        return Notice(
            "فرمان بازبینی Stage 8 در دسترس نیست",
            "بستهٔ بازبینی بدون آپلود اجرا نمی‌شود.",
        )

    scene_actions = tuple(grouped.get("6 طرح صحنه", ()))
    plan_handlers = {scene_make, scene_decision}
    plan_actions = tuple(action for action in scene_actions if action.handler in plan_handlers)
    analysis_actions = tuple(
        action for action in scene_actions if action.handler not in plan_handlers
    )
    ingest_entries = [
        action_submenu("2 ویدیوها", "ویدیوهای خام و پروکسی‌ها"),
        action_submenu("6 طرح صحنه", "تحلیل صحنه‌ها", analysis_actions),
        action_submenu("7 بررسی حریم خصوصی", "ساخت برگه‌های بررسی حریم خصوصی"),
    ]
    render_actions = tuple(grouped.get("8 مراحل بعدی", ()))
    video_entries = tuple(grouped.get("9 ویدیوهای آماده", ()))
    render_entries: tuple[MenuEntry, ...] = video_entries + (
        render_actions
        if render_actions
        else (Notice("فرمان رندر در دسترس نیست", "رندر تا زمان آماده‌شدن فرمان CLI اجرا نمی‌شود."),)
    )
    content_submenus = (
        action_submenu("3 Fact روزانه", "تولید و تأیید Fact روزانه"),
        action_submenu("6 طرح صحنه", "ساخت و تأیید پلان نماها", plan_actions),
    )
    status_submenus = (
        action_submenu("1 سلامت", "سلامت، وضعیت و نسخه"),
        action_submenu("4 ایمنی", "پشتیبان‌گیری و بازیابی"),
        action_submenu("5 نگهداری", "تنظیمات و ابزارهای نگهداری"),
    )

    return MenuPage(
        "منوی اصلی",
        (
            Submenu(
                "اسکن و حریم خصوصی (Ingest, Scene Analysis & Privacy Proofs Review)",
                tuple(entry for entry in ingest_entries if entry is not None),
            ),
            Submenu(
                "مدیریت محتوا و پلان (Content Fact Approval & Shot Plans)",
                tuple(entry for entry in content_submenus if entry is not None),
            ),
            Submenu(
                "رندر و تدوین نهایی (Render Chain Stage 7d, Final Render & QA)",
                (Submenu("رندر نهایی و QA", render_entries),),
            ),
            Submenu(
                "آپلود و انتشار (Upload & Publish)",
                (
                    platform_submenu("یوتیوب (YouTube)", "youtube"),
                    platform_submenu("اینستاگرام (Instagram)", "instagram"),
                    platform_submenu("تیک‌تاک (TikTok)", "tiktok"),
                    platform_submenu("فیسبوک (Facebook)", "facebook"),
                    platform_submenu("بستهٔ بازبینی Stage 8 / would-upload", "all"),
                ),
            ),
            Submenu(
                "وضعیت و تنظیمات (Status, Reports & Settings)",
                tuple(entry for entry in status_submenus if entry is not None),
            ),
        ),
        is_root=True,
    )


# ------------------------------------------------------------------------------ menu


def render(ctx: Context, page: MenuPage) -> str:
    if page.is_root:
        branch = ctx.git(["branch", "--show-current"]) or "HEAD جداشده"
        commit = ctx.git(["rev-parse", "--short", "HEAD"]) or "?"
        title = f"منوی Vienna Daily ({branch} @ {commit})"
    else:
        title = page.title
    content = [f"=== {title} ==="]
    for number, entry in enumerate(page.entries, 1):
        content.append(f"   {number}. {entry.label}")
    content.append("    0. خروج" if page.is_root else "    0. بازگشت به منوی اصلی")
    width = max(24, max(len(line) for line in content))
    top = f"╭{'─' * (width + 2)}╮"
    divider = f"├{'─' * (width + 2)}┤"
    bottom = f"╰{'─' * (width + 2)}╯"
    lines = [top, f"│ {content[0].ljust(width)} │", divider]
    lines.extend(f"│ {line.ljust(width)} │" for line in content[1:])
    lines.append(bottom)
    return "\n" + "\n".join(lines)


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
            with job_lock(ctx, item.label):
                item.handler(ctx)
        else:
            item.handler(ctx)
    except MenuError as exc:
        ctx.screen.say(f"انجام نشد: {exc}")
    except KeyboardInterrupt:
        ctx.screen.say("عملیات با Ctrl+C متوقف شد.")
    except Exception:  # the menu must survive any action's error
        log_error = _log_traceback(ctx.log_file)
        if log_error is None:
            ctx.screen.say(f"خطای پیش‌بینی‌نشده رخ داد؛ جزئیات در {ctx.log_file} ثبت شده است.")
        else:
            ctx.screen.say(
                f"خطای پیش‌بینی‌نشده رخ داد؛ ثبت جزئیات در {ctx.log_file} ناموفق بود: {log_error}"
            )


def _log_traceback(path: Path) -> str | None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc() + "\n")
    except OSError as exc:
        return str(exc)
    return None


def loop(ctx: Context) -> int:
    root = menu_tree(ctx)
    page = root
    while True:
        ctx.screen.say(render(ctx, page))
        try:
            answer = ctx.screen.ask("شمارهٔ گزینه را وارد کنید: ")
        except (EOFError, KeyboardInterrupt):
            return 0
        number = choose(answer, len(page.entries))
        if number is None:
            ctx.screen.say(f"عددی بین 0 تا {len(page.entries)} وارد کنید.")
            continue
        if number == 0:
            if page.is_root:
                return 0
            page = root
            continue
        entry = page.entries[number - 1]
        if isinstance(entry, Submenu):
            page = MenuPage(entry.label, entry.entries)
            continue
        if isinstance(entry, Notice):
            ctx.screen.say(entry.message)
        else:
            ctx.screen.say(f"\n--- {entry.label} ---")
            perform(ctx, entry)
        try:
            ctx.screen.ask("\nبرای بازگشت به این فهرست Enter بزنید...")
        except (EOFError, KeyboardInterrupt):
            return 0


def _run_in(root: Path) -> Run:
    def run(command: Sequence[str]) -> int:
        try:
            return subprocess.run(list(command), cwd=root, check=False).returncode
        except OSError as exc:
            raise MenuError(f"اجرای {command[0]} آغاز نشد: {exc}") from exc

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
        output_dir=paths.output_dir,
        lock_dir=lock_dir(root, paths.work_dir),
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
    configure_console()
    screen = Console()
    try:
        ctx = build_context(screen)
    except Exception:  # shown in plain words, details in the log
        log_file = PROJECT_ROOT / "data" / "output" / "logs" / "menu.log"
        _log_traceback(log_file)
        screen.say(f"منو آغاز نشد؛ جزئیات در {log_file} ثبت شده است.")
        return 1
    return loop(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
