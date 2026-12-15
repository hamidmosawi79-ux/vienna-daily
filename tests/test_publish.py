"""vienna_daily.publish: two switches, the duplicate key, credentials only from .env or the
keyring and never stored or logged, and the publish log data/store/publish.db."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import KeyringError
from plugin_dummies.good import DummyPublisher

from vienna_daily.contracts import (
    PublishJob,
    PublishPlan,
    PublishRecord,
    PublishResult,
    ReviewDecision,
    publish_key,
    validate,
)
from vienna_daily.core import Config
from vienna_daily.core.credentials import (
    KEYRING_SERVICE,
    CredentialError,
    Credentials,
    read_credential,
    redact,
    secret_forms,
)
from vienna_daily.core.flags import Flags, load_flags
from vienna_daily.core.run_manifest import file_ref
from vienna_daily.edit.profiles import load_render_profiles
from vienna_daily.plugins.registry import PluginError, Registry, parse_plugins
from vienna_daily.publish import core
from vienna_daily.publish.core import is_real, publish
from vienna_daily.publish.log import (
    AlreadyPublishedError,
    PublishError,
    PublishLog,
)

FAKE_TOKEN = "fake-token-7f3a9c"  # not a real credential
DUMMIES = ("vienna_daily.plugins.", "plugin_dummies.")
PROFILES = load_render_profiles()
ON = Flags({"real_publish": True})
OFF = Flags()


def make_config(tmp_path: Path, dry_run: bool = False, token: str | None = FAKE_TOKEN) -> Config:
    return Config(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "data" / "work",
        store_dir=tmp_path / "data" / "store",
        output_dir=tmp_path / "data" / "output",
        timezone="Europe/Vienna",
        dry_run=dry_run,
        secrets={"DUMMY_TOKEN": token} if token else {},
    )


def registry(mode: str = "ok", extra: dict[str, Any] | None = None) -> Registry:
    return parse_plugins(
        {
            "config_version": 1,
            "active": {"fact_source": "gemini_daily", "overlay_template": "default"},
            "fact_sources": {
                "gemini_daily": {
                    "module": "vienna_daily.plugins.fact_source.gemini_daily:GeminiDailyFactSource",
                    "enabled": True,
                }
            },
            "overlay_templates": {
                "default": {
                    "module": "vienna_daily.plugins.overlay.default:DefaultOverlay",
                    "enabled": True,
                }
            },
            "publishers": {
                "dummy": {
                    "module": "plugin_dummies.good:DummyPublisher",
                    "enabled": True,
                    "settings": {"mode": mode},
                },
                **(extra or {}),
            },
        },
        allowed=DUMMIES,
    )


@pytest.fixture(autouse=True)
def _reset_calls() -> Iterator[None]:
    DummyPublisher.calls.clear()
    yield
    DummyPublisher.calls.clear()


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "out" / "2026-12-05_vertical.mp4"
    path.parent.mkdir()
    path.write_bytes(b"rendered video bytes")
    return path


def job(video: Path, profile: str = "vertical_9x16", platform: str = "dummy") -> PublishJob:
    return PublishJob(
        fact_date="2026-12-05", video=str(video), platform=platform, profile=profile, title="T"
    )


def clock() -> datetime:
    return datetime(2026, 12, 5, 18, 0)


def run(tmp_path: Path, video: Path, **kwargs: Any) -> Any:
    config = kwargs.pop("config", None) or make_config(tmp_path)
    selected_job = kwargs.pop("job", None) or job(video)
    settings = kwargs.pop("settings", ON)
    selected_registry = kwargs.pop("registry", None) or registry()
    if is_real(config, settings):
        resolved_video = Path(selected_job.video)
        if not resolved_video.is_absolute():
            resolved_video = config.project_root / resolved_video
        if resolved_video.is_file():
            write_approval(config, selected_job, resolved_video)
    return publish(
        selected_job,
        config,
        settings,
        selected_registry,
        PROFILES,
        clock,
        **kwargs,
    )


def write_approval(config: Config, publish_job: PublishJob, video: Path) -> None:
    fact = config.project_root / "approved_fact.json"
    fact.write_text('{"status":"approved"}', encoding="utf-8")
    manifest = video.with_suffix(".json")
    manifest.write_text('{"qa":"ok"}', encoding="utf-8")
    caption = video.parent / f"caption_{publish_job.profile}.txt"
    caption.write_text(
        f"{publish_job.title}\n\n{publish_job.description}\n",
        encoding="utf-8",
    )
    normalized_job = validate(
        PublishJob,
        {**publish_job.model_dump(), "video": str(video)},
        "test publish job",
    )
    result = PublishResult(
        key=publish_key(
            file_ref("video", video).sha256 or "",
            normalized_job.platform,
            normalized_job.profile,
        ),
        video_sha256=file_ref("video", video).sha256 or "",
        platform=normalized_job.platform,
        profile=normalized_job.profile,
        status="dry_run",
    )
    plan_path = video.parent / f"publish_plan_{normalized_job.profile}.json"
    plan = PublishPlan(
        created_at="2026-12-05T18:00:00+00:00",
        job=normalized_job,
        result=result,
        fact=file_ref("fact", fact),
        caption=file_ref("caption", caption),
        video=file_ref("video", video),
        render_manifest=file_ref("render_manifest", manifest),
        successful_qa=("profile",),
    )
    plan_path.write_text(plan.model_dump_json(), encoding="utf-8")
    decision = ReviewDecision(
        plan=file_ref("publish_plan", plan_path),
        decision="approved",
        decided_at="2026-12-05T18:00:00+00:00",
    )
    decision_path = video.parent / f"review_decision_{normalized_job.profile}.json"
    decision_path.write_text(decision.model_dump_json(), encoding="utf-8")


def db_rows(tmp_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(tmp_path / "data" / "store" / "publish.db")
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM publish_log ORDER BY key")]
    finally:
        conn.close()


# ----------------------------------------------------------------------------- the switches


@pytest.mark.parametrize(
    ("dry_run", "settings", "reason"),
    [
        (True, OFF, "dry_run is true"),
        (True, ON, "dry_run is true"),
        (False, OFF, "the real_publish flag is off"),
    ],
)
def test_without_both_switches_no_publisher_is_ever_called(
    tmp_path: Path,
    video: Path,
    dry_run: bool,
    settings: Flags,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def no_credentials(config: Config, name: str) -> str:
        raise AssertionError("a dry run must not read credentials")

    caplog.set_level(logging.INFO, logger="vienna_daily.publish.core")
    result = run(
        tmp_path,
        video,
        config=make_config(tmp_path, dry_run=dry_run),
        settings=settings,
        read=no_credentials,
    )
    assert result.status == "dry_run"
    assert DummyPublisher.calls == []
    assert not (tmp_path / "data" / "store" / "publish.db").exists()  # not even created
    assert f"DRY RUN ({reason}" in caplog.text


def test_publishing_is_off_by_default() -> None:
    assert Config(Path(), Path(), Path(), Path(), Path(), "Europe/Vienna").dry_run is True
    assert not Flags().is_on("real_publish")
    assert not load_flags().is_on("real_publish")  # the committed config/flags.yaml
    assert not is_real(make_config(Path(), dry_run=False), OFF)
    assert not is_real(make_config(Path(), dry_run=True), ON)
    assert is_real(make_config(Path(), dry_run=False), ON)


def test_real_publish_needs_an_individual_stage8_approval(tmp_path: Path, video: Path) -> None:
    config = make_config(tmp_path, dry_run=False)
    with pytest.raises(PublishError, match="requires an approved Stage 8 plan"):
        publish(job(video), config, ON, registry(), PROFILES, clock)
    assert DummyPublisher.calls == []
    assert not (config.store_dir / "publish.db").exists()


def test_changed_render_manifest_invalidates_stage8_approval(tmp_path: Path, video: Path) -> None:
    config = make_config(tmp_path, dry_run=False)
    write_approval(config, job(video), video)
    video.with_suffix(".json").write_text('{"qa":"changed"}', encoding="utf-8")
    with pytest.raises(PublishError, match="no longer matches"):
        publish(job(video), config, ON, registry(), PROFILES, clock)
    assert DummyPublisher.calls == []
    assert not (config.store_dir / "publish.db").exists()


# ------------------------------------------------------------------------ duplicate guard


def test_a_real_publish_is_recorded_and_never_repeated(tmp_path: Path, video: Path) -> None:
    first = run(tmp_path, video)
    assert first.status == "published" and first.remote_id == "id-1"
    assert first.key == f"{first.video_sha256}:dummy:vertical_9x16"
    again = run(tmp_path, video)
    assert again.status == "skipped_duplicate" and again.remote_id == "id-1"
    copy = tmp_path / "copy.mp4"  # same bytes, other name: the same video
    copy.write_bytes(video.read_bytes())
    assert run(tmp_path, copy).status == "skipped_duplicate"
    assert len(DummyPublisher.calls) == 1
    (row,) = db_rows(tmp_path)
    assert (row["status"], row["attempts"], row["remote_id"]) == ("succeeded", 1, "id-1")
    assert row["started_at"] == row["finished_at"] == "2026-12-05T18:00:00"


def test_another_profile_or_video_is_another_key(tmp_path: Path, video: Path) -> None:
    run(tmp_path, video)
    assert run(tmp_path, video, job=job(video, profile="long_16x9")).status == "published"
    video.write_bytes(b"a re-rendered video")
    assert run(tmp_path, video).status == "published"
    assert len(DummyPublisher.calls) == 3
    assert len(db_rows(tmp_path)) == 3


def test_a_failed_attempt_may_run_again(tmp_path: Path, video: Path) -> None:
    with pytest.raises(PublishError, match="dummy publish failed \\(attempt 1\\)"):
        run(tmp_path, video, registry=registry("fail"))
    (row,) = db_rows(tmp_path)
    assert (row["status"], row["attempts"]) == ("failed", 1)
    assert run(tmp_path, video).status == "published"
    (row,) = db_rows(tmp_path)
    assert (row["status"], row["attempts"], row["error"]) == ("succeeded", 2, "")


def test_an_upload_that_may_exist_needs_review_and_never_runs_again(
    tmp_path: Path, video: Path
) -> None:
    with pytest.raises(PublishError, match="needs review: the upload may exist") as caught:
        run(tmp_path, video, registry=registry("may_exist"))
    assert FAKE_TOKEN not in str(caught.value)
    (row,) = db_rows(tmp_path)
    assert row["status"] == "needs_review"
    assert "link lost after the last chunk" in row["error"]
    assert FAKE_TOKEN not in row["error"]
    with pytest.raises(PublishError, match="needs review"):
        run(tmp_path, video)
    assert len(DummyPublisher.calls) == 1


def test_an_aborted_attempt_may_run_again(tmp_path: Path, video: Path) -> None:
    """A run that stopped mid-upload leaves a started row: the next run tries again."""
    first = run(tmp_path, video, config=make_config(tmp_path, dry_run=True))
    with PublishLog(tmp_path / "data" / "store" / "publish.db") as log:
        log.begin(
            PublishRecord(
                key=first.key,
                video_sha256=first.video_sha256,
                platform="dummy",
                profile="vertical_9x16",
                fact_date="2026-12-05",
                status="started",
                attempts=1,
                started_at="2026-12-05T17:00:00",
            )
        )
    assert run(tmp_path, video).status == "published"
    (row,) = db_rows(tmp_path)
    assert (row["status"], row["attempts"]) == ("succeeded", 2)


def test_a_key_published_meanwhile_is_skipped(
    tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process published the key between the check and the start (begin refuses)."""
    run(tmp_path, video)
    real_get = PublishLog.get
    seen: list[str] = []

    def get_once_stale(self: PublishLog, key: str) -> Any:
        seen.append(key)
        return None if len(seen) == 1 else real_get(self, key)

    monkeypatch.setattr(PublishLog, "get", get_once_stale)
    assert run(tmp_path, video).status == "skipped_duplicate"
    assert len(DummyPublisher.calls) == 1


@pytest.mark.parametrize(
    ("mode", "problem"),
    [
        ("bad_receipt", "invalid receipt: ContractError: publish receipt"),
        ("not_a_receipt", "invalid receipt: ContractError: publish receipt"),
        ("change_file", "the video file changed during the upload"),
        ("delete_file", "the video could not be read after the upload: FileNotFoundError"),
        ("unreadable_receipt", r"invalid receipt: ValueError: cannot serialize \*\*\*"),
    ],
)
def test_a_returned_upload_with_a_problem_is_never_retried(
    tmp_path: Path, video: Path, mode: str, problem: str
) -> None:
    """The plugin returned, so the upload may exist: needs_review blocks every later run."""
    with pytest.raises(PublishError, match=f"needs review: {problem}"):
        run(tmp_path, video, registry=registry(mode))
    (row,) = db_rows(tmp_path)
    assert row["status"] == "needs_review" and row["error"].startswith(problem.split(":")[0])
    assert FAKE_TOKEN not in row["error"]
    video.write_bytes(b"rendered video bytes")  # the original file again (change/delete)
    with pytest.raises(PublishError, match="needs review"):
        run(tmp_path, video)  # a healthy plugin is not called either
    assert len(DummyPublisher.calls) == 1


def test_the_log_refuses_misuse(tmp_path: Path) -> None:
    path = tmp_path / "publish.db"
    record = PublishRecord(
        key="k",
        video_sha256="0" * 64,
        platform="dummy",
        profile="vertical_9x16",
        fact_date="2026-12-05",
        status="started",
        attempts=1,
        started_at="t",
    )
    with PublishLog(path) as log:
        with pytest.raises(PublishError, match="no started attempt"):
            log.finish("k", "succeeded", "t")
        assert log.begin(record) == 1
        log.finish("k", "succeeded", "t", remote_id="r")
        with pytest.raises(AlreadyPublishedError):
            log.begin(record)
        stored = log.get("k")
        assert stored is not None and stored.status == "succeeded"
    conn = sqlite3.connect(path)
    conn.execute("UPDATE publish_log SET video_sha256 = 'not a hash'")
    conn.commit()
    conn.close()
    with PublishLog(path) as log, pytest.raises(PublishError, match=r"publish\.db row k"):
        log.get("k")


def test_a_newer_publish_db_is_refused(tmp_path: Path, video: Path) -> None:
    path = tmp_path / "data" / "store" / "publish.db"
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE x (a)")
    conn.execute("PRAGMA user_version = 9")
    conn.close()
    with pytest.raises(PublishError, match="schema version 9"):
        run(tmp_path, video)
    assert DummyPublisher.calls == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"platform": "youtube"}, "No enabled publisher 'youtube'"),
        ({"profile": "square_1x1"}, "Unknown render profile 'square_1x1'"),
        ({"video": "missing.mp4"}, "Video not found"),
    ],
)
def test_a_bad_job_is_refused_before_anything(
    tmp_path: Path, video: Path, change: dict[str, str], message: str
) -> None:
    bad = job(video).model_copy(update=change)
    with pytest.raises(PublishError, match=message):
        run(tmp_path, video, job=bad)
    assert DummyPublisher.calls == []


# ---------------------------------------------------------------------------- credentials


def test_credentials_come_from_env_then_keyring(tmp_path: Path) -> None:
    asked: list[tuple[str, str]] = []

    def fake_keyring(service: str, name: str) -> str | None:
        asked.append((service, name))
        return " from-keyring " if name == "IN_KEYRING" else None

    config = make_config(tmp_path)
    assert read_credential(config, "DUMMY_TOKEN", fake_keyring) == FAKE_TOKEN
    assert asked == []  # .env first
    assert read_credential(config, "IN_KEYRING", fake_keyring) == "from-keyring"
    assert asked == [(KEYRING_SERVICE, "IN_KEYRING")]
    with pytest.raises(CredentialError, match=r"'NOWHERE' is not set: put it in \.env"):
        read_credential(config, "NOWHERE", fake_keyring)


class FakeBackend(KeyringBackend):
    priority = 1

    def __init__(self, stored: dict[tuple[str, str], str], fail: bool = False) -> None:
        # KeyringBackend.__init__ (untyped) only reads KEYRING_PROPERTY_* settings from the
        # environment, which this fake does not use.
        self.stored, self.fail = stored, fail

    def get_password(self, service: str, username: str) -> str | None:
        if self.fail:
            raise KeyringError("locked")
        return self.stored.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        raise NotImplementedError

    def delete_password(self, service: str, username: str) -> None:
        raise NotImplementedError


@pytest.fixture
def fake_keyring() -> Iterator[None]:
    """The real keyring module with a fake backend: the Windows store is never touched."""
    before = keyring.get_keyring()
    yield
    keyring.set_keyring(before)


def test_the_default_keyring_lookup(tmp_path: Path, fake_keyring: None) -> None:
    keyring.set_keyring(FakeBackend({(KEYRING_SERVICE, "KR"): "kr-value"}))
    assert read_credential(make_config(tmp_path), "KR") == "kr-value"
    keyring.set_keyring(FakeBackend({}, fail=True))
    with pytest.raises(CredentialError, match="could not be read for 'KR' \\(KeyringError\\)"):
        read_credential(make_config(tmp_path), "KR")


def test_a_missing_credential_stops_before_the_attempt(tmp_path: Path, video: Path) -> None:
    def nothing(service: str, name: str) -> None:
        return None

    with pytest.raises(PublishError, match="Credential 'DUMMY_TOKEN' is not set"):
        run(
            tmp_path,
            video,
            config=make_config(tmp_path, token=None),
            read=lambda config, name: read_credential(config, name, nothing),
        )
    assert DummyPublisher.calls == []
    assert db_rows(tmp_path) == []  # nothing recorded


@pytest.mark.parametrize("mode", ["fail", "leak"])
def test_a_credential_never_reaches_logs_db_or_errors(
    tmp_path: Path, video: Path, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    errors = []
    try:
        result = run(tmp_path, video, registry=registry(mode))
        assert result.remote_id == "id-***"
        assert FAKE_TOKEN not in result.model_dump_json()
    except PublishError as exc:
        errors.append(exc)
        assert "token ***" in str(exc)
        assert exc.__cause__ is None and exc.__context__ is None  # nothing chained
    assert len(errors) == (mode == "fail")
    assert len(DummyPublisher.calls) == 1  # it did get the real credential
    assert caplog.records
    assert FAKE_TOKEN not in caplog.text
    for path in (tmp_path / "data" / "store").iterdir():  # publish.db and its journal
        assert FAKE_TOKEN.encode() not in path.read_bytes()
    assert FAKE_TOKEN not in str(errors)


def test_encoded_credentials_are_redacted_too(
    tmp_path: Path, video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    token = "a b/c+d=e"  # changes under URL encoding
    config = make_config(tmp_path, token=token)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(PublishError) as error:
        run(tmp_path, video, config=config, registry=registry("fail_encoded"))
    assert str(error.value).endswith("access_token=*** auth=***")
    stored = db_rows(tmp_path)[0]["error"]
    for form in secret_forms(token):
        assert form not in str(error.value) and form not in caplog.text and form not in stored


def test_secret_forms() -> None:
    assert secret_forms("a b/c") >= {"a b/c", "a%20b%2Fc", "a%20b/c", "a+b%2Fc", "YSBiL2M="}
    assert secret_forms("pass\n'") >= {"pass\\n'", "pass\\n'"[:9]}


def test_a_long_error_is_cut(tmp_path: Path) -> None:
    assert len(core.describe(RuntimeError("x" * 2000), Credentials({}))) == core.MAX_ERROR


def test_a_relative_video_is_found_in_the_project(
    tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(video.parent)  # the current folder does not matter
    relative = video.relative_to(tmp_path)
    assert run(tmp_path, video, job=job(relative)).status == "published"


def test_a_success_that_cannot_be_recorded_is_reported(
    tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_finish = PublishLog.finish
    failures = {"left": 1}

    def flaky_finish(self: PublishLog, *args: Any, **kwargs: Any) -> None:
        if failures["left"]:
            failures["left"] -= 1
            raise sqlite3.OperationalError("database is locked")
        real_finish(self, *args, **kwargs)

    monkeypatch.setattr(PublishLog, "finish", flaky_finish)
    assert run(tmp_path, video).status == "published"  # one retry is enough
    assert db_rows(tmp_path)[0]["status"] == "succeeded"

    failures["left"] = 2
    video.write_bytes(b"another video")
    with pytest.raises(PublishError, match=r"Could not record 'succeeded'.*'remote_id': 'id-2'"):
        run(tmp_path, video)
    assert sorted(r["status"] for r in db_rows(tmp_path)) == ["started", "succeeded"]


def test_finish_takes_only_a_finished_status(tmp_path: Path) -> None:
    with PublishLog(tmp_path / "publish.db") as log, pytest.raises(PublishError, match="not a"):
        log.finish("k", "started", "t")


def test_credentials_hide_their_values() -> None:
    credentials = Credentials({"B": "bbb", "A": "aaa"})
    assert repr(credentials) == str(credentials) == "Credentials(A, B; values hidden)"
    assert credentials["A"] == "aaa"
    with pytest.raises(CredentialError, match="'C' was not declared"):
        credentials["C"]
    assert redact("x aaab bbb", ["aaa", "aaab", ""]) == "x *** bbb"  # longest first
    assert redact("nothing", []) == "nothing"


@pytest.mark.parametrize(
    "settings",
    [
        {"api_key": "x"},
        {"oauth": {"refresh_token": "x"}},
        {"Client_Secret": "x"},
        {"auth": "x"},
        {"password": "x"},
    ],
)
def test_plugins_yaml_refuses_credentials(settings: dict[str, Any]) -> None:
    extra = {"other": {"module": "plugin_dummies.nowhere:X", "settings": settings}}
    with pytest.raises(PluginError, match="looks like a credential"):
        registry(extra=extra)  # refused even when disabled


def test_a_settings_model_with_a_credential_field_is_refused() -> None:
    extra = {"secretive": {"module": "plugin_dummies.bad:SecretInSettings", "enabled": True}}
    with pytest.raises(PluginError, match="settings_model field 'api_token'"):
        registry(extra=extra)


def test_harmless_names_are_allowed() -> None:
    from vienna_daily.plugins.registry import CREDENTIAL_WORDS

    for name in ("author", "authority", "title", "channel_id", "mode"):
        assert not CREDENTIAL_WORDS.search(name), name


def test_publisher_instances_are_checked() -> None:
    extra = {"badnames": {"module": "plugin_dummies.bad:BadCredentialNames", "enabled": True}}
    with pytest.raises(PluginError, match="credential_names must be names"):
        registry(extra=extra).publisher("badnames")


def test_publisher_instance_must_satisfy_its_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DummyPublisher, "publish", None)
    with pytest.raises(PluginError, match="is not a Publisher"):
        registry().publisher("dummy")


def test_module_names_the_core_logger() -> None:
    assert core.logger.name == "vienna_daily.publish.core"


def test_a_key_marked_for_review_meanwhile_is_refused(
    tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process marked the key needs_review between the check and the start."""
    with pytest.raises(PublishError):
        run(tmp_path, video, registry=registry("bad_receipt"))
    real_get = PublishLog.get
    seen: list[str] = []

    def get_once_stale(self: PublishLog, key: str) -> Any:
        seen.append(key)
        return None if len(seen) == 1 else real_get(self, key)

    monkeypatch.setattr(PublishLog, "get", get_once_stale)
    with pytest.raises(PublishError, match="needs review: invalid receipt"):
        run(tmp_path, video)
    assert len(DummyPublisher.calls) == 1
