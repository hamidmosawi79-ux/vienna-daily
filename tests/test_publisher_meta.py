"""Facebook and Instagram publishers against a fake Graph API (no network)."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.contracts.publish import PublishJob
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import UploadMayExistError
from vienna_daily.plugins.publisher.facebook import FacebookPublisher, FacebookSettings
from vienna_daily.plugins.publisher.instagram import InstagramPublisher, InstagramSettings
from vienna_daily.plugins.publisher.meta import MetaError, multipart, uploaded_bytes
from vienna_daily.plugins.publisher.youtube import Response
from vienna_daily.plugins.registry import load_plugins

TOKEN = "page-token-value"
CREDS = Credentials(
    {"META_PAGE_TOKEN": TOKEN, "INSTAGRAM_USER_ID": "1784", "FACEBOOK_PAGE_ID": "5555"}
)
RUPLOAD = "https://rupload.facebook.com/x/v27.0/1"
Rule = Callable[[dict[str, str], bytes], Any]


def ok(**data: Any) -> Response:
    return Response(200, {}, json.dumps(data).encode())


def bad(status: int, code: int = 100, message: str = "Invalid parameter") -> Response:
    error = {"error": {"message": message, "type": "OAuthException", "code": code}}
    return Response(status, {}, json.dumps(error).encode())


class FakeMeta:
    """Answers by `METHOD path-end`; a list is played in order, its last entry repeats."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in answers.items()}
        self.calls: list[tuple[str, str, dict[str, str], bytes]] = []
        self.now = 0.0

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> Response:
        assert TOKEN not in url
        self.calls.append((method, url, dict(headers), body or b""))
        path = f"{method} {url.split('?')[0].rsplit('/', 1)[1]}"
        if b"upload_phase" in (body or b""):
            path += " " + self.phase(body or b"")
        elif "video_status" in url:
            path += " video_status"
        queue = self.answers[path]
        found = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(found, BaseException):
            raise found
        assert isinstance(found, Response)
        return found

    @staticmethod
    def phase(body: bytes) -> str:
        return next(p for p in ("transfer", "finish", "start") if p.encode() in body[:400])

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def clock(self) -> float:
        return self.now

    def form(self, index: int) -> dict[str, str]:
        return dict(urllib.parse.parse_qsl(self.calls[index][3].decode()))

    def count(self, end: str) -> int:
        return sum(1 for c in self.calls if c[1].split("?")[0].endswith(end))


def job(**changes: Any) -> PublishJob:
    data: dict[str, Any] = {
        "fact_date": "2026-12-07", "video": "x.mp4", "platform": "instagram",
        "profile": "vertical_9x16", "title": "Vienna water",
        "description": "From the Alps.\n\nآب وین", "tags": ("water",),
    }  # fmt: skip
    return PublishJob(**{**data, **changes})


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    path.write_bytes(bytes(range(250)) * 4)  # 1000 bytes
    return path


def instagram(answers: dict[str, Any], **settings: Any) -> tuple[InstagramPublisher, FakeMeta]:
    base = {
        "POST media": ok(id="C1", uri=RUPLOAD),
        "POST 1": ok(success=True),
        "GET C1": [ok(status_code="IN_PROGRESS"), ok(status_code="FINISHED")],
        "POST media_publish": ok(id="M9"),
        "GET M9": ok(permalink="https://www.instagram.com/reel/abc/"),
    }
    fake = FakeMeta({**base, **answers})
    plugin = InstagramPublisher(InstagramSettings(**settings), fake, fake.sleep, fake.clock)
    return plugin, fake


def test_every_configured_platform_has_an_enabled_publisher() -> None:
    from vienna_daily.edit.profiles import load_render_platforms

    registry = load_plugins()
    assert set(load_render_platforms()) <= set(registry.enabled("publishers"))
    facebook = registry.publisher("facebook")
    assert isinstance(facebook, FacebookPublisher) and facebook.settings.published is False


def test_an_instagram_reel_from_start_to_permalink(video: Path) -> None:
    plugin, fake = instagram({})
    receipt = plugin.publish(job(), video, CREDS)
    assert (receipt.remote_id, receipt.url) == ("M9", "https://www.instagram.com/reel/abc/")
    opened = fake.form(0)
    assert opened["caption"] == "Vienna water\n\nFrom the Alps.\n\nآب وین"  # as approved
    assert (opened["media_type"], opened["upload_type"]) == ("REELS", "resumable")
    _, url, headers, body = fake.calls[1]
    assert url == RUPLOAD and body == video.read_bytes()
    assert (headers["offset"], headers["file_size"]) == ("0", "1000")
    assert fake.form(4) == {"creation_id": "C1", "access_token": TOKEN}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"description": "x" * 2200}, "Instagram allows 2200"),
        ({"description": " ".join(f"#t{i}" for i in range(31))}, "31 hashtags"),
        ({"description": " ".join(f"@u{i}" for i in range(21))}, "21 @ tags"),
    ],
)
def test_a_caption_instagram_refuses_sends_nothing(
    video: Path, changes: dict[str, str], message: str
) -> None:
    plugin, fake = instagram({})
    with pytest.raises(MetaError, match=message):
        plugin.publish(job(**changes), video, CREDS)
    assert fake.calls == []


def test_an_empty_or_too_large_file_sends_nothing(
    tmp_path: Path, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vienna_daily.plugins.publisher import instagram as module

    empty = tmp_path / "e.mp4"
    empty.write_bytes(b"")
    plugin, fake = instagram({})
    with pytest.raises(MetaError, match="has 0 bytes"):
        plugin.publish(job(), empty, CREDS)
    monkeypatch.setattr(module, "MAX_BYTES", 999)
    with pytest.raises(MetaError, match="has 1000 bytes"):
        plugin.publish(job(), video, CREDS)
    page, page_fake = facebook({})
    with pytest.raises(MetaError, match="is empty"):
        page.publish(job(), empty, CREDS)
    assert fake.calls == page_fake.calls == []


def test_a_broken_upload_goes_on_from_the_bytes_instagram_holds(video: Path) -> None:
    held = ok(video_status={"uploading_phase": {"bytes_transferred": "400"}})
    plugin, fake = instagram(
        {"POST 1": [ConnectionResetError(), ok(success=True)], "GET C1 video_status": held}
    )
    plugin.publish(job(), video, CREDS)
    uploads = [c for c in fake.calls if c[1] == RUPLOAD]
    assert [c[2]["offset"] for c in uploads] == ["0", "400"]
    assert uploads[1][3] == video.read_bytes()[400:]


def test_an_upload_that_had_arrived_is_not_sent_again(video: Path) -> None:
    held = ok(video_status={"uploading_phase": {"bytes_transferred": 1000}})
    plugin, fake = instagram({"POST 1": TimeoutError(), "GET C1 video_status": held})
    assert plugin.publish(job(), video, CREDS).remote_id == "M9"
    assert sum(c[1] == RUPLOAD for c in fake.calls) == 1


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ({"POST media": bad(400)}, r"HTTP 400 \(code 100, OAuthException, Invalid parameter\)"),
        ({"POST media": Response(200, {}, b"<html>")}, "not JSON"),
        ({"POST media": Response(200, {}, b"[]")}, "unexpected answer"),
        ({"POST media": Response(400, {}, b"[]")}, "HTTP 400$"),
        ({"POST media": Response(400, {}, b"<html>")}, "HTTP 400$"),
        ({"POST media": ok(uri=RUPLOAD)}, "has no id"),
        ({"POST media": ok(id="C1", uri="https://evil.example/1")}, "not on https://rupload"),
        ({"POST media": [bad(503), bad(503), bad(503)]}, "HTTP 503"),
        ({"POST media": TimeoutError()}, r"connection failed \(TimeoutError\)"),
        ({"POST 1": ok(success=False)}, "does not confirm"),
        ({"POST 1": Response(400, {}, b'{"debug_info":{"retriable":false,"type":"Proc"}}')},
         r"HTTP 400 \(Proc\)"),
        ({"POST 1": bad(500), "GET C1 video_status": ok()}, "uploading the video: HTTP 500"),
        ({"GET C1": bad(400)}, "asking the processing status: HTTP 400"),
        ({"GET C1": ok(status_code="ERROR", status="bad codec")}, "ERROR bad codec"),
        ({"GET C1": ok(status_code="IN_PROGRESS")}, "nothing was published"),
        ({"POST media_publish": bad(400)}, "publishing the Reel: HTTP 400"),
    ],
)  # fmt: skip
def test_failures_before_publishing_are_plain_errors(
    video: Path, answers: dict[str, Any], message: str
) -> None:
    plugin, fake = instagram(answers, max_retries=2)
    with pytest.raises(MetaError, match=message):
        plugin.publish(job(), video, CREDS)
    assert fake.count("/media_publish") <= 1


@pytest.mark.parametrize(
    "answer",
    [ConnectionResetError(), KeyboardInterrupt(), bad(500), bad(400, code=2),
     Response(200, {}, b"?"),
     ok(success=False), ok()],
)  # fmt: skip
def test_an_open_outcome_of_the_publish_request_is_never_repeated(
    video: Path, answer: object
) -> None:
    plugin, fake = instagram({"POST media_publish": answer})
    with pytest.raises(UploadMayExistError, match="before publishing again"):
        plugin.publish(job(), video, CREDS)
    assert fake.count("/media_publish") == 1


def test_a_published_reel_without_a_readable_address_still_succeeds(
    video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    published = ok(id="M9", config_issue="CAPTION_NOT_ATTACHED")
    plugin, _ = instagram({"GET M9": bad(400), "POST media_publish": published})
    receipt = plugin.publish(job(), video, CREDS)
    assert (receipt.remote_id, receipt.url) == ("M9", "")
    assert "CAPTION_NOT_ATTACHED" in caplog.text


# ---------------------------------------------------------------------------------- Facebook


def facebook(answers: dict[str, Any], **settings: Any) -> tuple[FacebookPublisher, FakeMeta]:
    base = {
        "POST video_reels start": ok(video_id="V7", upload_url=RUPLOAD),
        "POST 1": ok(success=True),
        "POST video_reels finish": ok(success=True),
        "GET V7": [ok(status={"video_status": "processing"}), ok(status={"video_status": "ready"})],
        "POST videos start": ok(
            upload_session_id="S1", video_id="V7", start_offset="0", end_offset="600"
        ),
        "POST videos transfer": [
            ok(start_offset="600", end_offset="1000"),
            ok(start_offset="1000", end_offset="1000"),
        ],
        "POST videos finish": ok(success=True),
    }
    fake = FakeMeta({**base, **answers})
    return FacebookPublisher(FacebookSettings(**settings), fake, fake.sleep, fake.clock), fake


@pytest.mark.parametrize(("published", "state"), [(False, "DRAFT"), (True, "PUBLISHED")])
def test_the_vertical_video_is_a_reel(video: Path, published: bool, state: str) -> None:
    plugin, fake = facebook({}, published=published)
    receipt = plugin.publish(job(platform="facebook"), video, CREDS)
    assert (receipt.remote_id, receipt.url) == ("V7", "https://www.facebook.com/reel/V7")
    assert "/5555/video_reels" in fake.calls[0][1]
    assert fake.calls[1][3] == video.read_bytes()
    finish = fake.form(2)
    assert finish["video_state"] == state and finish["video_id"] == "V7"
    assert (finish["title"], finish["description"]) == (job().title, job().description)


def test_the_wide_video_is_an_unpublished_page_video_sent_in_chunks(video: Path) -> None:
    plugin, fake = facebook({})
    receipt = plugin.publish(job(platform="facebook", profile="long_16x9"), video, CREDS)
    assert receipt.remote_id == "V7"
    assert all("graph-video.facebook.com" in c[1] for c in fake.calls[:4])
    assert fake.form(0)["file_size"] == "1000"
    data = video.read_bytes()
    assert (
        data[:600] in fake.calls[1][3] and b'name="start_offset"\r\n\r\n0\r\n' in fake.calls[1][3]
    )
    assert data[600:] in fake.calls[2][3] and b"\r\n\r\n600\r\n" in fake.calls[2][3]
    assert fake.form(3)["published"] == "false"


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ({"POST videos transfer": ok(start_offset="0", end_offset="600")}, "took nothing"),
        ({"POST videos transfer": ok(start_offset="700", end_offset="700")}, "byte 700 of 1000"),
        ({"POST videos transfer": ok(start_offset="9", end_offset="2000")}, "impossible byte"),
        ({"POST videos transfer": ok()}, "no byte range"),
        ({"POST videos transfer": bad(400)}, "uploading the video: HTTP 400"),
        ({"POST videos finish": bad(400)}, "finishing the video: HTTP 400"),
    ],
)  # fmt: skip
def test_page_video_failures(video: Path, answers: dict[str, Any], message: str) -> None:
    plugin, _ = facebook(answers)
    with pytest.raises(MetaError, match=message):
        plugin.publish(job(platform="facebook", profile="long_16x9"), video, CREDS)


def test_a_reel_upload_goes_on_after_a_retriable_error(video: Path) -> None:
    again = Response(400, {}, b'{"debug_info": {"retriable": true, "message": "again"}}')
    held = ok(status={"uploading_phase": {"bytes_transfered": 250}})  # as Facebook spells it
    ready = ok(status={"video_status": "ready"})
    plugin, fake = facebook({"POST 1": [again, ok(success=True)], "GET V7": [held, ready]})
    plugin.publish(job(platform="facebook"), video, CREDS)
    assert [c[2]["offset"] for c in fake.calls if c[1] == RUPLOAD] == ["0", "250"]


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ({"video_status": "error"}, "no reason given"),
        ({"processing_phase": {"status": "error", "error": {"message": "too low"}}}, "too low"),
        ({"publishing_phase": {"status": "error", "errors": [{"message": "music"}]}}, "music"),
    ],
)
def test_a_video_facebook_cannot_process_is_an_error(
    video: Path, status: dict[str, Any], reason: str
) -> None:
    plugin, _ = facebook({"GET V7": ok(status=status)})
    with pytest.raises(MetaError, match=f"could not process the video: {reason}"):
        plugin.publish(job(platform="facebook"), video, CREDS)


@pytest.mark.parametrize("answer", [ok(status={"video_status": "processing"}), bad(400), ok()])
def test_an_accepted_video_with_an_unknown_status_is_not_uploaded_again(
    video: Path, answer: Response, caplog: pytest.LogCaptureFixture
) -> None:
    plugin, _ = facebook({"GET V7": answer})
    assert plugin.publish(job(platform="facebook"), video, CREDS).remote_id == "V7"
    assert "V7" in caplog.text


def test_the_multipart_boundary_is_never_inside_the_data() -> None:
    data = b"--vienna-daily-7f3a9c51d2e84b06--"
    kind, body = multipart({"a": "b"}, "video_file_chunk", data)
    boundary = kind.split("boundary=")[1].encode()
    assert boundary not in data and body.count(b"--" + boundary) == 3


def test_uploaded_bytes_of_an_unclear_answer_is_nothing() -> None:
    assert uploaded_bytes(None) == uploaded_bytes({"bytes_transferred": "x"}) == 0


def test_a_long_token_in_an_error_message_is_removed_before_the_message_is_cut(
    video: Path,
) -> None:
    token = "EAAB" + "x7Zq" * 60  # longer than the 200 characters kept of a message
    credentials = Credentials({"META_PAGE_TOKEN": token, "INSTAGRAM_USER_ID": "1784"})
    plugin, _ = instagram({"POST media": bad(400, 190, f"Malformed access token {token}")})
    with pytest.raises(MetaError, match=r"Malformed access token \*\*\*") as error:
        plugin.publish(job(), video, credentials)
    assert token[:20] not in str(error.value)


@pytest.mark.parametrize("error", [{"code": -1}, {"code": -2}, {"code": 100, "is_transient": True}])
def test_instagrams_own_server_errors_leave_the_outcome_open(
    video: Path, error: dict[str, Any]
) -> None:
    answer = Response(400, {}, json.dumps({"error": error}).encode())
    plugin, fake = instagram({"POST media_publish": answer})
    with pytest.raises(UploadMayExistError):
        plugin.publish(job(), video, CREDS)
    assert fake.count("/media_publish") == 1


def test_ctrl_c_after_the_video_was_accepted_still_gives_the_receipt(video: Path) -> None:
    reel, _ = instagram({"GET M9": KeyboardInterrupt()})
    receipt = reel.publish(job(), video, CREDS)
    assert (receipt.remote_id, receipt.url) == ("M9", "")
    page, _ = facebook({"GET V7": KeyboardInterrupt()})
    for profile in ("vertical_9x16", "long_16x9"):
        assert page.publish(job(profile=profile), video, CREDS).remote_id == "V7"


def test_ctrl_c_before_publishing_stops(video: Path) -> None:
    plugin, fake = instagram({"GET C1": KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        plugin.publish(job(), video, CREDS)
    assert fake.count("/media_publish") == 0
