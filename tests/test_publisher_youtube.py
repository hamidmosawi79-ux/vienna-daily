"""YouTube publisher: the resumable upload against a fake server (no network)."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.contracts.publish import PublishJob
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import Publisher, UploadMayExistError
from vienna_daily.plugins.publisher import youtube
from vienna_daily.plugins.publisher.youtube import (
    MiB,
    Response,
    YouTubeError,
    YouTubePublisher,
    YouTubeSettings,
    check_metadata,
)
from vienna_daily.plugins.registry import load_plugins

SESSION = "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=abc"
CREDS = Credentials(
    {
        "YOUTUBE_CLIENT_ID": "client-id-value",
        "YOUTUBE_CLIENT_SECRET": "client-secret-value",  # pragma: allowlist secret (fake)
        "YOUTUBE_REFRESH_TOKEN": "refresh-token-value",
    }
)


class FakeYouTube:
    """Answers like YouTube: token, session, then chunks; `faults` are played in order."""

    def __init__(self, faults: list[Any] | None = None, take: int | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, str], bytes]] = []
        self.received = bytearray()
        self.faults = list(faults or [])
        self.take = take  # bytes accepted per chunk (None: all)
        self.size = 0

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> Response:
        self.calls.append((method, url, dict(headers), body or b""))
        if url == youtube.TOKEN_URL:
            return Response(200, {}, json.dumps({"access_token": "access-1"}).encode())
        if method == "POST":
            self.size = int(headers["X-Upload-Content-Length"])
            return Response(200, {"location": SESSION}, b"")
        assert url == SESSION
        assert headers["Authorization"] == "Bearer access-1"
        if self.faults:
            fault = self.faults.pop(0)
            if isinstance(fault, Exception):
                raise fault
            if isinstance(fault, Response):
                return fault
        content_range = headers["Content-Range"]
        if content_range.startswith("bytes */"):  # status question
            return self._state()
        first = int(content_range.split(" ")[1].split("-")[0])
        assert first == len(self.received), "a chunk must start where the server stopped"
        data = body or b""
        self.received += data[: self.take] if self.take is not None else data
        return self._state()

    def _state(self) -> Response:
        if len(self.received) >= self.size:
            return Response(200, {}, json.dumps({"id": "VID123"}).encode())
        held = {"range": f"bytes=0-{len(self.received) - 1}"} if self.received else {}
        return Response(308, held, b"")


def job(**changes: Any) -> PublishJob:
    data: dict[str, Any] = {
        "fact_date": "2026-12-07",
        "video": "x.mp4",
        "platform": "youtube",
        "profile": "long_16x9",
        "title": "Vienna water",
        "description": "Water comes from the Alps.\n\nآب وین از کوه‌های آلپ می‌آید.",
        "tags": ("water",),
    }
    data.update(changes)
    return PublishJob(**data)


def publisher(fake: FakeYouTube, **settings: Any) -> tuple[YouTubePublisher, list[float]]:
    sleeps: list[float] = []
    plugin = YouTubePublisher(YouTubeSettings(**settings), transport=fake, sleep=sleeps.append)
    return plugin, sleeps


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "long_16x9.mp4"
    path.write_bytes(bytes(range(256)) * (MiB // 256) * 2 + b"tail")  # 2 MiB + 4 bytes
    return path


def test_the_plugin_is_registered_and_a_publisher() -> None:
    plugin = load_plugins().publisher("youtube")
    assert isinstance(plugin, Publisher)
    assert isinstance(plugin, YouTubePublisher)
    assert plugin.settings.privacy_status == "private"


def test_a_whole_upload_in_chunks(video: Path) -> None:
    fake = FakeYouTube()
    plugin, sleeps = publisher(fake, chunk_mib=1)
    receipt = plugin.publish(job(), video, CREDS)
    assert receipt.remote_id == "VID123"
    assert receipt.url == "https://www.youtube.com/watch?v=VID123"
    assert bytes(fake.received) == video.read_bytes()
    assert sleeps == []
    token_call, session_call, *chunks = fake.calls
    assert b"grant_type=refresh_token" in token_call[3]
    assert b"refresh-token-value" in token_call[3]
    meta = json.loads(session_call[3])
    assert meta["snippet"]["title"] == "Vienna water"
    assert meta["snippet"]["description"] == job().description  # sent exactly as approved
    assert meta["snippet"]["tags"] == ["water"]
    assert meta["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False}
    assert "uploadType=resumable" in session_call[1]
    assert [c[2]["Content-Range"] for c in chunks] == [
        f"bytes 0-{MiB - 1}/{2 * MiB + 4}",
        f"bytes {MiB}-{2 * MiB - 1}/{2 * MiB + 4}",
        f"bytes {2 * MiB}-{2 * MiB + 3}/{2 * MiB + 4}",
    ]


def test_a_partly_taken_chunk_goes_on_from_the_server_range(video: Path) -> None:
    fake = FakeYouTube(take=MiB // 2)
    plugin, _ = publisher(fake, chunk_mib=1)
    assert plugin.publish(job(), video, CREDS).remote_id == "VID123"
    assert bytes(fake.received) == video.read_bytes()


def test_a_dropped_link_and_a_5xx_resume_after_a_status_question(video: Path) -> None:
    fake = FakeYouTube(faults=[ConnectionResetError("reset"), None, Response(503, {}, b"")])
    plugin, sleeps = publisher(fake, chunk_mib=1)
    assert plugin.publish(job(), video, CREDS).remote_id == "VID123"
    assert bytes(fake.received) == video.read_bytes()
    assert sleeps == [1.0, 2.0]  # two failures in a row with no progress between
    questions = [c for c in fake.calls if c[2].get("Content-Range", "").startswith("bytes */")]
    assert len(questions) == 2


def test_a_status_question_that_finds_the_upload_done_returns_its_id(video: Path) -> None:
    done = Response(200, {}, json.dumps({"id": "LATE1"}).encode())
    fake = FakeYouTube(faults=[TimeoutError("slow"), done])
    plugin, _ = publisher(fake, chunk_mib=4)
    assert plugin.publish(job(), video, CREDS).remote_id == "LATE1"


def test_too_many_failures_stop(video: Path) -> None:
    fake = FakeYouTube(faults=[Response(500, {}, b"")] * 20)
    plugin, sleeps = publisher(fake, chunk_mib=1, max_retries=2)
    with pytest.raises(YouTubeError, match="asking the upload status failed: HTTP 500"):
        plugin.publish(job(), video, CREDS)
    assert len(sleeps) >= 2


def test_no_progress_counts_as_a_failure(video: Path) -> None:
    fake = FakeYouTube(take=0)
    plugin, _ = publisher(fake, chunk_mib=1, max_retries=1)
    with pytest.raises(YouTubeError, match="took none of the chunk"):
        plugin.publish(job(), video, CREDS)


def test_a_4xx_during_the_upload_is_an_error_at_once(video: Path) -> None:
    body = json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode()
    fake = FakeYouTube(faults=[Response(403, {}, body)])
    plugin, sleeps = publisher(fake, chunk_mib=1)
    with pytest.raises(YouTubeError, match=r"HTTP 403 \(quotaExceeded\)"):
        plugin.publish(job(), video, CREDS)
    assert sleeps == []


def test_a_refused_refresh_token_names_the_reason_not_the_token(video: Path) -> None:
    def transport(*args: Any) -> Response:
        return Response(400, {}, json.dumps({"error": "invalid_grant"}).encode())

    plugin = YouTubePublisher(YouTubeSettings(), transport=transport)
    with pytest.raises(YouTubeError, match="invalid_grant") as caught:
        plugin.publish(job(), video, CREDS)
    assert "refresh-token-value" not in str(caught.value)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (Response(200, {}, b"not json"), "not JSON"),
        (Response(200, {}, b"[1]"), "unexpected answer"),
        (Response(200, {}, b"{}"), "no access token"),
    ],
)
def test_odd_token_answers(video: Path, answer: Response, message: str) -> None:
    plugin = YouTubePublisher(YouTubeSettings(), transport=lambda *a: answer)
    with pytest.raises(YouTubeError, match=message):
        plugin.publish(job(), video, CREDS)


def test_a_session_without_an_address_is_an_error(video: Path) -> None:
    def transport(method: str, url: str, *rest: Any) -> Response:
        if url == youtube.TOKEN_URL:
            return Response(200, {}, b'{"access_token": "a"}')
        return Response(200, {}, b"")

    with pytest.raises(YouTubeError, match="no upload address"):
        YouTubePublisher(YouTubeSettings(), transport=transport).publish(job(), video, CREDS)


def test_a_refused_session_is_an_error(video: Path) -> None:
    def transport(method: str, url: str, *rest: Any) -> Response:
        if url == youtube.TOKEN_URL:
            return Response(200, {}, b'{"access_token": "a"}')
        return Response(401, {}, b'{"error": {"status": "UNAUTHENTICATED"}}')

    with pytest.raises(YouTubeError, match="UNAUTHENTICATED"):
        YouTubePublisher(YouTubeSettings(), transport=transport).publish(job(), video, CREDS)


def test_a_session_that_never_connects_gives_up(video: Path) -> None:
    def transport(method: str, url: str, *rest: Any) -> Response:
        if url == youtube.TOKEN_URL:
            return Response(200, {}, b'{"access_token": "a"}')
        raise ConnectionRefusedError("down")

    sleeps: list[float] = []
    plugin = YouTubePublisher(YouTubeSettings(max_retries=3), transport, sleeps.append)
    with pytest.raises(YouTubeError, match="connection failed"):
        plugin.publish(job(), video, CREDS)
    assert sleeps == [1.0, 2.0, 4.0]


@pytest.mark.parametrize(("body", "message"), [(b"{}", "no video id"), (b"<html>", "not JSON")])
def test_a_finished_upload_without_an_id_may_exist(video: Path, body: bytes, message: str) -> None:
    fake = FakeYouTube(faults=[Response(200, {}, body)])
    with pytest.raises(UploadMayExistError, match=message):
        publisher(fake)[0].publish(job(), video, CREDS)


def test_a_failure_after_the_last_chunk_was_sent_may_exist(video: Path) -> None:
    """The link drops on the last chunk and never comes back: YouTube may hold the video."""
    fake = FakeYouTube(faults=[None, None, ConnectionResetError("reset")] + [OSError("down")] * 9)
    plugin, _ = publisher(fake, chunk_mib=1, max_retries=1)
    with pytest.raises(UploadMayExistError, match="check YouTube Studio"):
        plugin.publish(job(), video, CREDS)


def test_a_failure_before_the_last_chunk_is_a_plain_error(video: Path) -> None:
    fake = FakeYouTube(faults=[ConnectionResetError("reset")] + [OSError("down")] * 9)
    plugin, _ = publisher(fake, chunk_mib=1, max_retries=1)
    with pytest.raises(YouTubeError) as caught:
        plugin.publish(job(), video, CREDS)
    assert not isinstance(caught.value, UploadMayExistError)


def test_an_unreadable_range_is_an_error(video: Path) -> None:
    fake = FakeYouTube(faults=[Response(308, {"range": "bytes=zero"}, b"")])
    with pytest.raises(YouTubeError, match="unreadable Range"):
        publisher(fake, chunk_mib=1)[0].publish(job(), video, CREDS)


def test_a_refused_status_question_is_an_error(video: Path) -> None:
    fake = FakeYouTube(faults=[Response(502, {}, b""), Response(404, {}, b"")])
    with pytest.raises(YouTubeError, match="asking the upload status failed"):
        publisher(fake, chunk_mib=1)[0].publish(job(), video, CREDS)


def test_an_empty_video_is_refused_before_any_request(tmp_path: Path) -> None:
    empty = tmp_path / "e.mp4"
    empty.write_bytes(b"")
    fake = FakeYouTube()
    with pytest.raises(YouTubeError, match="empty"):
        publisher(fake)[0].publish(job(), empty, CREDS)
    assert fake.calls == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"title": "x" * 101}, "title has 101"),
        ({"description": "ü" * 2501}, "5002 bytes"),
        ({"title": "a <b>"}, "title contains"),
        ({"description": "x > y"}, "description contains"),
        ({"tags": ("t" * 300, "u" * 201)}, "tags"),
    ],
)
def test_texts_youtube_would_refuse_fail_before_any_request(
    video: Path, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(YouTubeError, match=message):
        check_metadata(job(**changes))
    fake = FakeYouTube()
    with pytest.raises(YouTubeError):
        publisher(fake)[0].publish(job(**changes), video, CREDS)
    assert fake.calls == []


def test_check_metadata_accepts_the_limits() -> None:
    check_metadata(job(title="x" * 100, description="d" * 5000))


def test_settings_are_strict() -> None:
    with pytest.raises(ValueError, match="privacy_status"):
        YouTubeSettings(privacy_status="secret")  # type: ignore[arg-type]  # the wrong value is the test
    with pytest.raises(ValueError, match="extra"):
        YouTubeSettings(password="x")  # type: ignore[call-arg]  # the unknown key is the test


def test_api_error_reads_every_shape() -> None:
    assert str(youtube.api_error(Response(500, {}, b"\xff"), "w")) == "w: HTTP 500"
    assert str(youtube.api_error(Response(400, {}, b'{"error": {"message": "m"}}'), "w")) == (
        "w: HTTP 400 (m)"
    )
    assert str(youtube.api_error(Response(400, {}, b'{"error": 3}'), "w")) == "w: HTTP 400"


class _Answer:
    status = 201
    headers = {"Content-Type": "application/json"}  # noqa: RUF012

    def read(self) -> bytes:
        return b'{"id": "x"}'

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_urllib_transport_returns_every_status(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    def ok(request: Any, timeout: float) -> _Answer:
        seen.append((request.get_method(), request.full_url, request.data, timeout))
        return _Answer()

    monkeypatch.setattr(youtube._OPENER, "open", ok)
    answer = youtube.urllib_transport("PUT", SESSION, {"A": "b"}, b"data", 5.0)
    assert (answer.status, answer.headers, answer.body) == (
        201,
        {"content-type": "application/json"},
        b'{"id": "x"}',
    )
    assert seen == [("PUT", SESSION, b"data", 5.0)]

    def resume(request: Any, timeout: float) -> Any:
        import email.message
        import io

        headers = email.message.Message()
        headers["Range"] = "bytes=0-9"
        raise urllib.error.HTTPError(SESSION, 308, "Resume", headers, io.BytesIO(b""))

    monkeypatch.setattr(youtube._OPENER, "open", resume)
    answer = youtube.urllib_transport("PUT", SESSION, {}, b"", 5.0)
    assert (answer.status, answer.headers["range"]) == (308, "bytes=0-9")


def test_a_308_is_never_followed_as_a_redirect() -> None:
    handler = youtube._NoRedirect()
    assert handler.redirect_request() is None


@pytest.mark.parametrize("broken", ["IncompleteRead", "BadStatusLine"])
def test_a_broken_answer_is_a_connection_error(
    monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    import http.client

    error = (
        http.client.IncompleteRead(b"x", 10)
        if broken == "IncompleteRead"
        else http.client.BadStatusLine("x")
    )

    def fails(request: Any, timeout: float) -> Any:
        raise error

    monkeypatch.setattr(youtube._OPENER, "open", fails)
    with pytest.raises(ConnectionError, match=broken):
        youtube.urllib_transport("PUT", SESSION, {}, b"", 5.0)


def test_a_broken_error_body_is_a_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import email.message
    import http.client

    class Broken:
        def read(self) -> bytes:
            raise http.client.IncompleteRead(b"", 5)

        def close(self) -> None:
            return None

    def fails(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(SESSION, 308, "Resume", email.message.Message(), Broken())  # type: ignore[arg-type]  # a fake body that breaks while read

    monkeypatch.setattr(youtube._OPENER, "open", fails)
    with pytest.raises(ConnectionError, match="IncompleteRead"):
        youtube.urllib_transport("PUT", SESSION, {}, b"", 5.0)
