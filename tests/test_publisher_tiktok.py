"""TikTok publisher against a fake Content Posting API (no network, no keyring)."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.contracts.publish import PublishJob
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import UploadMayExistError
from vienna_daily.plugins.publisher import tiktok
from vienna_daily.plugins.publisher.tiktok import (
    TikTokError,
    TikTokPublisher,
    TikTokSettings,
    chunks,
)
from vienna_daily.plugins.publisher.youtube import MiB, Response

ADDRESS = "https://open-upload.tiktokapis.com/video/?upload_id=1&upload_token=t"
CREDS = Credentials(
    {
        "TIKTOK_CLIENT_KEY": "key-value",  # pragma: allowlist secret (fake)
        "TIKTOK_CLIENT_SECRET": "secret-value",  # pragma: allowlist secret (fake)
        "TIKTOK_REFRESH_TOKEN": "old-refresh",
    }
)


def reply(data: Any = None, code: str = "ok", status: int = 200) -> Response:
    return Response(status, {}, json.dumps({"data": data, "error": {"code": code}}).encode())


def state(name: str, **more: Any) -> Response:
    return reply({"status": name, **more})


GOOD: dict[str, Any] = {
    "token": Response(
        200, {}, json.dumps({"access_token": "acc", "refresh_token": "new-refresh"}).encode()
    ),
    "creator": reply({"privacy_level_options": ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]}),
    "init": reply({"publish_id": "P1", "upload_url": ADDRESS}),
    "put": Response(201, {}, b""),
    "status": [state("PROCESSING_UPLOAD"), state("SEND_TO_USER_INBOX")],
}


class FakeTikTok:
    def __init__(self, answers: dict[str, Any]) -> None:
        merged = {**GOOD, **answers}
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in merged.items()}
        self.calls: list[tuple[str, str, dict[str, str], bytes]] = []
        self.stored: dict[str, str] = {}
        self.now = 0.0

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> Response:
        kind = next(
            k
            for k, part in (("token", "oauth"), ("creator", "creator_info"), ("init", "/init/"),
                            ("status", "status/fetch"), ("put", "open-upload"))
            if part in url
        )  # fmt: skip
        self.calls.append((kind, url, dict(headers), body or b""))
        queue = self.answers[kind]
        found = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(found, BaseException):
            raise found
        assert isinstance(found, Response)
        return found

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def of(self, kind: str) -> list[tuple[str, str, dict[str, str], bytes]]:
        return [c for c in self.calls if c[0] == kind]


def job(**changes: Any) -> PublishJob:
    data: dict[str, Any] = {
        "fact_date": "2026-12-07", "video": "x.mp4", "platform": "tiktok",
        "profile": "vertical_9x16", "title": "Vienna water", "description": "From the Alps.",
    }  # fmt: skip
    return PublishJob(**{**data, **changes})


def publisher(answers: dict[str, Any], **settings: Any) -> tuple[TikTokPublisher, FakeTikTok]:
    fake = FakeTikTok(answers)
    plugin = TikTokPublisher(
        TikTokSettings(**settings), fake, fake.sleep, lambda: fake.now, fake.stored.__setitem__
    )
    return plugin, fake


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    path.write_bytes(b"0123456789" * 100)
    return path


def test_chunks_follow_tiktoks_rule() -> None:
    assert chunks(50_000_123, 10_000_000)[-1] == (40_000_000, 50_000_123)  # their own example
    assert len(chunks(50_000_123, 10_000_000)) == 5
    assert chunks(4 * MiB, 16 * MiB) == [(0, 4 * MiB)]
    assert chunks(31 * MiB, 16 * MiB) == [(0, 31 * MiB)]


def test_an_inbox_upload_and_the_new_refresh_token_is_kept(video: Path) -> None:
    plugin, fake = publisher({})
    receipt = plugin.publish(job(), video, CREDS)
    assert (receipt.remote_id, receipt.url) == ("P1", "")
    assert fake.stored == {"TIKTOK_REFRESH_TOKEN": "new-refresh"}
    form = dict(urllib.parse.parse_qsl(fake.of("token")[0][3].decode()))
    assert form["grant_type"] == "refresh_token" and form["refresh_token"] == "old-refresh"
    (init,) = fake.of("init")
    assert "/inbox/" in init[1]
    assert json.loads(init[3]) == {
        "source_info": {"source": "FILE_UPLOAD", "video_size": 1000, "chunk_size": 1000,
                        "total_chunk_count": 1}
    }  # fmt: skip
    (put,) = fake.of("put")
    assert put[2]["Content-Range"] == "bytes 0-999/1000" and put[3] == video.read_bytes()
    assert "Authorization" not in put[2]


def test_a_direct_post_sends_the_approved_caption(video: Path) -> None:
    plugin, fake = publisher({"status": state("PUBLISH_COMPLETE")}, mode="direct")
    plugin.publish(job(), video, CREDS)
    post = json.loads(fake.of("init")[0][3])["post_info"]
    assert post["title"] == "Vienna water\n\nFrom the Alps."
    assert post["privacy_level"] == "SELF_ONLY"


def test_a_large_video_goes_in_ordered_chunks(video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tiktok, "MiB", 60)  # 5 "MiB" = 300 bytes
    plugin, fake = publisher({"put": [Response(206, {}, b""), Response(503, {}, b""),
                                      Response(416, {}, b""), Response(201, {}, b"")]},
                             chunk_mib=5)  # fmt: skip
    plugin.publish(job(), video, CREDS)
    ranges = [c[2]["Content-Range"] for c in fake.of("put")]
    assert ranges == ["bytes 0-299/1000", "bytes 300-599/1000", "bytes 300-599/1000",
                      "bytes 600-999/1000"]  # fmt: skip


@pytest.mark.parametrize(
    ("answers", "settings", "message"),
    [
        ({"token": Response(400, {}, b'{"error": "invalid_grant"}')}, {}, "invalid_grant"),
        ({"token": Response(200, {}, b"<html>")}, {}, "no refresh token"),
        ({"token": Response(200, {}, b'{"refresh_token": "r"}')}, {}, "no access token"),
        ({"token": TimeoutError()}, {}, "tiktok_auth again"),
        ({"init": reply(code="spam_risk", status=403)}, {}, r"HTTP 403 \(spam_risk\)"),
        ({"init": reply({"upload_url": ADDRESS})}, {}, "no publish_id"),
        ({"init": reply({"publish_id": "P", "upload_url": "https://evil.example/"})}, {},
         "not on"),
        ({"init": TimeoutError()}, {}, "connection failed"),
        ({"creator": reply(code="reached_active_user_cap")}, {"mode": "direct"}, "user_cap"),
        ({"creator": reply({"privacy_level_options": ["PUBLIC_TO_EVERYONE"]})},
         {"mode": "direct"}, "does not offer"),
        ({"put": Response(403, {}, b"")}, {}, "HTTP 403"),
        ({"status": state("FAILED", fail_reason="frame_rate_check_failed")}, {}, "frame_rate"),
    ],
)  # fmt: skip
def test_failures_are_plain_errors(
    video: Path, answers: dict[str, Any], settings: dict[str, Any], message: str
) -> None:
    plugin, _ = publisher(answers, max_retries=1, **settings)
    with pytest.raises(TikTokError, match=message):
        plugin.publish(job(), video, CREDS)


def test_a_chunk_before_the_last_that_never_arrives_stops(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tiktok, "MiB", 60)
    plugin, fake = publisher({"put": ConnectionResetError()}, chunk_mib=5, max_retries=1)
    with pytest.raises(TikTokError, match="connection failed"):
        plugin.publish(job(), video, CREDS)
    assert fake.of("status") == []


def test_a_lost_answer_to_the_last_chunk_is_settled_by_the_status(video: Path) -> None:
    plugin, _ = publisher({"put": TimeoutError()}, max_retries=1)
    assert plugin.publish(job(), video, CREDS).remote_id == "P1"


@pytest.mark.parametrize("answer", [state("PROCESSING_UPLOAD"), TimeoutError(), reply(status=500)])
def test_an_unconfirmed_upload_needs_review(video: Path, answer: object) -> None:
    plugin, _ = publisher({"status": answer}, wait_minutes=1)
    with pytest.raises(UploadMayExistError, match="P1"):
        plugin.publish(job(), video, CREDS)


def test_the_inbox_is_not_the_end_of_a_direct_post(video: Path) -> None:
    plugin, _ = publisher({"status": state("SEND_TO_USER_INBOX")}, mode="direct", wait_minutes=1)
    with pytest.raises(UploadMayExistError):
        plugin.publish(job(), video, CREDS)


def test_a_refresh_token_that_cannot_be_kept_stops_before_the_upload(video: Path) -> None:
    def refuse(name: str, value: str) -> None:
        raise RuntimeError(f"locked {value}")

    fake = FakeTikTok({})
    plugin = TikTokPublisher(TikTokSettings(), fake, fake.sleep, lambda: 0.0, refuse)
    with pytest.raises(TikTokError, match="could not be stored") as error:
        plugin.publish(job(), video, CREDS)
    assert "new-refresh" not in str(error.value) and fake.of("init") == []


def test_an_empty_file_or_a_long_caption_sends_nothing(tmp_path: Path, video: Path) -> None:
    empty = tmp_path / "e.mp4"
    empty.write_bytes(b"")
    plugin, fake = publisher({}, mode="direct")
    with pytest.raises(TikTokError, match="is empty"):
        plugin.publish(job(), empty, CREDS)
    with pytest.raises(TikTokError, match="TikTok allows 2200"):
        plugin.publish(job(description="😀" * 1100), video, CREDS)  # 2 UTF-16 units each
    assert fake.calls == []


@pytest.mark.parametrize("status", [400, 403, 404, 416])
def test_a_refused_repeat_of_the_last_chunk_is_settled_by_the_status(
    video: Path, status: int
) -> None:
    plugin, fake = publisher({"put": [TimeoutError(), Response(status, {}, b"")]})
    assert plugin.publish(job(), video, CREDS).remote_id == "P1"
    assert len(fake.of("put")) == 2


@pytest.mark.parametrize("where", ["put", "status"])
def test_ctrl_c_once_tiktok_may_have_the_video_needs_review(video: Path, where: str) -> None:
    plugin, _ = publisher({where: KeyboardInterrupt()})
    with pytest.raises(UploadMayExistError, match="P1"):
        plugin.publish(job(), video, CREDS)
