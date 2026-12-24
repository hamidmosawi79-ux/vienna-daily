"""TikTok publisher: one video through the official Content Posting API (FILE_UPLOAD).

Docs read 2026-12-24: developers.tiktok.com, Content Posting API (upload, direct post, status,
media transfer) and OAuth token management.

- `mode: inbox` (default, scope video.upload): the video goes to the account's TikTok inbox;
  the lead opens the notification, pastes the caption (caption_<profile>.txt: this mode cannot
  send one) and posts it in the app. Nobody sees anything before that.
- `mode: direct` (scope video.publish): posted with the approved caption and `privacy_level`
  (default SELF_ONLY). TikTok lets an app it has not audited post to private accounts only.

Credentials: TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET, TIKTOK_REFRESH_TOKEN (made by
devtools/tiktok_auth.py). TikTok replaces the refresh token at each use and the old one dies at
once, so the new one is stored in the Windows Credential Manager before anything else happens;
the token must therefore not be in .env.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.credentials import Credentials, store_credential
from vienna_daily.plugins.protocols import PUBLISHER_INTERFACE, UploadMayExistError
from vienna_daily.plugins.publisher.youtube import MiB, Response, Transport, urllib_transport

API = "https://open.tiktokapis.com/v2"
TOKEN_URL = f"{API}/oauth/token/"
TOKEN_NAME = "TIKTOK_REFRESH_TOKEN"
UPLOAD_HOST = ".tiktokapis.com"
MAX_CAPTION_UNITS = 2200  # UTF-16 code units


class TikTokError(Exception):
    """The upload could not be done; nothing was posted (never holds a credential)."""


class TikTokSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["inbox", "direct"] = "inbox"
    privacy_level: Literal[
        "SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR", "PUBLIC_TO_EVERYONE"
    ] = "SELF_ONLY"  # direct mode only
    chunk_mib: int = Field(
        default=16, ge=5, le=30
    )  # a file below two chunks goes whole; limit 64 MB
    timeout_seconds: float = Field(default=300.0, gt=0, le=3600)
    max_retries: int = Field(default=5, ge=0, le=20)
    poll_seconds: float = Field(default=10.0, ge=2, le=300)  # at most 30 questions a minute
    wait_minutes: float = Field(default=15.0, gt=0, le=120)


def json_object(response: Response) -> dict[str, Any]:
    try:
        data = json.loads(response.body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def token_answer(response: Response, what: str) -> dict[str, Any]:
    """An OAuth token answer with a refresh token, or a TikTokError naming only its code."""
    data = json_object(response)
    if response.status != 200 or "error" in data:
        raise TikTokError(f"{what}: HTTP {response.status} ({data.get('error', 'no reason')})")
    if not isinstance(data.get("refresh_token"), str) or not data["refresh_token"]:
        raise TikTokError(f"{what}: no refresh token in the answer")
    return data


def chunks(size: int, chunk: int) -> list[tuple[int, int]]:
    """[start, end) of each chunk: `size // chunk` of them, the last one takes the rest."""
    count = max(1, size // chunk)
    return [(i * chunk, size if i == count - 1 else (i + 1) * chunk) for i in range(count)]


def caption(job: PublishJob) -> str:
    text = f"{job.title}\n\n{job.description}".strip()
    units = len(text.encode("utf-16-le")) // 2
    if units > MAX_CAPTION_UNITS:
        raise TikTokError(f"caption has {units} characters; TikTok allows {MAX_CAPTION_UNITS}")
    return text


class TikTokPublisher:
    name: ClassVar[str] = "tiktok"
    interface_version: ClassVar[int] = PUBLISHER_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = TikTokSettings
    credential_names: ClassVar[tuple[str, ...]] = (
        "TIKTOK_CLIENT_KEY",
        "TIKTOK_CLIENT_SECRET",
        TOKEN_NAME,
    )

    def __init__(
        self,
        settings: BaseModel,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        store: Callable[[str, str], None] = store_credential,
    ) -> None:
        assert isinstance(settings, TikTokSettings)
        self.settings = settings
        self._send, self._sleep, self._clock, self._store = transport, sleep, clock, store

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt:
        direct = self.settings.mode == "direct"
        text = caption(job) if direct else ""
        size = video.stat().st_size
        if size <= 0:
            raise TikTokError(f"{video.name} is empty")
        token = self._access_token(credentials)
        chunk = self.settings.chunk_mib * MiB
        parts = chunks(size, chunk)
        request: dict[str, Any] = {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": size,
                "chunk_size": size if len(parts) == 1 else chunk,
                "total_chunk_count": len(parts),
            }
        }
        path = "post/publish/inbox/video/init/"
        if direct:
            path = "post/publish/video/init/"
            self._check_privacy(token)
            request["post_info"] = {
                "title": text,
                "privacy_level": self.settings.privacy_level,
                "brand_content_toggle": False,
                "brand_organic_toggle": False,
            }
        opened = self._api(path, token, request, "opening the upload")
        publish_id, address = opened.get("publish_id"), opened.get("upload_url")
        if not isinstance(publish_id, str) or not publish_id or not isinstance(address, str):
            raise TikTokError("opening the upload: no publish_id or upload_url in the answer")
        where = urllib.parse.urlsplit(address)
        if where.scheme != "https" or not (where.hostname or "").endswith(UPLOAD_HOST):
            raise TikTokError(f"opening the upload: the address is not on *{UPLOAD_HOST}")
        with video.open("rb") as handle:
            for start, end in parts[:-1]:
                handle.seek(start)
                self._put(address, handle.read(end - start), start, size)
            start = parts[-1][0]
            handle.seek(start)
            data = handle.read()
        try:  # from the last chunk on TikTok may have the whole video
            self._put(address, data, start, size)
            self._finished(publish_id, token)
        except KeyboardInterrupt:
            raise UploadMayExistError(
                f"stopped while TikTok took the video ({publish_id}); check the TikTok app "
                "before publishing again"
            ) from None
        return PublishReceipt(remote_id=publish_id)

    def _access_token(self, credentials: Credentials) -> str:
        old = credentials[TOKEN_NAME]
        fields = {
            "client_key": credentials["TIKTOK_CLIENT_KEY"],
            "client_secret": credentials["TIKTOK_CLIENT_SECRET"],
            "grant_type": "refresh_token",
            "refresh_token": old,
        }
        what = "OAuth token refresh"
        again = "run python -m vienna_daily.devtools.tiktok_auth again"
        try:  # one try: a repeated refresh would use a token TikTok may have replaced
            response = self._send(
                "POST",
                TOKEN_URL,
                {"Content-Type": "application/x-www-form-urlencoded"},
                urllib.parse.urlencode(fields).encode("ascii"),
                self.settings.timeout_seconds,
            )
        except OSError as exc:
            raise TikTokError(
                f"{what}: connection failed ({type(exc).__name__}); if it keeps failing, {again}"
            ) from None
        data = token_answer(response, what)
        if data["refresh_token"] != old:
            try:
                self._store(TOKEN_NAME, data["refresh_token"])
            except Exception as exc:  # keyring errors are not OSError; the token is never shown
                raise TikTokError(
                    f"{what}: the new refresh token could not be stored "
                    f"({type(exc).__name__}): {again}"
                ) from None
        token = data.get("access_token")
        if not isinstance(token, str) or not token:
            raise TikTokError(f"{what}: no access token in the answer")
        return token

    def _call(self, path: str, token: str, body: Mapping[str, Any]) -> Response:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        return self._send("POST", f"{API}/{path}", headers, data, self.settings.timeout_seconds)

    def _api(self, path: str, token: str, body: Mapping[str, Any], what: str) -> dict[str, Any]:
        """One API call that posts nothing by itself (an upload without its bytes expires)."""
        for attempt in range(self.settings.max_retries + 1):
            last = attempt == self.settings.max_retries
            try:
                response = self._call(path, token, body)
            except OSError as exc:
                if last:
                    raise TikTokError(f"{what}: connection failed ({type(exc).__name__})") from None
            else:
                if response.status < 500 or last:
                    return _data(response, what)
            self._sleep(float(min(2**attempt, 64)))
        raise AssertionError("unreachable")  # pragma: no cover

    def _check_privacy(self, token: str) -> None:
        what = "asking the creator's options"
        info = self._api("post/publish/creator_info/query/", token, {}, what)
        options = info.get("privacy_level_options")
        level = self.settings.privacy_level
        if not isinstance(options, list) or level not in options:
            raise TikTokError(f"this account does not offer privacy_level {level}: {options}")

    def _put(self, address: str, data: bytes, start: int, size: int) -> None:
        """One chunk. After the last chunk was sent, an open outcome is left to the status
        question (`_finished`), which TikTok can answer."""
        end = start + len(data)
        headers = {
            "Content-Type": "video/mp4",
            "Content-Length": str(len(data)),
            "Content-Range": f"bytes {start}-{end - 1}/{size}",
        }
        what = f"uploading bytes {start}-{end - 1}"
        problem = ""
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = self._send("PUT", address, headers, data, self.settings.timeout_seconds)
            except OSError as exc:
                problem = f"connection failed ({type(exc).__name__})"
            else:
                if response.status in (200, 201, 206):
                    return
                if attempt and (response.status == 416 or (end == size and response.status < 500)):
                    return  # an earlier try arrived, only its answer was lost (_finished asks)
                problem = f"HTTP {response.status}"
                if response.status < 500:
                    raise TikTokError(f"{what}: {problem}")
            if attempt < self.settings.max_retries:
                self._sleep(float(min(2**attempt, 64)))
        if end < size:
            raise TikTokError(f"{what}: {problem}")

    def _finished(self, publish_id: str, token: str) -> None:
        """Wait until TikTok says the video arrived (inbox) or is posted (direct)."""
        done: tuple[str, ...] = ("SEND_TO_USER_INBOX", "PUBLISH_COMPLETE")
        if self.settings.mode == "direct":
            done = ("PUBLISH_COMPLETE",)
        end = self._clock() + self.settings.wait_minutes * 60
        seen = "no answer"
        while True:
            try:
                response = self._call(
                    "post/publish/status/fetch/", token, {"publish_id": publish_id}
                )
                data = _data(response, "asking the status")
            except (OSError, TikTokError) as exc:
                seen = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
            else:
                seen = str(data.get("status", ""))
                if seen in done:
                    return
                if seen == "FAILED":
                    raise TikTokError(f"TikTok refused the video: {data.get('fail_reason')}")
            if self._clock() >= end:
                raise UploadMayExistError(
                    f"TikTok has the video ({publish_id}) but did not confirm it within "
                    f"{self.settings.wait_minutes:g} minutes (last: {seen}); check the TikTok "
                    "app before publishing again"
                )
            self._sleep(self.settings.poll_seconds)


def _data(response: Response, what: str) -> dict[str, Any]:
    """`data` of an API answer; its error object decides, whatever the HTTP status."""
    body = json_object(response)
    error = body.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    if response.status != 200 or code != "ok":
        raise TikTokError(f"{what}: HTTP {response.status} ({code or 'no error code'})")
    data = body.get("data")
    return data if isinstance(data, dict) else {}
