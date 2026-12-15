"""YouTube publisher: uploads one video through the official YouTube Data API v3.

Core (vienna_daily/publish/core.py) calls this plugin only for a real publish: dry_run false,
the real_publish flag on, an approved Stage 8 plan, and the publish lock held. It passes the
three declared credentials (from .env or the Windows Credential Manager, never YAML):

- YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET: the OAuth client of a Google Cloud project with
  the YouTube Data API v3 enabled (an "installed app" / desktop client);
- YOUTUBE_REFRESH_TOKEN: made once by the lead with `python -m
  vienna_daily.devtools.youtube_auth` (scope youtube.upload only).

The upload is the documented resumable protocol: a session is opened with the video's
metadata, then the file is sent in chunks; a dropped connection or a 5xx asks the server how
much it holds and goes on from there (bounded retries). A 4xx (bad metadata, quota, auth) is
an error at once. Videos are uploaded `private` unless the plugin's settings say otherwise,
so the lead can check them on YouTube before they are shown to anyone.

The approved title and description are sent exactly as approved. YouTube's limits (title at
most 100 characters, description at most 5000 bytes, neither may contain < or >) are checked
before anything is sent: an approved text that breaks them fails without an upload, never
shortened silently.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import PUBLISHER_INTERFACE, UploadMayExistError

TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
WATCH_URL = "https://www.youtube.com/watch?v="
SCOPE = "https://www.googleapis.com/auth/youtube.upload"

MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_BYTES = 5000
MAX_TAGS_CHARS = 500
MiB = 1024 * 1024


class YouTubeError(Exception):
    """The upload could not be done (the message never holds a credential)."""


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]  # names in lower case
    body: bytes


# (method, url, headers, body, timeout seconds) -> Response; raises OSError on a dropped link.
Transport = Callable[[str, str, Mapping[str, str], bytes | None, float], Response]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """YouTube answers 308 ("resume incomplete") during an upload: not a redirect."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> urllib.request.Request | None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
) -> Response:
    """One HTTPS request with the standard library; every status comes back as a Response."""
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with _OPENER.open(request, timeout=timeout) as answer:
            return Response(
                answer.status, {k.lower(): v for k, v in answer.headers.items()}, answer.read()
            )
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except http.client.HTTPException as broken:  # the link dropped inside the answer
            raise ConnectionError(f"broken answer ({type(broken).__name__})") from None
        return Response(exc.code, {k.lower(): v for k, v in exc.headers.items()}, body)
    except http.client.HTTPException as exc:  # IncompleteRead, BadStatusLine: not OSError
        raise ConnectionError(f"broken answer ({type(exc).__name__})") from None


class YouTubeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    privacy_status: Literal["private", "unlisted", "public"] = "private"
    category_id: str = Field(default="19", pattern=r"^[0-9]+$")  # 19 = Travel & Events
    made_for_kids: bool = False
    chunk_mib: int = Field(default=16, ge=1, le=256)
    timeout_seconds: float = Field(default=120.0, gt=0, le=3600)
    max_retries: int = Field(default=5, ge=0, le=20)


def check_metadata(job: PublishJob) -> None:
    """Refuse an approved text YouTube would reject or change (before any request)."""
    if len(job.title) > MAX_TITLE_CHARS:
        raise YouTubeError(
            f"title has {len(job.title)} characters; YouTube allows {MAX_TITLE_CHARS}"
        )
    size = len(job.description.encode("utf-8"))
    if size > MAX_DESCRIPTION_BYTES:
        raise YouTubeError(f"description has {size} bytes; YouTube allows {MAX_DESCRIPTION_BYTES}")
    for label, text in (("title", job.title), ("description", job.description)):
        if "<" in text or ">" in text:
            raise YouTubeError(f"the {label} contains < or >, which YouTube refuses")
    if sum(len(tag) for tag in job.tags) > MAX_TAGS_CHARS:
        raise YouTubeError(f"tags are longer than {MAX_TAGS_CHARS} characters in total")


def json_answer(response: Response, what: str) -> dict[str, Any]:
    try:
        data = json.loads(response.body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise YouTubeError(f"{what}: the answer is not JSON (HTTP {response.status})") from None
    if not isinstance(data, dict):
        raise YouTubeError(f"{what}: unexpected answer (HTTP {response.status})")
    return data


def api_error(response: Response, what: str) -> YouTubeError:
    """A short, credential-free description of an error answer."""
    reason = ""
    try:
        data = json.loads(response.body.decode("utf-8"))
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            errors = error.get("errors")
            if isinstance(errors, list) and errors and isinstance(errors[0], dict):
                reason = str(errors[0].get("reason", ""))
            reason = reason or str(error.get("status", "") or error.get("message", ""))
        elif isinstance(error, str):  # OAuth errors: {"error": "invalid_grant", ...}
            reason = error
    except (UnicodeError, json.JSONDecodeError, AttributeError):
        pass
    return YouTubeError(f"{what}: HTTP {response.status}" + (f" ({reason})" if reason else ""))


class YouTubePublisher:
    name: ClassVar[str] = "youtube"
    interface_version: ClassVar[int] = PUBLISHER_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = YouTubeSettings
    credential_names: ClassVar[tuple[str, ...]] = (
        "YOUTUBE_CLIENT_ID",
        "YOUTUBE_CLIENT_SECRET",
        "YOUTUBE_REFRESH_TOKEN",
    )

    def __init__(
        self,
        settings: BaseModel,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        assert isinstance(settings, YouTubeSettings)
        self.settings = settings
        self._send = transport
        self._sleep = sleep

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt:
        check_metadata(job)
        size = video.stat().st_size
        if size <= 0:
            raise YouTubeError(f"{video.name} is empty")
        token = self._access_token(credentials)
        session = self._open_session(job, size, token)
        video_id = self._upload(video, size, session, token)
        return PublishReceipt(remote_id=video_id, url=WATCH_URL + video_id)

    def _access_token(self, credentials: Credentials) -> str:
        body = urllib.parse.urlencode(
            {
                "client_id": credentials["YOUTUBE_CLIENT_ID"],
                "client_secret": credentials["YOUTUBE_CLIENT_SECRET"],
                "refresh_token": credentials["YOUTUBE_REFRESH_TOKEN"],
                "grant_type": "refresh_token",
            }
        ).encode("ascii")
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        response = self._send("POST", TOKEN_URL, headers, body, self.settings.timeout_seconds)
        if response.status != 200:
            raise api_error(response, "OAuth token refresh failed")
        token = json_answer(response, "OAuth token refresh").get("access_token")
        if not isinstance(token, str) or not token:
            raise YouTubeError("OAuth token refresh: no access token in the answer")
        return token

    def _open_session(self, job: PublishJob, size: int, token: str) -> str:
        metadata = {
            "snippet": {
                "title": job.title,
                "description": job.description,
                "tags": list(job.tags),
                "categoryId": self.settings.category_id,
            },
            "status": {
                "privacyStatus": self.settings.privacy_status,
                "selfDeclaredMadeForKids": self.settings.made_for_kids,
            },
        }
        url = (
            UPLOAD_URL
            + "?"
            + urllib.parse.urlencode({"uploadType": "resumable", "part": "snippet,status"})
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(size),
            "X-Upload-Content-Type": "video/mp4",
        }
        body = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
        response = self._retrying(
            lambda: self._send("POST", url, headers, body, self.settings.timeout_seconds),
            "opening the upload session",
        )
        if response.status != 200:
            raise api_error(response, "opening the upload session failed")
        location = response.headers.get("location", "")
        if not location.startswith("https://"):
            raise YouTubeError("opening the upload session: no upload address in the answer")
        return location

    def _retrying(self, call: Callable[[], Response], what: str) -> Response:
        """`call` again after a dropped link or a 5xx, with backoff (1, 2, 4 ... s, max 64)."""
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = call()
            except OSError as exc:
                if attempt == self.settings.max_retries:
                    raise YouTubeError(
                        f"{what}: connection failed ({type(exc).__name__})"
                    ) from None
            else:
                if response.status < 500 or attempt == self.settings.max_retries:
                    return response
            self._sleep(float(min(2**attempt, 64)))
        raise AssertionError("unreachable")  # pragma: no cover

    def _status(self, session: str, size: int, token: str) -> tuple[int, str]:
        """After a failed chunk: (bytes the server holds, the video id if it finished)."""
        headers = {"Authorization": f"Bearer {token}", "Content-Range": f"bytes */{size}"}
        response = self._retrying(
            lambda: self._send("PUT", session, headers, b"", self.settings.timeout_seconds),
            "asking the upload status",
        )
        if response.status in (200, 201):
            return size, _video_id(response)
        if response.status != 308:
            raise api_error(response, "asking the upload status failed")
        return _range_end(response), ""

    def _upload(self, video: Path, size: int, session: str, token: str) -> str:
        """Send the file; once its last byte was sent, any failure means YouTube may hold
        the video: UploadMayExistError (core: needs_review, never uploaded again)."""
        last_sent: list[bool] = []
        try:
            return self._chunks(video, size, session, token, last_sent)
        except YouTubeError as exc:
            if last_sent:
                raise UploadMayExistError(
                    f"{exc}; the last chunk was sent, so YouTube may hold the video: check "
                    "YouTube Studio before publishing again"
                ) from None
            raise

    def _chunks(
        self, video: Path, size: int, session: str, token: str, last_sent: list[bool]
    ) -> str:
        chunk = self.settings.chunk_mib * MiB  # a multiple of 256 KiB, as YouTube requires
        offset = 0
        failures = 0  # failed tries in a row
        with video.open("rb") as handle:
            while True:
                handle.seek(offset)
                data = handle.read(chunk)
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "video/mp4",
                    "Content-Range": f"bytes {offset}-{offset + len(data) - 1}/{size}",
                }
                if offset + len(data) >= size:
                    last_sent.append(True)
                try:
                    response = self._send(
                        "PUT", session, headers, data, self.settings.timeout_seconds
                    )
                except OSError as exc:
                    problem = f"connection failed ({type(exc).__name__})"
                else:
                    if response.status in (200, 201):
                        return _video_id(response)
                    if response.status == 308:
                        held = _range_end(response)
                        if held > offset:
                            offset, failures = held, 0
                            continue
                        problem = "the server took none of the chunk"
                    elif response.status < 500:
                        raise api_error(response, "uploading the video failed")
                    else:
                        problem = f"HTTP {response.status}"
                failures += 1
                if failures > self.settings.max_retries:
                    raise YouTubeError(f"uploading the video failed after retries: {problem}")
                self._sleep(float(min(2 ** (failures - 1), 64)))
                offset, video_id = self._status(session, size, token)
                if video_id:
                    return video_id


def _range_end(response: Response) -> int:
    """The next byte to send after a 308: one past the end of its Range header (none: 0)."""
    value = response.headers.get("range", "")
    if not value:
        return 0
    try:
        return int(value.rsplit("-", 1)[1]) + 1
    except (IndexError, ValueError):
        raise YouTubeError(f"upload status: unreadable Range header {value!r}") from None


def _video_id(response: Response) -> str:
    """The id from a 200/201 answer: the upload is complete, so a bad answer means the video
    exists without a known id (UploadMayExistError)."""
    try:
        video_id = json_answer(response, "finishing the upload").get("id")
    except YouTubeError as exc:
        raise UploadMayExistError(f"the upload finished but {exc}") from None
    if not isinstance(video_id, str) or not video_id:
        raise UploadMayExistError("the upload finished but the answer has no video id")
    return video_id
