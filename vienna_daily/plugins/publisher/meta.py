"""What the Instagram and Facebook publishers share: the Meta Graph API (official only).

Docs read 2026-12-24: developers.facebook.com, "Content Publishing" + "Resumable Uploads"
(Instagram platform), "Reels Publishing" and the Page Videos reference (Video API), v27.0.

- Requests that can be repeated without publishing anything (opening an upload, sending bytes,
  asking a status) are retried after a dropped link or a 5xx, with backoff.
- The one request that publishes is sent exactly once (`publish_once`): when its outcome is
  unknown it raises UploadMayExistError, so core records needs_review and never repeats it.
- The Page token travels in the request body or the Authorization header, never in a URL.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from vienna_daily.core.credentials import redact
from vienna_daily.plugins.protocols import UploadMayExistError
from vienna_daily.plugins.publisher.youtube import Response, Transport

logger = logging.getLogger(__name__)
T = TypeVar("T")

GRAPH = "https://graph.facebook.com"
UPLOAD_PREFIX = "https://rupload.facebook.com/"
# Graph: 1 unknown error, 2 service unavailable; Instagram: -1 server error, -2 timeout
UNKNOWN_CODES = (1, 2, -1, -2)


class MetaError(Exception):
    """The upload could not be done; nothing was published (never holds a credential)."""


class MetaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    api_version: str = Field(default="v27.0", pattern=r"^v[0-9]+\.[0-9]+$")
    timeout_seconds: float = Field(default=600.0, gt=0, le=3600)
    max_retries: int = Field(default=5, ge=0, le=20)
    poll_seconds: float = Field(default=30.0, ge=1, le=300)
    wait_minutes: float = Field(default=20.0, gt=0, le=120)  # for the platform's processing


def answer(response: Response, what: str) -> dict[str, Any]:
    try:
        data = json.loads(response.body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise MetaError(f"{what}: the answer is not JSON (HTTP {response.status})") from None
    if not isinstance(data, dict):
        raise MetaError(f"{what}: unexpected answer (HTTP {response.status})")
    return data


def _error(response: Response) -> dict[str, Any]:
    try:
        data = json.loads(response.body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    for name in ("error", "debug_info"):  # Graph API / rupload
        if isinstance(data.get(name), dict):
            return dict(data[name])
    return {}


def api_error(response: Response, what: str, hidden: Iterable[str]) -> MetaError:
    """A short description; `hidden` values are removed BEFORE a long message is cut (a cut
    token would no longer be recognised by any later redaction)."""
    error = _error(response)
    parts = [f"{name} {error[name]}" for name in ("code", "error_subcode") if name in error]
    parts += [
        redact(str(error[name]), hidden)[:200] for name in ("type", "message") if error.get(name)
    ]
    return MetaError(
        f"{what}: HTTP {response.status}" + (f" ({', '.join(parts)})" if parts else "")
    )


def multipart(fields: Mapping[str, str], name: str, data: bytes) -> tuple[str, bytes]:
    """(content type, body) of a form with one binary part `name`."""
    boundary = "vienna-daily-7f3a9c51d2e84b06"
    while boundary.encode() in data:  # practically never
        boundary += "x"
    lines = b""
    for key, value in fields.items():
        lines += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        ).encode()
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="chunk"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    body = b"".join((lines, head, data, f"\r\n--{boundary}--\r\n".encode()))
    return f"multipart/form-data; boundary={boundary}", body


class Graph:
    """Graph API calls with one Page token."""

    def __init__(
        self,
        settings: MetaSettings,
        token: str,
        send: Transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._token = token
        self._send = send
        self._sleep = sleep
        self._clock = clock

    def error(self, response: Response, what: str) -> MetaError:
        return api_error(response, what, (self._token,))

    def url(self, node: str, host: str = GRAPH) -> str:
        return f"{host}/{self.settings.api_version}/{node}"

    def retrying(self, call: Callable[[], Response], what: str) -> Response:
        """`call` again after a dropped link or a 5xx (1, 2, 4 ... s, max 64)."""
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = call()
            except OSError as exc:
                if attempt == self.settings.max_retries:
                    raise MetaError(f"{what}: connection failed ({type(exc).__name__})") from None
            else:
                if response.status < 500 or attempt == self.settings.max_retries:
                    return response
            self._sleep(float(min(2**attempt, 64)))
        raise AssertionError("unreachable")  # pragma: no cover

    def get(self, node: str, fields: str, what: str) -> dict[str, Any]:
        url = self.url(node) + "?" + urllib.parse.urlencode({"fields": fields})
        headers = {"Authorization": f"OAuth {self._token}"}
        timeout = self.settings.timeout_seconds
        response = self.retrying(lambda: self._send("GET", url, headers, None, timeout), what)
        if response.status != 200:
            raise self.error(response, what)
        return answer(response, what)

    def _form(self, url: str, fields: Mapping[str, str]) -> Response:
        body = urllib.parse.urlencode({**fields, "access_token": self._token}).encode("ascii")
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        return self._send("POST", url, headers, body, self.settings.timeout_seconds)

    def post(self, url: str, fields: Mapping[str, str], what: str) -> dict[str, Any]:
        """A POST that publishes nothing, so it may be repeated."""
        response = self.retrying(lambda: self._form(url, fields), what)
        if response.status != 200:
            raise self.error(response, what)
        return answer(response, what)

    def post_chunk(
        self, url: str, fields: Mapping[str, str], name: str, data: bytes, what: str
    ) -> dict[str, Any]:
        kind, body = multipart({**fields, "access_token": self._token}, name, data)
        headers = {"Content-Type": kind}
        timeout = self.settings.timeout_seconds
        response = self.retrying(lambda: self._send("POST", url, headers, body, timeout), what)
        if response.status != 200:
            raise self.error(response, what)
        return answer(response, what)

    def publish_once(self, url: str, fields: Mapping[str, str], what: str) -> dict[str, Any]:
        """The request that publishes: one try. A clear refusal is a MetaError; anything that
        leaves the outcome open is an UploadMayExistError."""
        check = "the video may be published: check the platform before publishing again"
        try:
            response = self._form(url, fields)
        except (OSError, KeyboardInterrupt) as exc:
            raise UploadMayExistError(
                f"{what}: no answer ({type(exc).__name__}); {check}"
            ) from None
        if response.status != 200:
            error = self.error(response, what)
            found = _error(response)
            unclear = found.get("code") in UNKNOWN_CODES or found.get("is_transient") is True
            if response.status >= 500 or unclear:
                raise UploadMayExistError(f"{error}; {check}")
            raise error
        try:
            data = answer(response, what)
        except MetaError as exc:
            raise UploadMayExistError(f"{exc}; {check}") from None
        if data.get("success") is False:
            raise UploadMayExistError(f"{what}: the answer says success false; {check}")
        return data

    def send_file(self, upload_url: str, video: Path, size: int, held: Callable[[], int]) -> None:
        """The whole file to a rupload address; after a failure, on from `held()` bytes."""
        what = "uploading the video"
        if not upload_url.startswith(UPLOAD_PREFIX):  # the token goes there
            raise MetaError(f"{what}: the upload address is not on {UPLOAD_PREFIX}")
        offset = 0
        for attempt in range(self.settings.max_retries + 1):
            with video.open("rb") as handle:
                handle.seek(offset)
                data = handle.read()
            headers = {
                "Authorization": f"OAuth {self._token}",
                "offset": str(offset),
                "file_size": str(size),
                "Content-Type": "application/octet-stream",
            }
            try:
                response = self._send(
                    "POST", upload_url, headers, data, self.settings.timeout_seconds
                )
            except OSError as exc:
                problem = MetaError(f"{what}: connection failed ({type(exc).__name__})")
            else:
                if response.status == 200:
                    if answer(response, what).get("success") is not True:
                        raise MetaError(f"{what}: the answer does not confirm the upload")
                    return
                problem = self.error(response, what)
                if response.status < 500 and _error(response).get("retriable") is not True:
                    raise problem
            if attempt == self.settings.max_retries:
                raise problem
            self._sleep(float(min(2**attempt, 64)))
            offset = held()
            if offset >= size:
                return
            if offset < 0:
                raise MetaError(f"{what}: the platform reports a negative offset")

    def accepted(self, look: Callable[[], T], otherwise: T) -> T:
        """`look` after the platform took the video: Ctrl+C ends only the looking. The upload is
        done, so it must be recorded, or the next run would post it a second time."""
        try:
            return look()
        except KeyboardInterrupt:
            logger.warning("Stopped while waiting; the platform already has the video")
            return otherwise

    def wait(self, look: Callable[[], bool]) -> bool:
        """`look` every poll_seconds until it is True; False after wait_minutes."""
        end = self._clock() + self.settings.wait_minutes * 60
        while not look():
            if self._clock() >= end:
                return False
            self._sleep(self.settings.poll_seconds)
        return True


def text_id(data: Mapping[str, Any], name: str, what: str) -> str:
    value = data.get(name)
    if isinstance(value, bool) or not isinstance(value, str | int) or not str(value):
        raise MetaError(f"{what}: the answer has no {name}")
    return str(value)


def uploaded_bytes(phase: object) -> int:
    """bytes_transferred of an uploading_phase (the Facebook docs spell it bytes_transfered)."""
    if isinstance(phase, Mapping):
        for name in ("bytes_transferred", "bytes_transfered"):
            value = phase.get(name)
            if isinstance(value, str | int) and str(value).isdigit():
                return int(value)
    return 0
