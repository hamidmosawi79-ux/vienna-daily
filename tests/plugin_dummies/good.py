"""A working dummy of each plugin kind."""

from __future__ import annotations

import base64
from datetime import date
from pathlib import Path
from typing import ClassVar, Literal
from urllib.parse import quote

from PIL import Image
from pydantic import BaseModel, ConfigDict

from vienna_daily.contracts import FactFile, validate
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import (
    FACT_SOURCE_INTERFACE,
    OVERLAY_TEMPLATE_INTERFACE,
    PUBLISHER_INTERFACE,
    FactSourceContext,
    UploadMayExistError,
)


class DummySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    topic: str = "dummy topic"


class DummyFactSource:
    name: ClassVar[str] = "dummy"
    interface_version: ClassVar[int] = FACT_SOURCE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = DummySettings

    def __init__(self, settings: BaseModel, context: FactSourceContext) -> None:
        assert isinstance(settings, DummySettings)
        self.settings = settings
        self.context = context

    def make(self, day: date) -> FactFile:
        now = self.context.clock().isoformat(timespec="seconds")
        return validate(
            FactFile,
            {
                "date": day.isoformat(),
                "category": "dummy",
                "topic": self.settings.topic,
                "english": "Vienna has a dummy fact.",
                "persian": "dummy",
                "research_answer": "dummy",
                "sources": [
                    {"title": "wien.gv.at", "url": "https://www.wien.gv.at/", "resolved": True}
                ],
                "screen_source": "wien.gv.at",
                "verification": {
                    "verdict": "SUPPORTED",
                    "answer": "SUPPORTED",
                    "sources": [],
                    "official_source": False,
                },
                "models": {},
                "token_usage": {},
                "created_at": now,
                "status": "draft",
            },
            "dummy fact",
        )

    def recheck(self, fact: FactFile) -> FactFile:
        return fact


class DummyOverlay:
    name: ClassVar[str] = "dummy"
    interface_version: ClassVar[int] = OVERLAY_TEMPLATE_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = DummySettings

    def __init__(self, settings: BaseModel) -> None:
        self.settings = settings

    @property
    def canvas_size(self) -> tuple[int, int]:
        return (64, 32)

    def render(self, text: OverlayText) -> Image.Image:
        return Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))


class DummyPublisherSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    # ok: publishes; fail: raises with the credential in the message; fail_encoded: raises
    # with it URL-encoded and in base64; leak: returns it in the receipt; bad_receipt:
    # returns an invalid receipt; not_a_receipt: returns a dict; change_file: rewrites the
    # video during the upload.
    mode: Literal[
        "ok",
        "fail",
        "fail_encoded",
        "leak",
        "bad_receipt",
        "not_a_receipt",
        "change_file",
        "delete_file",
        "unreadable_receipt",
        "may_exist",
    ] = "ok"


class DummyPublisher:
    name: ClassVar[str] = "dummy"
    interface_version: ClassVar[int] = PUBLISHER_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = DummyPublisherSettings
    credential_names: ClassVar[tuple[str, ...]] = ("DUMMY_TOKEN",)
    calls: ClassVar[list[str]] = []  # job keys this class published (tests reset it)

    def __init__(self, settings: BaseModel) -> None:
        assert isinstance(settings, DummyPublisherSettings)
        self.mode = settings.mode

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt:
        token = credentials["DUMMY_TOKEN"]
        DummyPublisher.calls.append(f"{job.platform}:{job.profile}:{video.name}")
        if self.mode == "fail":
            raise RuntimeError(f"upload refused for token {token}")
        if self.mode == "may_exist":
            raise UploadMayExistError(f"link lost after the last chunk, token {token}")
        if self.mode == "fail_encoded":
            encoded = base64.b64encode(token.encode()).decode()
            raise RuntimeError(f"GET /upload?access_token={quote(token, safe='')} auth={encoded}")
        if self.mode == "bad_receipt":
            return PublishReceipt.model_construct(remote_id=f"x-{token}" * 0)
        if self.mode == "not_a_receipt":
            return {"id": token}  # type: ignore[return-value]  # a broken plugin, on purpose
        if self.mode == "change_file":
            video.write_bytes(b"changed while uploading")
        if self.mode == "delete_file":
            video.unlink()
        if self.mode == "unreadable_receipt":
            return _UnreadableReceipt(token=token)  # type: ignore[return-value]  # broken on purpose
        remote = f"id-{token}" if self.mode == "leak" else f"id-{len(DummyPublisher.calls)}"
        return PublishReceipt(remote_id=remote, url=f"https://example.invalid/{remote}")


class _UnreadableReceipt(BaseModel):
    """A receipt whose serializer fails with the credential in the message."""

    token: str

    def model_dump(self, **kwargs: object) -> dict[str, object]:
        raise ValueError(f"cannot serialize {self.token}")
