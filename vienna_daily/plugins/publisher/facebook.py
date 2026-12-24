"""Facebook publisher: one video to a Facebook Page through the official Video API.

- profiles in `reel_profiles` (the 9:16 video): a Reel (video_reels: start, the bytes to
  rupload.facebook.com, finish);
- every other profile (the 16:9 video): a normal Page video (videos: upload_phase start,
  transfer in the chunks Facebook asks for, finish).

Credentials (devtools/meta_auth.py makes them): META_PAGE_TOKEN and FACEBOOK_PAGE_ID.

By default (`published: false`) nobody sees it: a Reel is kept as a draft, a Page video as
unpublished. The lead checks it in Meta Business Suite and publishes it there. The approved
title and description are sent unchanged.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import PUBLISHER_INTERFACE
from vienna_daily.plugins.publisher.meta import (
    Graph,
    MetaError,
    MetaSettings,
    text_id,
    uploaded_bytes,
)
from vienna_daily.plugins.publisher.youtube import Transport, urllib_transport

logger = logging.getLogger(__name__)

GRAPH_VIDEO = "https://graph-video.facebook.com"


class FacebookSettings(MetaSettings):
    published: bool = False  # False: a draft Reel / an unpublished Page video
    reel_profiles: tuple[str, ...] = ("vertical_9x16",)


class FacebookPublisher:
    name: ClassVar[str] = "facebook"
    interface_version: ClassVar[int] = PUBLISHER_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = FacebookSettings
    credential_names: ClassVar[tuple[str, ...]] = ("META_PAGE_TOKEN", "FACEBOOK_PAGE_ID")

    def __init__(
        self,
        settings: BaseModel,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        assert isinstance(settings, FacebookSettings)
        self.settings = settings
        self._send, self._sleep, self._clock = transport, sleep, clock

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt:
        size = video.stat().st_size
        if size <= 0:
            raise MetaError(f"{video.name} is empty")
        graph = Graph(
            self.settings, credentials["META_PAGE_TOKEN"], self._send, self._sleep, self._clock
        )
        page = credentials["FACEBOOK_PAGE_ID"]
        if job.profile in self.settings.reel_profiles:
            return self._reel(graph, page, job, video, size)
        return self._page_video(graph, page, job, video, size)

    def _reel(
        self, graph: Graph, page: str, job: PublishJob, video: Path, size: int
    ) -> PublishReceipt:
        url = graph.url(f"{page}/video_reels")
        opened = graph.post(url, {"upload_phase": "start"}, "opening the Reel upload")
        video_id = text_id(opened, "video_id", "opening the Reel upload")

        def held() -> int:
            return uploaded_bytes(_status(graph, video_id).get("uploading_phase"))

        graph.send_file(str(opened.get("upload_url", "")), video, size, held)
        graph.publish_once(
            url,
            {
                "upload_phase": "finish",
                "video_id": video_id,
                "video_state": "PUBLISHED" if self.settings.published else "DRAFT",
                "title": job.title,
                "description": job.description,
            },
            "finishing the Reel",
        )
        graph.accepted(lambda: self._processed(graph, video_id), None)
        return PublishReceipt(remote_id=video_id, url=f"https://www.facebook.com/reel/{video_id}")

    def _page_video(
        self, graph: Graph, page: str, job: PublishJob, video: Path, size: int
    ) -> PublishReceipt:
        url = graph.url(f"{page}/videos", GRAPH_VIDEO)
        what = "opening the video upload"
        data = graph.post(url, {"upload_phase": "start", "file_size": str(size)}, what)
        session = text_id(data, "upload_session_id", what)
        video_id = text_id(data, "video_id", what)
        start, end = _offsets(data, size, what)
        what = "uploading the video"
        with video.open("rb") as handle:
            while start < end:
                handle.seek(start)
                chunk = handle.read(end - start)
                data = graph.post_chunk(
                    url,
                    {
                        "upload_phase": "transfer",
                        "upload_session_id": session,
                        "start_offset": str(start),
                    },
                    "video_file_chunk",
                    chunk,
                    what,
                )
                before = start
                start, end = _offsets(data, size, what)
                if start <= before:
                    raise MetaError(f"{what}: Facebook took nothing of the chunk at {before}")
        if start != size:
            raise MetaError(f"{what}: Facebook stopped at byte {start} of {size}")
        graph.publish_once(
            url,
            {
                "upload_phase": "finish",
                "upload_session_id": session,
                "title": job.title,
                "description": job.description,
                "published": "true" if self.settings.published else "false",
            },
            "finishing the video",
        )
        graph.accepted(lambda: self._processed(graph, video_id), None)
        return PublishReceipt(remote_id=video_id, url=f"https://www.facebook.com/{video_id}")

    def _processed(self, graph: Graph, video_id: str) -> None:
        """Wait for Facebook's processing. A reported error is a failure (nothing is shown);
        a status that cannot be read or does not end in time is only logged: the platform
        accepted the video, and a second upload would make a second post."""

        def ready() -> bool:
            status = _status(graph, video_id)
            phases = [status.get(p) for p in ("processing_phase", "publishing_phase")]
            failed = [p for p in phases if isinstance(p, dict) and p.get("status") == "error"]
            if status.get("video_status") in ("error", "expired", "upload_failed") or failed:
                raise _RefusedError(f"Facebook could not process the video: {_reason(failed)}")
            return status.get("video_status") == "ready"

        try:
            if not graph.wait(ready):
                logger.warning("Facebook is still processing video %s: check it there", video_id)
        except _RefusedError:
            raise
        except MetaError as exc:
            logger.warning("Facebook took video %s; its status is unknown: %s", video_id, exc)


class _RefusedError(MetaError):
    """Facebook itself says the video failed."""


def _reason(failed: list[Any]) -> str:
    for phase in failed:
        error = phase.get("error") or phase.get("errors")
        if isinstance(error, list) and error:
            error = error[0]
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:200]
    return "no reason given"


def _status(graph: Graph, video_id: str) -> dict[str, Any]:
    status = graph.get(video_id, "status", "asking the video status").get("status")
    return status if isinstance(status, dict) else {}


def _offsets(data: Mapping[str, Any], size: int, what: str) -> tuple[int, int]:
    """The byte range Facebook wants next (start == end: it has everything)."""
    try:
        start, end = int(data["start_offset"]), int(data["end_offset"])
    except (KeyError, TypeError, ValueError):
        raise MetaError(f"{what}: the answer has no byte range") from None
    if not 0 <= start <= end <= size:
        raise MetaError(f"{what}: impossible byte range {start}-{end} of {size}")
    return start, end
