"""Instagram publisher: one video as a Reel through the official Instagram Graph API.

Local file, no public URL: the documented resumable upload (container with
upload_type=resumable, the bytes to rupload.facebook.com, wait until the container is FINISHED,
then media_publish). Credentials (devtools/meta_auth.py makes them): META_PAGE_TOKEN and
INSTAGRAM_USER_ID, a professional account linked to the Facebook Page.

INSTAGRAM HAS NO PRIVATE OR DRAFT STATE IN ITS API: a published Reel is public at once. The
gates before it are core's: dry_run, real_publish, the approved plan and --confirm PUBLISH.

The caption is the approved title and description, exactly as in caption_<profile>.txt; a text
or file beyond Instagram's limits is refused before any request, never shortened.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from vienna_daily.contracts.publish import PublishJob, PublishReceipt
from vienna_daily.core.credentials import Credentials
from vienna_daily.plugins.protocols import PUBLISHER_INTERFACE, UploadMayExistError
from vienna_daily.plugins.publisher.meta import (
    Graph,
    MetaError,
    MetaSettings,
    text_id,
    uploaded_bytes,
)
from vienna_daily.plugins.publisher.youtube import Transport, urllib_transport

logger = logging.getLogger(__name__)

MAX_CAPTION_CHARS = 2200
MAX_HASHTAGS = 30
MAX_MENTIONS = 20
MAX_BYTES = 300_000_000


class InstagramSettings(MetaSettings):
    pass


def caption(job: PublishJob) -> str:
    """The approved text (caption_<profile>.txt); refused if Instagram would reject it."""
    text = f"{job.title}\n\n{job.description}".strip()
    if len(text) > MAX_CAPTION_CHARS:
        raise MetaError(f"caption has {len(text)} characters; Instagram allows {MAX_CAPTION_CHARS}")
    for sign, limit, what in (("#", MAX_HASHTAGS, "hashtags"), ("@", MAX_MENTIONS, "@ tags")):
        found = len(re.findall(rf"(?<!\w){sign}\w", text))
        if found > limit:
            raise MetaError(f"caption has {found} {what}; Instagram allows {limit}")
    return text


class InstagramPublisher:
    name: ClassVar[str] = "instagram"
    interface_version: ClassVar[int] = PUBLISHER_INTERFACE
    settings_model: ClassVar[type[BaseModel]] = InstagramSettings
    credential_names: ClassVar[tuple[str, ...]] = ("META_PAGE_TOKEN", "INSTAGRAM_USER_ID")

    def __init__(
        self,
        settings: BaseModel,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        assert isinstance(settings, InstagramSettings)
        self.settings = settings
        self._send, self._sleep, self._clock = transport, sleep, clock

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt:
        text = caption(job)
        size = video.stat().st_size
        if not 0 < size <= MAX_BYTES:
            raise MetaError(f"{video.name} has {size} bytes; Instagram allows 1 to {MAX_BYTES}")
        graph = Graph(
            self.settings, credentials["META_PAGE_TOKEN"], self._send, self._sleep, self._clock
        )
        user = credentials["INSTAGRAM_USER_ID"]
        opened = graph.post(
            graph.url(f"{user}/media"),
            {"media_type": "REELS", "upload_type": "resumable", "caption": text},
            "opening the upload",
        )
        container = text_id(opened, "id", "opening the upload")

        def held() -> int:
            data = graph.get(container, "video_status", "asking the upload status")
            status = data.get("video_status")
            return uploaded_bytes(status.get("uploading_phase") if isinstance(status, dict) else 0)

        graph.send_file(str(opened.get("uri", "")), video, size, held)

        def ready() -> bool:
            data = graph.get(container, "status_code,status", "asking the processing status")
            code = data.get("status_code")
            if code in ("ERROR", "EXPIRED"):
                raise MetaError(f"Instagram refused the video: {code} {data.get('status', '')}")
            return code == "FINISHED"

        if not graph.wait(ready):
            raise MetaError(
                f"Instagram did not finish processing within {self.settings.wait_minutes:g} "
                "minutes; nothing was published"
            )
        done = graph.publish_once(
            graph.url(f"{user}/media_publish"), {"creation_id": container}, "publishing the Reel"
        )
        try:
            media = text_id(done, "id", "publishing the Reel")
        except MetaError as exc:
            raise UploadMayExistError(f"{exc}; check Instagram before publishing again") from None
        if done.get("config_issue"):
            logger.warning("Instagram published, but reports: %s", done["config_issue"])
        return PublishReceipt(
            remote_id=media, url=graph.accepted(lambda: self._permalink(graph, media), "")
        )

    @staticmethod
    def _permalink(graph: Graph, media: str) -> str:
        """The Reel's address; "" when it cannot be read (the Reel is published already)."""
        try:
            url = graph.get(media, "permalink", "reading the address").get("permalink")
        except MetaError as exc:
            logger.warning("The Reel is published; its address is unknown: %s", exc)
            return ""
        return url if isinstance(url, str) else ""
