"""Contracts of the clip index (docs/adr/0004).

- MediaInfo: what ffprobe reported about one source file (ingest/probe.py produces it).
- ClipRecord: one row of clips.db, as ClipIndex returns it to later stages.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from vienna_daily.contracts.base import Contract

HDR_TRANSFERS = frozenset({"arib-std-b67", "smpte2084"})  # HLG, PQ

ClipStatus = Literal["ok", "error", "missing"]
ProxyStatus = Literal["", "ok", "failed", "skipped"]


class MediaInfo(Contract):
    CONTRACT: ClassVar[str] = "media_info"
    VERSION: ClassVar[int] = 1

    duration: float = Field(ge=0)  # seconds
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    fps: float | None  # from r_frame_rate
    codec: str
    pix_fmt: str
    bit_depth: int
    color_transfer: str
    color_primaries: str
    rotation: int  # degrees, as reported (0 if none)
    has_audio: bool
    creation_time: str  # as reported by the container ("" if none)

    @property
    def is_10bit(self) -> bool:
        return self.bit_depth >= 10

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in HDR_TRANSFERS

    @property
    def is_4k(self) -> bool:
        return max(self.width, self.height) >= 3840


class ClipRecord(Contract):
    CONTRACT: ClassVar[str] = "clip_record"
    VERSION: ClassVar[int] = 1

    path: str
    name: str
    size: int = Field(ge=0)
    mtime_ns: int
    fingerprint: str
    status: ClipStatus
    indexed_at: str
    error: str = ""
    info: MediaInfo | None = None  # None when status is "error"
    proxy_path: str = ""
    proxy_bytes: int = Field(default=0, ge=0)
    proxy_status: ProxyStatus = ""
    proxy_reason: str = ""  # why it failed or was skipped
