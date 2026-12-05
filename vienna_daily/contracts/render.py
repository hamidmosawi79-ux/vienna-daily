"""Contract of an output profile (docs/adr/0004, config/render.yaml).

A RenderProfile fixes everything about one output file: frame size and duration range, and
the full encoding (H.264 High, yuv420p, constant frame rate, target bitrate capped by
maxrate/bufsize; AAC 48 kHz stereo; MP4 with the index at the front). The codec fields accept
only the one value this code can produce and verify; another value needs a new contract
version and code for it. Size, rate and bitrates are free within sane limits.
"""

from __future__ import annotations

import re
from typing import ClassVar, Literal, Self

from pydantic import Field, field_validator, model_validator

from vienna_daily.contracts.base import Contract

_RATE = re.compile(r"^[1-9][0-9]*[kM]$")  # ffmpeg bitrate, e.g. "12M", "192k"
PROFILE_NAME = r"^[a-z][a-z0-9_]*$"


def rate_bits(value: str) -> int:
    """A bitrate like "12M" or "192k" in bits per second (ffmpeg's decimal units)."""
    return int(value[:-1]) * (1_000_000 if value.endswith("M") else 1_000)


class RenderProfile(Contract):
    CONTRACT: ClassVar[str] = "render_profile"
    VERSION: ClassVar[int] = 1

    name: str = Field(pattern=PROFILE_NAME)
    width: int = Field(ge=16, le=7680, multiple_of=2)  # yuv420p needs even sizes
    height: int = Field(ge=16, le=7680, multiple_of=2)
    min_seconds: float = Field(gt=0)
    max_seconds: float = Field(gt=0)
    # video
    video_codec: Literal["h264"] = "h264"
    video_profile: Literal["high"] = "high"
    pix_fmt: Literal["yuv420p"] = "yuv420p"
    fps: int = Field(ge=1, le=120)  # constant frame rate
    video_bitrate: str
    maxrate: str
    bufsize: str
    # audio
    audio_codec: Literal["aac"] = "aac"
    sample_rate: Literal[44100, 48000] = 48000
    channels: Literal[2] = 2
    audio_bitrate: str
    # container
    container: Literal["mp4"] = "mp4"
    faststart: Literal[True] = True  # moov atom before the media data (streams at once)

    @field_validator("video_bitrate", "maxrate", "bufsize", "audio_bitrate")
    @classmethod
    def _rate(cls, value: str) -> str:
        if not _RATE.match(value):
            raise ValueError(f"must be a bitrate like '12M' or '192k', got {value!r}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds is less than min_seconds")
        if rate_bits(self.maxrate) < rate_bits(self.video_bitrate):
            raise ValueError("maxrate is below video_bitrate")
        if rate_bits(self.bufsize) < rate_bits(self.maxrate):
            raise ValueError("bufsize is below maxrate")
        return self
