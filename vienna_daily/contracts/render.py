"""Contract of an output profile (docs/adr/0004, config/render.yaml).

A RenderProfile fixes everything about one output file: frame size and duration range, and
the full encoding (H.264 High, yuv420p, constant frame rate, target bitrate capped by
maxrate/bufsize; AAC 48 kHz stereo; MP4 with the index at the front). The codec fields accept
only the one value this code can produce and verify; another value needs a new contract
version and code for it. Size, rate and bitrates are free within sane limits.

Version 2 (Stage 7): the frame rate is a fraction ("30000/1001": every 4th frame of a 119.88
fps source), the encoders to try in order (Quick Sync first, x264 as the fallback), the safe
zone (px kept free of text on each edge) and when the text shows (TextTiming).
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import ClassVar, Literal, Self

from pydantic import Field, field_validator, model_validator

from vienna_daily.contracts.base import Contract

_RATE = re.compile(r"^[1-9][0-9]*[kM]$")  # ffmpeg bitrate, e.g. "12M", "192k"
FRAME_RATE = r"^[1-9][0-9]*/[1-9][0-9]*$"  # e.g. "30000/1001", "30/1"
Encoder = Literal["h264_qsv", "libx264"]
PROFILE_NAME = r"^[a-z][a-z0-9_]*$"


def rate_bits(value: str) -> int:
    """A bitrate like "12M" or "192k" in bits per second (ffmpeg's decimal units)."""
    return int(value[:-1]) * (1_000_000 if value.endswith("M") else 1_000)


class SafeZone(Contract):
    """Pixels kept free of text on each edge of the output frame (platform UI, title safe)."""

    CONTRACT: ClassVar[str] = "safe_zone"
    VERSION: ClassVar[int] = 1

    top: int = Field(ge=0)
    bottom: int = Field(ge=0)
    left: int = Field(ge=0)
    right: int = Field(ge=0)


class TextTiming(Contract):
    """When the fact text shows: both None = the whole video; otherwise the first
    `head_seconds` and the last `tail_seconds` (either may be 0)."""

    CONTRACT: ClassVar[str] = "text_timing"
    VERSION: ClassVar[int] = 1

    head_seconds: float | None = Field(default=None, ge=0)
    tail_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _both_or_neither(self) -> Self:
        if (self.head_seconds is None) != (self.tail_seconds is None):
            raise ValueError("give both head_seconds and tail_seconds, or neither (whole video)")
        return self

    @property
    def whole(self) -> bool:
        return self.head_seconds is None


class RenderProfile(Contract):
    CONTRACT: ClassVar[str] = "render_profile"
    VERSION: ClassVar[int] = 2

    name: str = Field(pattern=PROFILE_NAME)
    width: int = Field(ge=16, le=7680, multiple_of=2)  # yuv420p needs even sizes
    height: int = Field(ge=16, le=7680, multiple_of=2)
    min_seconds: float = Field(gt=0)
    max_seconds: float = Field(gt=0)
    # video
    video_codec: Literal["h264"] = "h264"
    video_profile: Literal["high"] = "high"
    pix_fmt: Literal["yuv420p"] = "yuv420p"
    fps: str = Field(pattern=FRAME_RATE)  # constant frame rate as a fraction, e.g. "30000/1001"
    encoders: tuple[Encoder, ...] = Field(default=("h264_qsv", "libx264"), min_length=1)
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
    # text
    safe_zone: SafeZone
    text: TextTiming = Field(default_factory=TextTiming)

    @property
    def frame_rate(self) -> Fraction:
        return Fraction(self.fps)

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
        rate = Fraction(self.fps)
        if not 1 <= rate <= 120:
            raise ValueError(f"fps {self.fps} must be between 1 and 120")
        if f"{rate.numerator}/{rate.denominator}" != self.fps:  # ffprobe reports it reduced
            raise ValueError(f"fps {self.fps} must be reduced: {rate.numerator}/{rate.denominator}")
        if len(set(self.encoders)) != len(self.encoders):
            raise ValueError("encoders must not repeat")
        zone = self.safe_zone
        if zone.top + zone.bottom >= self.height or zone.left + zone.right >= self.width:
            raise ValueError("the safe zone leaves no room for text")
        text = self.text
        if not text.whole:
            shown = (text.head_seconds or 0) + (text.tail_seconds or 0)
            if shown <= 0:
                raise ValueError("text would never show: head_seconds + tail_seconds is 0")
            if shown > self.min_seconds:
                raise ValueError("head_seconds + tail_seconds is longer than min_seconds")
        return self
