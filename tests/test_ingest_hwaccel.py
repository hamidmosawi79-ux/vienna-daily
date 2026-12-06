"""ingest.hwaccel: choosing hardware decode or the CPU. ffmpeg is faked; no real decode."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import completed

from vienna_daily.ingest import hwaccel
from vienna_daily.ingest.hwaccel import available, choose, decode_command, measure

CLIP = Path("D:/src/clip.MP4")
HWACCELS_OUT = b"Hardware acceleration methods:\ncuda\nvaapi\ndxva2\nqsv\nd3d11va\nopencl\n"


class FakeFfmpeg:
    """`-hwaccels` lists HWACCELS_OUT; a sample decode with method m takes seconds[m] and
    fails if m is in `broken` (or warns about falling back if m is in `falls_back`)."""

    def __init__(
        self,
        seconds: dict[str, float],
        broken: Sequence[str] = (),
        falls_back: Sequence[str] = (),
        listing: bytes = HWACCELS_OUT,
    ) -> None:
        self.seconds, self.broken, self.falls_back, self.listing = (
            seconds,
            broken,
            falls_back,
            listing,
        )
        self.now = 0.0
        self.decoded: list[str] = []

    def clock(self) -> float:
        return self.now

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "-hwaccels" in command:
            return completed(stdout=self.listing)
        method = command[command.index("-hwaccel") + 1] if "-hwaccel" in command else "cpu"
        self.decoded.append(method)
        self.now += self.seconds.get(method, 1.0)
        if method in self.broken:
            return completed(1, stderr=b"Device creation failed: -12.\n")
        if method in self.falls_back:
            return completed(
                0, stderr=b"Failed setup for format d3d11: hwaccel initialisation returned error.\n"
            )
        return completed()


def test_available_keeps_known_methods_in_preference_order() -> None:
    assert available("ffmpeg", FakeFfmpeg({})) == ("d3d11va", "qsv", "cuda")
    assert available("ffmpeg", FakeFfmpeg({}, listing=b"Hardware acceleration methods:\n")) == ()


def test_available_survives_a_broken_ffmpeg() -> None:
    def missing(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError("ffmpeg")

    assert available("ffmpeg", missing) == ()
    assert available("ffmpeg", lambda c, **k: completed(1)) == ()


def test_decode_command() -> None:
    command = decode_command("ffmpeg", CLIP, "qsv")
    assert command.index("-hwaccel") < command.index("-t") < command.index("-i")
    assert command[-3:] == ["-f", "null", "-"] and "0:V:0" in command
    assert "-hwaccel" not in decode_command("ffmpeg", CLIP, None)


def test_auto_picks_the_fastest_working_method(caplog: pytest.LogCaptureFixture) -> None:
    ffmpeg = FakeFfmpeg({"cpu": 6.0, "d3d11va": 2.0, "qsv": 1.5, "cuda": 0.1}, broken=["cuda"])
    with caplog.at_level(logging.INFO, "vienna_daily.ingest.hwaccel"):
        assert choose("auto", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) == "qsv"
    assert ffmpeg.decoded == ["cpu", "d3d11va", "qsv", "cuda"]
    assert "cuda: not usable (Device creation failed: -12.)" in caplog.text
    assert "chose qsv (measured on clip.MP4)" in caplog.text


def test_auto_keeps_the_cpu_if_it_is_fastest() -> None:
    ffmpeg = FakeFfmpeg({"cpu": 1.0, "d3d11va": 2.0, "qsv": 3.0, "cuda": 4.0})
    assert choose("auto", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) is None


def test_a_silent_cpu_fallback_does_not_count_as_hardware() -> None:
    ffmpeg = FakeFfmpeg(
        {"cpu": 6.0, "d3d11va": 0.5, "qsv": 9.0, "cuda": 9.0}, falls_back=["d3d11va"]
    )
    assert choose("auto", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) is None


def test_nothing_works_means_the_cpu(caplog: pytest.LogCaptureFixture) -> None:
    ffmpeg = FakeFfmpeg({}, broken=["cpu", "d3d11va", "qsv", "cuda"])
    assert choose("auto", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) is None
    assert "no sample decode worked on clip.MP4" in caplog.text


def test_none_and_a_named_method_are_not_measured() -> None:
    ffmpeg = FakeFfmpeg({})
    assert choose("none", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) is None
    assert choose("d3d11va", "ffmpeg", CLIP, ffmpeg, ffmpeg.clock) == "d3d11va"
    assert ffmpeg.decoded == []


def test_a_timed_out_sample_is_not_usable() -> None:
    def slow(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    assert measure("ffmpeg", CLIP, "qsv", slow) is None
    assert hwaccel.SAMPLE_TIMEOUT >= 10 * hwaccel.SAMPLE_SECONDS
