"""ingest.hwaccel: choosing hardware decode or the CPU. ffmpeg is faked; no real encode."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import PROBE_HLG_4K, completed

from vienna_daily.ingest import hwaccel
from vienna_daily.ingest.hwaccel import available, choose, measure, sample_command
from vienna_daily.ingest.probe import parse_probe
from vienna_daily.ingest.settings import ProxySettings

CLIP = Path("D:/src/clip.MP4")
INFO = parse_probe(PROBE_HLG_4K).model_copy(update={"fps": 119.88, "rotation": 0})
SETTINGS = ProxySettings(height=540, crf=28, preset="veryfast", audio_bitrate="96k")
HWACCELS_OUT = b"Hardware acceleration methods:\ncuda\nvaapi\ndxva2\nqsv\nd3d11va\nopencl\n"
FALLBACK = b"Failed setup for format d3d11: hwaccel initialisation returned error.\n"


class FakeFfmpeg:
    """`-hwaccels` lists HWACCELS_OUT; a sample with method m takes seconds[m] and fails if m is
    in `broken` (or warns that it fell back if m is in `falls_back`). `stderr` is printed by
    every sample (a harmless warning)."""

    def __init__(
        self,
        seconds: dict[str, float],
        broken: Sequence[str] = (),
        falls_back: Sequence[str] = (),
        listing: bytes = HWACCELS_OUT,
        stderr: bytes = b"",
    ) -> None:
        self.seconds, self.broken, self.falls_back = seconds, broken, falls_back
        self.listing, self.stderr = listing, stderr
        self.now = 0.0
        self.sampled: list[str] = []
        self.warm_ups = 0

    def clock(self) -> float:
        return self.now

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "-hwaccels" in command:
            return completed(stdout=self.listing)
        if "copy" in command:
            self.warm_ups += 1
            return completed()
        method = command[command.index("-hwaccel") + 1] if "-hwaccel" in command else "cpu"
        self.sampled.append(method)
        self.now += self.seconds.get(method, 1.0)
        if method in self.broken:
            return completed(1, stderr=b"Device creation failed: -12.\n")
        if method in self.falls_back:
            return completed(0, stderr=FALLBACK)
        return completed(0, stderr=self.stderr)


def pick(ffmpeg: FakeFfmpeg, setting: str = "auto", info: Any = INFO) -> str | None:
    return choose(setting, "ffmpeg", CLIP, info, SETTINGS, ffmpeg, ffmpeg.clock)


def test_available_keeps_known_methods_in_preference_order() -> None:
    assert available("ffmpeg", FakeFfmpeg({})) == ("d3d11va", "qsv", "cuda")
    assert available("ffmpeg", FakeFfmpeg({}, listing=b"Hardware acceleration methods:\n")) == ()


def test_available_survives_a_broken_ffmpeg() -> None:
    def missing(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError("ffmpeg")

    assert available("ffmpeg", missing) == ()
    assert available("ffmpeg", lambda c, **k: completed(1)) == ()


def test_the_sample_is_the_real_proxy_pipeline(tmp_path: Path) -> None:
    command = sample_command("ffmpeg", CLIP, INFO, SETTINGS, "qsv", tmp_path / "s.mp4")
    assert command[command.index("-v") + 1] == "warning"
    assert command[-3:] == ["-t", str(hwaccel.SAMPLE_SECONDS), str(tmp_path / "s.mp4")]
    assert "libx264" in command and "vpp_qsv" in command[command.index("-vf") + 1]


def test_auto_picks_the_fastest_working_method(caplog: pytest.LogCaptureFixture) -> None:
    ffmpeg = FakeFfmpeg({"cpu": 6.0, "d3d11va": 2.0, "qsv": 1.5, "cuda": 0.1}, broken=["cuda"])
    with caplog.at_level(logging.INFO, "vienna_daily.ingest.hwaccel"):
        assert pick(ffmpeg) == "qsv"
    assert ffmpeg.warm_ups == 1  # the file is read once before any timing
    assert ffmpeg.sampled == ["cpu", "d3d11va", "qsv", "cuda"]
    assert "cuda: not usable (Device creation failed: -12.)" in caplog.text
    assert "chose qsv (measured on clip.MP4)" in caplog.text


def test_auto_keeps_the_cpu_if_it_is_fastest() -> None:
    assert pick(FakeFfmpeg({"cpu": 1.0, "d3d11va": 2.0, "qsv": 3.0, "cuda": 4.0})) is None


def test_a_silent_cpu_fallback_does_not_count_as_hardware() -> None:
    times = {"cpu": 6.0, "d3d11va": 0.5, "qsv": 9.0, "cuda": 9.0}
    assert pick(FakeFfmpeg(times, falls_back=["d3d11va"])) is None


def test_a_harmless_warning_with_error_in_it_is_not_a_fallback() -> None:
    noisy = b"[mov @ 0x1] error_metadata: unknown tag, skipped\n"
    ffmpeg = FakeFfmpeg({"cpu": 6.0, "d3d11va": 2.0, "qsv": 9.0, "cuda": 9.0}, stderr=noisy)
    assert pick(ffmpeg) == "d3d11va"


def test_qsv_is_not_tried_on_a_90_degree_clip() -> None:
    ffmpeg = FakeFfmpeg({"cpu": 6.0, "d3d11va": 2.0, "qsv": 0.5, "cuda": 9.0})
    assert pick(ffmpeg, info=INFO.model_copy(update={"rotation": 90})) == "d3d11va"
    assert "qsv" not in ffmpeg.sampled
    ffmpeg = FakeFfmpeg({"cpu": 6.0, "d3d11va": 2.0, "qsv": 0.5, "cuda": 9.0})
    assert pick(ffmpeg, info=INFO.model_copy(update={"rotation": -180})) == "qsv"  # DJI


def test_nothing_works_means_the_cpu(caplog: pytest.LogCaptureFixture) -> None:
    ffmpeg = FakeFfmpeg({}, broken=["cpu", "d3d11va", "qsv", "cuda"])
    assert pick(ffmpeg) is None
    assert "no sample worked on clip.MP4" in caplog.text


def test_none_and_a_named_method_are_not_measured() -> None:
    ffmpeg = FakeFfmpeg({})
    assert pick(ffmpeg, "none") is None
    assert pick(ffmpeg, "d3d11va") == "d3d11va"
    assert ffmpeg.sampled == [] and ffmpeg.warm_ups == 0


def test_a_failed_warm_up_or_sample_is_survived() -> None:
    def slow(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "-hwaccels" in command:
            return completed(stdout=HWACCELS_OUT)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    assert measure(["ffmpeg"], "qsv", slow) is None
    assert choose("auto", "ffmpeg", CLIP, INFO, SETTINGS, slow) is None
    assert hwaccel.SAMPLE_TIMEOUT >= 10 * hwaccel.SAMPLE_SECONDS


def test_samples_never_read_the_parents_stdin() -> None:
    seen: list[Any] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "-hwaccels" in command:
            return completed(stdout=HWACCELS_OUT)
        seen.append(kwargs.get("stdin"))
        return completed()

    choose("auto", "ffmpeg", CLIP, INFO, SETTINGS, run)
    assert seen and all(stdin is subprocess.DEVNULL for stdin in seen)


def test_the_sample_prefers_a_clip_every_method_can_take() -> None:
    small = INFO.model_copy(update={"width": 1920, "height": 1080, "rotation": -180})
    upright_4k = INFO.model_copy(update={"rotation": 0})
    portrait_4k = INFO.model_copy(update={"rotation": 90})
    a, b, c = Path("a.MP4"), Path("b.MP4"), Path("c.MP4")
    assert hwaccel.demanding({a: small, b: portrait_4k}) == a  # not the 90-degree one
    assert hwaccel.demanding({a: small, b: upright_4k, c: portrait_4k}) == b
    assert hwaccel.demanding({b: portrait_4k}) == b  # nothing else: still measured
