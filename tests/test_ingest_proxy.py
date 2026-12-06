"""Tests for vienna_daily.ingest.proxy. ffmpeg and ffprobe are mocked."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import PROBE_1080P, PROBE_HLG_4K, PROBE_NO_AUDIO, proxy_info

from vienna_daily.contracts import MediaInfo
from vienna_daily.ingest.errors import ProbeError, ProxyError, UnsafeOutputError
from vienna_daily.ingest.probe import parse_probe
from vienna_daily.ingest.proxy import (
    build_proxy,
    is_valid_proxy,
    proxy_command,
    proxy_path,
    remove_stale_partials,
)
from vienna_daily.ingest.settings import ProxySettings

SETTINGS = ProxySettings(height=540, crf=28, preset="veryfast", audio_bitrate="96k")
SOURCE_1080P = parse_probe(PROBE_1080P)
SOURCE_NO_AUDIO = parse_probe(PROBE_NO_AUDIO)


def test_proxy_path(tmp_path: Path) -> None:
    assert proxy_path(tmp_path, "abc123") == tmp_path / "abc123.mp4"


def test_proxy_command_with_audio() -> None:
    command = proxy_command("ffmpeg", Path("in.MP4"), Path("out.mp4"), SETTINGS, has_audio=True)
    assert command == [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-y",
        "-i",
        "in.MP4",
        "-map",
        "0:V:0",
        "-map",
        "0:a:0",
        "-vf",
        "scale=-2:540,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "out.mp4",
    ]


def test_proxy_command_without_audio() -> None:
    command = proxy_command("ffmpeg", Path("in.mp4"), Path("out.mp4"), SETTINGS, has_audio=False)
    assert "-an" in command
    assert "0:a:0" not in command and "aac" not in command
    assert command.index("-i") < command.index("-an") < command.index("out.mp4")


class FakeFfmpeg:
    """Stands in for the encode (ingest.encode.run_encode): writes the output file named last
    in the command, or fails like run_encode does."""

    def __init__(self, error: str = "") -> None:
        self.calls: list[tuple[list[str], str, float]] = []
        self.error = error

    def __call__(self, command: list[str], name: str, stall_seconds: float) -> None:
        self.calls.append((command, name, stall_seconds))
        if self.error:
            Path(command[-1]).write_bytes(b"half")
            raise ProxyError(self.error.format(name=name))
        Path(command[-1]).write_bytes(b"proxy")


def _probe_for(good: MediaInfo | None) -> Callable[[Path], MediaInfo]:
    def probe(path: Path) -> MediaInfo:
        if good is None:
            raise ProbeError("unreadable")
        return good

    return probe


def test_build_proxy_writes_partial_then_renames(tmp_path: Path) -> None:
    source_dir, out = tmp_path / "src", tmp_path / "work" / "proxies" / "fp.mp4"
    ffmpeg = FakeFfmpeg()
    made = build_proxy(
        source_dir / "a.MP4",
        SOURCE_1080P,
        out,
        SETTINGS,
        [source_dir],
        probe=lambda p: proxy_info(SOURCE_1080P) if p.is_file() else _probe_for(None)(p),
        encode=ffmpeg,
        ffmpeg="ffmpeg",
    )
    assert made is True
    assert out.read_bytes() == b"proxy"
    assert not (out.parent / "fp.partial.mp4").exists()
    command, name, stall_seconds = ffmpeg.calls[0]
    assert command[-1] == str(out.parent / "fp.partial.mp4")
    assert command[command.index("-i") + 1] == str(source_dir / "a.MP4")
    assert name == "a.MP4"
    assert stall_seconds == 600.0  # proxy.stall_minutes (10) in seconds; no wall-clock limit


def test_build_proxy_uses_the_configured_stall_time(tmp_path: Path) -> None:
    ffmpeg = FakeFfmpeg()
    build_proxy(
        tmp_path / "s.mp4",
        SOURCE_NO_AUDIO,
        tmp_path / "out" / "x.mp4",
        replace(SETTINGS, stall_minutes=2.5),
        [tmp_path / "src"],
        probe=lambda p: proxy_info(SOURCE_NO_AUDIO),
        encode=ffmpeg,
        ffmpeg="ffmpeg",
    )
    assert ffmpeg.calls[0][2] == 150.0
    assert "-an" in ffmpeg.calls[0][0]


def test_valid_proxy_is_skipped(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"existing")
    ffmpeg = FakeFfmpeg()
    made = build_proxy(
        tmp_path / "s.mp4",
        SOURCE_1080P,
        out,
        SETTINGS,
        [tmp_path / "src"],
        probe=lambda p: proxy_info(SOURCE_1080P),
        encode=ffmpeg,
        ffmpeg="ffmpeg",
    )
    assert made is False
    assert ffmpeg.calls == []
    assert out.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "existing",
    [
        proxy_info(SOURCE_1080P, height=720),  # wrong height
        proxy_info(SOURCE_1080P, duration=100.0),  # truncated
        None,  # unreadable
    ],
)
def test_invalid_existing_proxy_is_rebuilt(tmp_path: Path, existing: MediaInfo | None) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"old")
    calls: list[Path] = []

    def probe(path: Path) -> MediaInfo:
        calls.append(path)
        if len(calls) == 1:  # the existing proxy
            return _probe_for(existing)(path)
        return proxy_info(SOURCE_1080P)  # the new proxy

    ffmpeg = FakeFfmpeg()
    made = build_proxy(
        tmp_path / "s.mp4", SOURCE_1080P, out, SETTINGS, [], probe=probe, encode=ffmpeg, ffmpeg="f"
    )
    assert made is True
    assert out.read_bytes() == b"proxy"


def test_ten_bit_proxy_is_not_valid(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"x")
    hlg = parse_probe(PROBE_HLG_4K)
    ten_bit = proxy_info(hlg).model_copy(update={"bit_depth": 10})
    assert not is_valid_proxy(out, hlg, SETTINGS, lambda p: ten_bit)
    assert not is_valid_proxy(tmp_path / "missing.mp4", hlg, SETTINGS, lambda p: ten_bit)


def test_ffmpeg_failure_removes_partial(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    partial = tmp_path / "x.partial.mp4"
    partial.write_bytes(b"half")
    ffmpeg = FakeFfmpeg("ffmpeg failed for {name}: Conversion failed!")
    with pytest.raises(ProxyError, match=r"ffmpeg failed for s\.mp4: Conversion failed!"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            out,
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=ffmpeg,
            ffmpeg="f",
        )
    assert not partial.exists() and not out.exists()


def test_a_stalled_encode_removes_only_the_partial(tmp_path: Path) -> None:
    (tmp_path / "other.mp4").write_bytes(b"another clip's proxy")
    with pytest.raises(ProxyError, match=r"no progress for 10 min on s\.mp4"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            tmp_path / "x.mp4",
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=FakeFfmpeg("ffmpeg made no progress for 10 min on {name}"),
            ffmpeg="f",
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.mp4"]


def test_bad_new_proxy_is_removed(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    with pytest.raises(ProxyError, match="failed its check and was removed"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            out,
            SETTINGS,
            [],
            probe=lambda p: proxy_info(SOURCE_1080P, height=720),
            encode=FakeFfmpeg(),
            ffmpeg="f",
        )
    assert not out.exists()


def test_proxy_under_a_source_is_refused_before_ffmpeg(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    ffmpeg = FakeFfmpeg()
    with pytest.raises(UnsafeOutputError):
        build_proxy(
            source_dir / "a.mp4",
            SOURCE_1080P,
            source_dir / "proxies" / "x.mp4",
            SETTINGS,
            [source_dir],
            probe=lambda p: proxy_info(SOURCE_1080P),
            encode=ffmpeg,
            ffmpeg="f",
        )
    assert ffmpeg.calls == []


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupted_ffmpeg_removes_partial(tmp_path: Path, interrupt: type[BaseException]) -> None:
    """Regression (Stage 5 close): a run stopped mid-encode left <fp>.partial.mp4 behind."""

    def run(command: list[str], name: str, stall_seconds: float) -> None:
        Path(command[-1]).write_bytes(b"half")  # ffmpeg had written part of the proxy
        raise interrupt()

    with pytest.raises(interrupt):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            tmp_path / "x.mp4",
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=run,
            ffmpeg="f",
        )
    assert not (tmp_path / "x.partial.mp4").exists()
    assert not (tmp_path / "x.mp4").exists()


def test_remove_stale_partials(tmp_path: Path) -> None:
    assert remove_stale_partials(tmp_path / "missing") == []
    (tmp_path / "a.partial.mp4").write_bytes(b"half")
    (tmp_path / "b.mp4").write_bytes(b"good")
    assert remove_stale_partials(tmp_path) == [tmp_path / "a.partial.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.mp4"]


@pytest.mark.parametrize("where", ["mkdir", "start", "rename"])
def test_file_system_error_fails_only_this_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Review fix: an OSError becomes a ProxyError (the CLI records it and goes on)."""
    out = tmp_path / "work" / "x.mp4"
    ffmpeg = FakeFfmpeg()

    def run(command: list[str], name: str, stall_seconds: float) -> None:
        if where == "start":
            raise FileNotFoundError("ffmpeg vanished")
        ffmpeg(command, name, stall_seconds)

    if where == "mkdir":
        monkeypatch.setattr(Path, "mkdir", _raise(PermissionError("no access")))
    if where == "rename":
        monkeypatch.setattr(Path, "replace", _raise(PermissionError("locked")))
    with pytest.raises(ProxyError, match=r"Could not make the proxy for s\.mp4"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            out,
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=run,
            ffmpeg="f",
        )
    assert not (tmp_path / "work" / "x.partial.mp4").exists()


def test_cleanup_error_never_hides_the_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix: if the partial cannot be deleted (file still locked), Ctrl+C still wins."""

    def run(command: list[str], name: str, stall_seconds: float) -> None:
        Path(command[-1]).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "unlink", _raise(PermissionError("sharing violation")))
    with pytest.raises(KeyboardInterrupt):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            tmp_path / "x.mp4",
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=run,
            ffmpeg="f",
        )
    # The partial survives here; the next run's remove_stale_partials() clears it.
    assert (tmp_path / "x.partial.mp4").exists()


def _raise(error: Exception) -> Callable[..., Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fail


def test_fast_sources_are_reduced_to_max_fps_before_scaling() -> None:
    fast = proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, source_fps=119.88)
    assert fast[fast.index("-vf") + 1] == "fps=30,scale=-2:540,format=yuv420p"
    for fps in (29.97, 30.0, 30.4, 25.0):  # at or below max_fps (with margin): kept as is
        kept = proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, source_fps=fps)
        assert kept[kept.index("-vf") + 1] == "scale=-2:540,format=yuv420p"


def test_hwaccel_goes_before_the_input() -> None:
    command = proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 30.0, "qsv")
    assert command[command.index("-hwaccel") + 1] == "qsv"
    assert command.index("-hwaccel") < command.index("-i")
    assert "-hwaccel" not in proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False)


def test_a_proxy_faster_than_max_fps_is_not_valid(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"old 120 fps proxy")
    fast = proxy_info(SOURCE_1080P, fps=119.88)
    assert not is_valid_proxy(out, SOURCE_1080P, SETTINGS, lambda p: fast)
    assert is_valid_proxy(out, SOURCE_1080P, SETTINGS, lambda p: proxy_info(SOURCE_1080P))


def test_a_failed_hardware_encode_is_redone_on_the_cpu(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[list[str]] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        calls.append(command)
        Path(command[-1]).write_bytes(b"half" if "-hwaccel" in command else b"proxy")
        if "-hwaccel" in command:
            raise ProxyError(f"ffmpeg failed for {name}: Failed setup for format d3d11")

    out = tmp_path / "x.mp4"
    made = build_proxy(
        tmp_path / "s.mp4",
        SOURCE_1080P,
        out,
        SETTINGS,
        [],
        probe=lambda p: proxy_info(SOURCE_1080P),
        encode=encode,
        ffmpeg="f",
        hwaccel="d3d11va",
    )
    assert made and out.read_bytes() == b"proxy"
    assert ["-hwaccel" in c for c in calls] == [True, False]
    assert "d3d11va decode failed" in caplog.text and "encoding on the CPU" in caplog.text


def test_a_cpu_failure_is_not_retried(tmp_path: Path) -> None:
    ffmpeg = FakeFfmpeg("ffmpeg failed for {name}: Conversion failed!")
    with pytest.raises(ProxyError, match="Conversion failed"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            tmp_path / "x.mp4",
            SETTINGS,
            [],
            probe=_probe_for(None),
            encode=ffmpeg,
            ffmpeg="f",
        )
    assert len(ffmpeg.calls) == 1
