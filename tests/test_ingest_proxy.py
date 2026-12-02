"""Tests for vienna_daily.ingest.proxy. ffmpeg and ffprobe are mocked."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import PROBE_1080P, PROBE_HLG_4K, PROBE_NO_AUDIO, completed, proxy_info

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
        "-nostdin",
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
    """Stands in for ffmpeg: writes the output file named last in the command."""

    def __init__(self, result: subprocess.CompletedProcess[bytes] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.result = result or completed()

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((command, kwargs))
        if self.result.returncode == 0:
            Path(command[-1]).write_bytes(b"proxy")
        return self.result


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
        run=ffmpeg,
        ffmpeg="ffmpeg",
    )
    assert made is True
    assert out.read_bytes() == b"proxy"
    assert not (out.parent / "fp.partial.mp4").exists()
    command, kwargs = ffmpeg.calls[0]
    assert command[-1] == str(out.parent / "fp.partial.mp4")
    assert command[command.index("-i") + 1] == str(source_dir / "a.MP4")
    assert kwargs["timeout"] == 4 * 2012.6  # long source: 4 s per second of video


def test_build_proxy_minimum_timeout(tmp_path: Path) -> None:
    ffmpeg = FakeFfmpeg()
    build_proxy(
        tmp_path / "s.mp4",
        SOURCE_NO_AUDIO,
        tmp_path / "out" / "x.mp4",
        SETTINGS,
        [tmp_path / "src"],
        probe=lambda p: proxy_info(SOURCE_NO_AUDIO),
        run=ffmpeg,
        ffmpeg="ffmpeg",
    )
    assert ffmpeg.calls[0][1]["timeout"] == 300.0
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
        run=ffmpeg,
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
        tmp_path / "s.mp4", SOURCE_1080P, out, SETTINGS, [], probe=probe, run=ffmpeg, ffmpeg="f"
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
    ffmpeg = FakeFfmpeg(completed(1, stderr=b"warning\nConversion failed!\n"))
    with pytest.raises(ProxyError, match=r"ffmpeg failed for s\.mp4: Conversion failed!"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            out,
            SETTINGS,
            [],
            probe=_probe_for(None),
            run=ffmpeg,
            ffmpeg="f",
        )
    assert not partial.exists() and not out.exists()
    with pytest.raises(ProxyError, match="no output"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            out,
            SETTINGS,
            [],
            probe=_probe_for(None),
            run=FakeFfmpeg(completed(1)),
            ffmpeg="f",
        )


def test_ffmpeg_timeout(tmp_path: Path) -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        Path(command[-1]).write_bytes(b"half")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    with pytest.raises(ProxyError, match=r"timed out after 8050 s for s\.mp4"):
        build_proxy(
            tmp_path / "s.mp4",
            SOURCE_1080P,
            tmp_path / "x.mp4",
            SETTINGS,
            [],
            probe=_probe_for(None),
            run=run,
            ffmpeg="f",
        )
    assert not (tmp_path / "x.partial.mp4").exists()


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
            run=FakeFfmpeg(),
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
            run=ffmpeg,
            ffmpeg="f",
        )
    assert ffmpeg.calls == []


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupted_ffmpeg_removes_partial(tmp_path: Path, interrupt: type[BaseException]) -> None:
    """Regression (Stage 5 close): a run stopped mid-encode left <fp>.partial.mp4 behind."""

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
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
            run=run,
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

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if where == "start":
            raise FileNotFoundError("ffmpeg vanished")
        return ffmpeg(command, **kwargs)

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
            run=run,
            ffmpeg="f",
        )
    assert not (tmp_path / "work" / "x.partial.mp4").exists()


def test_cleanup_error_never_hides_the_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix: if the partial cannot be deleted (file still locked), Ctrl+C still wins."""

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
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
            run=run,
            ffmpeg="f",
        )
    # The partial survives here; the next run's remove_stale_partials() clears it.
    assert (tmp_path / "x.partial.mp4").exists()


def _raise(error: Exception) -> Callable[..., Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fail
