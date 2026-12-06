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
    proxy_problem,
    proxy_rate,
    proxy_width,
    qsv_supports,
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
    def vf(fps: float) -> str:
        command = proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, fps)
        return command[command.index("-vf") + 1]

    # Whole-number steps, so frames are dropped evenly and none is repeated.
    assert vf(119.88) == "fps=30000/1001,scale=-2:540,format=yuv420p"
    assert vf(59.94) == "fps=30000/1001,scale=-2:540,format=yuv420p"
    assert vf(50.0) == "fps=25/1,scale=-2:540,format=yuv420p"
    assert vf(120.0) == "fps=30/1,scale=-2:540,format=yuv420p"
    for fps in (29.97, 30.0, 30.4, 25.0):  # at or below max_fps (with margin): kept as is
        assert vf(fps) == "scale=-2:540,format=yuv420p"
    assert proxy_rate(None, 30.0) is None and proxy_rate(0.0, 30.0) is None


def test_hwaccel_goes_before_the_input() -> None:
    command = proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 30.0, "d3d11va")
    assert command[command.index("-hwaccel") + 1] == "d3d11va"
    assert command.index("-hwaccel") < command.index("-i")
    assert "-hwaccel_output_format" not in command  # frames come back for the CPU filters
    assert "-hwaccel" not in proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False)


def test_qsv_keeps_the_frames_on_the_gpu() -> None:
    command = proxy_command(
        "f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 119.88, "qsv", (3840, 2160)
    )
    assert command[command.index("-hwaccel_output_format") + 1] == "qsv"
    assert command[command.index("-vf") + 1] == (
        "fps=30000/1001,vpp_qsv=w=960:h=540:format=nv12,hwdownload,format=nv12,format=yuv420p"
    )
    assert proxy_width((1080, 1920), 540) == 304  # portrait: even width, aspect kept
    with pytest.raises(ValueError, match="source size"):
        proxy_command("f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 30.0, "qsv")


def test_a_proxy_faster_than_max_fps_is_not_valid(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"old 60 fps proxy")
    fast = proxy_info(SOURCE_1080P, fps=59.94)
    assert proxy_problem(out, SOURCE_1080P, SETTINGS, lambda p: fast) == (
        "59.94 fps, more than proxy.max_fps 30"
    )
    assert is_valid_proxy(out, SOURCE_1080P, SETTINGS, lambda p: proxy_info(SOURCE_1080P))
    # A source at or below max_fps is not filtered, so its proxy's rate is not checked.
    slow = SOURCE_NO_AUDIO.model_copy(update={"fps": 29.97})
    assert is_valid_proxy(out, slow, SETTINGS, lambda p: proxy_info(slow, fps=31.0))


def test_why_a_proxy_does_not_match(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"x")
    good = proxy_info(SOURCE_1080P)

    def problem(info: MediaInfo) -> str | None:
        return proxy_problem(out, SOURCE_1080P, SETTINGS, lambda p: info)

    assert problem(good) is None
    assert problem(good.model_copy(update={"height": 720})) == "height 720, not 540"
    assert problem(good.model_copy(update={"bit_depth": 10})) == "10-bit, not 8-bit"
    assert problem(good.model_copy(update={"duration": 10.0})) == (
        "duration 10.0 s, source 2012.6 s"
    )
    assert proxy_problem(out, SOURCE_1080P, SETTINGS, _probe_for(None)) == (
        "unreadable (unreadable)"
    )


def test_an_outdated_proxy_is_rebuilt_and_says_why(tmp_path: Path) -> None:
    out = tmp_path / "x.mp4"
    out.write_bytes(b"old 60 fps proxy")
    notes: list[str] = []
    probes = iter([proxy_info(SOURCE_1080P, fps=59.94), proxy_info(SOURCE_1080P)])

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        Path(command[-1]).write_bytes(b"new proxy")

    made = build_proxy(
        tmp_path / "s.mp4", SOURCE_1080P, out, SETTINGS, [],
        probe=lambda p: next(probes), encode=encode, ffmpeg="f", notify=notes.append,
    )  # fmt: skip
    assert made and out.read_bytes() == b"new proxy"
    assert notes == ["s.mp4: rebuilding the proxy (59.94 fps, more than proxy.max_fps 30)"]


def test_a_failed_hardware_encode_is_redone_on_the_cpu(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[list[str]] = []
    notes: list[str] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        calls.append(command)
        Path(command[-1]).write_bytes(b"half" if "-hwaccel" in command else b"proxy")
        if "-hwaccel" in command:
            raise ProxyError(f"ffmpeg failed for {name}: Failed setup for format d3d11")

    out = tmp_path / "x.mp4"
    made = build_proxy(
        tmp_path / "s.mp4", SOURCE_1080P, out, SETTINGS, [],
        probe=lambda p: proxy_info(SOURCE_1080P), encode=encode, ffmpeg="f",
        hwaccel="d3d11va", notify=notes.append,
    )  # fmt: skip
    assert made and out.read_bytes() == b"proxy"
    assert ["-hwaccel" in c for c in calls] == [True, False]
    assert "d3d11va failed" in caplog.text and "encoding on the CPU" in caplog.text
    assert len(notes) == 1 and notes[0].startswith("s.mp4: d3d11va failed")


def test_a_hardware_proxy_that_fails_its_check_is_redone_on_the_cpu(tmp_path: Path) -> None:
    probes = iter([proxy_info(SOURCE_1080P, height=720), proxy_info(SOURCE_1080P)])
    calls: list[list[str]] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        calls.append(command)
        Path(command[-1]).write_bytes(b"proxy")

    assert build_proxy(
        tmp_path / "s.mp4", SOURCE_1080P, tmp_path / "x.mp4", SETTINGS, [],
        probe=lambda p: next(probes), encode=encode, ffmpeg="f", hwaccel="qsv",
    )  # fmt: skip
    assert ["-hwaccel" in c for c in calls] == [True, False]


def test_when_the_cpu_retry_also_fails_nothing_is_left(tmp_path: Path) -> None:
    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        Path(command[-1]).write_bytes(b"half")
        raise ProxyError(f"ffmpeg made no progress for 10 min on {name}")

    with pytest.raises(ProxyError, match="no progress"):
        build_proxy(
            tmp_path / "s.mp4", SOURCE_1080P, tmp_path / "x.mp4", SETTINGS, [],
            probe=lambda p: proxy_info(SOURCE_1080P), encode=encode, ffmpeg="f",
            hwaccel="d3d11va",
        )  # fmt: skip
    assert list(tmp_path.iterdir()) == []


def test_a_rotated_clip_is_not_sent_to_the_qsv_gpu_path(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    rotated = SOURCE_1080P.model_copy(update={"rotation": 90})

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        calls.append(command)
        Path(command[-1]).write_bytes(b"proxy")

    build_proxy(
        tmp_path / "s.mp4", rotated, tmp_path / "x.mp4", SETTINGS, [],
        probe=lambda p: proxy_info(rotated), encode=encode, ffmpeg="f", hwaccel="qsv",
    )  # fmt: skip
    assert "-hwaccel" not in calls[0]


def test_a_180_degree_clip_is_turned_on_the_gpu_and_its_tag_cleared() -> None:
    command = proxy_command(
        "f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 119.88, "qsv", (3840, 2160), -180
    )
    assert command[command.index("-display_rotation") + 1] == "0"
    assert command.index("-display_rotation") < command.index("-i")
    assert "vpp_qsv=w=960:h=540:format=nv12:transpose=reversal" in command[command.index("-vf") + 1]
    upright = proxy_command(
        "f", Path("in.mp4"), Path("o.mp4"), SETTINGS, False, 119.88, "qsv", (3840, 2160)
    )
    assert "-display_rotation" not in upright and "transpose" not in ",".join(upright)
    with pytest.raises(ValueError, match="90-degree"):
        proxy_command("f", Path("i"), Path("o"), SETTINGS, False, 30.0, "qsv", (1, 1), 90)
    assert qsv_supports(0) and qsv_supports(180) and qsv_supports(-180)
    assert not qsv_supports(90) and not qsv_supports(-90) and not qsv_supports(270)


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


def test_the_decoder_used_is_reported(tmp_path: Path) -> None:
    used: list[tuple[str, str | None]] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        Path(command[-1]).write_bytes(b"proxy")
        if "-hwaccel" in command and "d3d11va" in command:
            raise ProxyError("ffmpeg failed for s.mp4: boom")

    def make(info: MediaInfo, method: str | None, name: str) -> None:
        build_proxy(
            tmp_path / "s.mp4", info, tmp_path / name, SETTINGS, [],
            probe=lambda p: proxy_info(info), encode=encode, ffmpeg="f", hwaccel=method,
            decoded=lambda d, why: used.append((d, why)),
        )  # fmt: skip

    make(SOURCE_1080P, "qsv", "a.mp4")
    make(SOURCE_1080P, None, "b.mp4")
    make(SOURCE_1080P, "d3d11va", "c.mp4")
    make(SOURCE_1080P.model_copy(update={"rotation": 90}), "qsv", "d.mp4")
    assert used == [
        ("qsv", None),
        ("cpu", None),
        ("cpu", "d3d11va failed: ffmpeg failed for s.mp4: boom"),
        ("cpu", "qsv does not handle a 90-degree rotation"),
    ]


def test_a_failed_cpu_retry_still_reports_why_the_cpu_was_tried(tmp_path: Path) -> None:
    used: list[tuple[str, str | None]] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        raise ProxyError("ffmpeg failed for s.mp4: broken")

    with pytest.raises(ProxyError):
        build_proxy(
            tmp_path / "s.mp4", SOURCE_1080P, tmp_path / "x.mp4", SETTINGS, [],
            probe=lambda p: proxy_info(SOURCE_1080P), encode=encode, ffmpeg="f",
            hwaccel="d3d11va", decoded=lambda d, why: used.append((d, why)),
        )  # fmt: skip
    assert used == [("cpu", "d3d11va failed: ffmpeg failed for s.mp4: broken")]
