"""devtools.proxy_benchmark: before/after timings. Encoding, probing and the clock are faked."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from ingest_fakes import PROBE_HLG_4K, proxy_info

from vienna_daily.contracts import MediaInfo
from vienna_daily.devtools import proxy_benchmark as bench
from vienna_daily.ingest.errors import UnsafeOutputError
from vienna_daily.ingest.probe import parse_probe
from vienna_daily.ingest.proxy import Encode
from vienna_daily.ingest.settings import ProxySettings

SETTINGS = ProxySettings(height=540, crf=28, preset="veryfast", audio_bitrate="96k")
SOURCE = parse_probe(PROBE_HLG_4K).model_copy(
    update={"fps": 119.88, "duration": 1500.0, "rotation": -180}  # like the DJI clips
)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


Fakes = tuple[Clock, list[list[str]], Encode, Callable[[Path], MediaInfo]]


def fakes(seconds_per_mode: dict[str, float]) -> Fakes:
    clock = Clock()
    commands: list[list[str]] = []

    def encode(command: list[str], name: str, stall_seconds: float) -> None:
        commands.append(command)
        Path(command[-1]).write_bytes(b"segment")
        clock.now += seconds_per_mode["after" if "fps=30" in ",".join(command) else "before"]

    def probe(path: Path) -> MediaInfo:
        if path.name.endswith(".before.mp4"):
            return proxy_info(SOURCE, duration=120.0, fps=119.88)
        if path.name.endswith(".after.mp4"):
            return proxy_info(SOURCE, duration=120.0)
        return SOURCE

    return clock, commands, encode, probe


def test_before_and_after_are_timed_and_estimated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock, commands, encode, probe = fakes({"before": 300.0, "after": 60.0})
    clips = [tmp_path / "src" / "a.MP4", tmp_path / "src" / "b.MP4"]
    timings = bench.run_benchmark(
        clips, SETTINGS, tmp_path / "bench", 120.0, [tmp_path / "src"], probe,
        project_root=tmp_path / "proj", choose=lambda setting, ffmpeg, sample, info, spec: "qsv",
        encode=encode, clock=clock, ffmpeg="ffmpeg",
    )  # fmt: skip
    assert [(t.clip, t.mode, t.decode) for t in timings] == [
        ("a.MP4", "before", "cpu"),
        ("a.MP4", "after", "qsv"),
        ("b.MP4", "before", "cpu"),
        ("b.MP4", "after", "qsv"),
    ]
    before, after = timings[0], timings[1]
    assert before.realtime == pytest.approx(0.4) and after.realtime == pytest.approx(2.0)
    assert after.full_estimate == pytest.approx(750.0)  # 1500 s of video at 2x
    assert after.fps == 30.0 and before.fps == 119.88
    # Before: CPU, no fps cap. After: the configured spec. Both cut to the first 120 s.
    assert "-hwaccel" not in commands[0] and "fps=30" not in ",".join(commands[0])
    assert commands[1][commands[1].index("-hwaccel") + 1] == "qsv"
    assert commands[0][-3:-1] == ["-t", "120"]
    assert "0.40x realtime" in capsys.readouterr().out
    assert bench.summary(timings) == [
        "full rebuild, before: about 125 min (2.1 h)",
        "full rebuild, after: about 25 min (0.4 h)",
    ]


def test_the_output_folder_must_be_outside_the_sources(tmp_path: Path) -> None:
    _, _, encode, probe = fakes({"before": 1.0, "after": 1.0})
    with pytest.raises(UnsafeOutputError):
        bench.run_benchmark(
            [tmp_path / "src" / "a.MP4"], SETTINGS, tmp_path / "src" / "bench", 10.0,
            [tmp_path / "src"], probe, tmp_path / "proj", encode=encode, ffmpeg="ffmpeg",
        )  # fmt: skip


def test_a_zero_time_gives_no_estimate() -> None:
    timing = bench.Timing("a", "after", "cpu", 0.0, 0.0, 100.0, 30.0)
    assert timing.realtime == 0.0 and timing.full_estimate == 0.0


def test_cli_uses_the_source_folder_and_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[list[str], Path]] = []

    def run(
        clips: list[Path], settings: object, out_dir: Path, *args: object, **kw: object
    ) -> list[bench.Timing]:
        calls.append(([c.name for c in clips], out_dir))
        return [bench.Timing("a.MP4", "after", "cpu", 10.0, 5.0, 100.0, 30.0)]

    source = tmp_path / "src"
    source.mkdir()
    (source / "a.MP4").write_bytes(b"")
    (source / "notes.txt").write_bytes(b"")

    class Settings:
        def __init__(self) -> None:
            self.source, self.extensions, self.sources = source, (".mp4",), (source,)
            self.proxy, self.probe_timeout = SETTINGS, 30.0

    class Config:
        project_root = tmp_path / "proj"

    monkeypatch.setattr(bench, "load_config", lambda: Config())
    monkeypatch.setattr(bench, "load_ingest_settings", lambda: Settings())
    monkeypatch.setattr(bench, "run_benchmark", run)
    assert bench.main(["--seconds", "10"]) == 0
    assert calls == [(["a.MP4"], tmp_path / "proj-bench")]
    assert "full rebuild, after: about 1 min" in capsys.readouterr().out

    def broken(*args: object, **kw: object) -> list[bench.Timing]:
        raise OSError("disk full")

    monkeypatch.setattr(bench, "run_benchmark", broken)
    assert bench.main([]) == 1
    assert "error: disk full" in capsys.readouterr().err


def test_a_90_degree_clip_is_timed_on_the_cpu_when_qsv_was_chosen(tmp_path: Path) -> None:
    clock, commands, encode, probe = fakes({"before": 2.0, "after": 1.0})
    turned = SOURCE.model_copy(update={"rotation": 90})
    timings = bench.run_benchmark(
        [tmp_path / "src" / "a.MP4"], SETTINGS, tmp_path / "bench", 10.0, [tmp_path / "src"],
        lambda p: turned if p.suffix == ".MP4" else probe(p), tmp_path / "proj",
        choose=lambda setting, ffmpeg, sample, info, spec: "qsv",
        encode=encode, clock=clock, ffmpeg="ffmpeg",
    )  # fmt: skip
    assert [t.decode for t in timings] == ["cpu", "cpu"]
    assert "-hwaccel" not in commands[1]
