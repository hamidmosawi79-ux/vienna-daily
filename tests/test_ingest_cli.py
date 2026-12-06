"""Tests for the ingest CLI (python -m vienna_daily.ingest). ffmpeg/ffprobe are mocked."""

from __future__ import annotations

import os
import runpy
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from ingest_fakes import fake_probe, make_settings, write_sources

from vienna_daily.contracts import MediaInfo
from vienna_daily.core.config import Config
from vienna_daily.core.run_manifest import read_manifest
from vienna_daily.ingest import cli
from vienna_daily.ingest import hwaccel as hwaccel_module
from vienna_daily.ingest.errors import IngestError, ProbeError
from vienna_daily.ingest.index import ClipIndex
from vienna_daily.ingest.settings import IngestSettings


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """CLI wired to a temp project and a temp read-only source folder."""
    source = tmp_path / "footage"
    files = write_sources(source)
    config = Config(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "data" / "work",
        store_dir=tmp_path / "data" / "store",
        output_dir=tmp_path / "data" / "output",
        timezone="Europe/Vienna",
    )
    state: dict[str, Any] = {
        "settings": make_settings(source),
        "files": files,
        "source": source,
        "probe_calls": [],
        "proxy_calls": [],
    }
    probe = fake_probe(state["probe_calls"])

    def probe_file(path: Path, timeout: float) -> MediaInfo:
        return probe(path)

    def build_proxy(
        source_file: Path,
        info: MediaInfo,
        output: Path,
        settings: Any,
        sources: Sequence[Path],
        probe: Any,
        hwaccel: str | None = None,
        notify: Any = None,
        decoded: Any = None,
    ) -> bool:
        state["proxy_calls"].append(source_file)
        if notify is not None and source_file.name == "a_1080p.MP4":
            notify("a_1080p.MP4: rebuilding the proxy (59.94 fps, more than proxy.max_fps 30)")
        state["hwaccel"] = hwaccel
        if output.exists():
            return False
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"p" * 2048)
        if decoded is not None:  # the .mov "fails" on the hardware and is redone on the CPU
            if hwaccel is not None and source_file.suffix == ".mov":
                decoded("cpu", f"{hwaccel} failed: boom")
            else:
                decoded(hwaccel or "cpu", None)
        return True

    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "setup_logging", lambda path: None)
    monkeypatch.setattr(cli, "load_ingest_settings", lambda: state["settings"])
    monkeypatch.setattr(cli, "probe_file", probe_file)
    monkeypatch.setattr(cli, "build_proxy", build_proxy)
    monkeypatch.setattr(cli, "tool_version", lambda name: f"{name} 9.1-test")
    monkeypatch.setattr(cli, "find_tool", lambda name: name)
    monkeypatch.setattr(
        hwaccel_module, "choose", lambda setting, ffmpeg, sample, info, settings, report: "d3d11va"
    )
    return state


def test_scan_with_proxies(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in project["files"]}
    assert cli.main(["--scan", "--proxies"]) == 1  # the corrupt file is an error
    out = capsys.readouterr().out
    assert "indexed  a_1080p.MP4" in out
    assert "ERROR    d_corrupt.mp4: ffprobe failed: Invalid data" in out
    assert out.count("proxy    ") == 3
    assert "Proxies total: 0.0 MiB" in out
    assert "Source check: 4 files unchanged (size + mtime before and after)" in out
    assert "notes.txt" not in out
    assert [p.name for p in project["proxy_calls"]] == [
        "a_1080p.MP4",
        "b_hlg4k.mov",
        "c_noaudio.mp4",
    ]
    proxies = sorted((tmp_path / "data" / "work" / "proxies").iterdir())
    assert len(proxies) == 3
    # The source folder holds exactly what it held before: nothing written there.
    assert sorted(p.name for p in project["source"].iterdir()) == sorted(
        [*(p.name for p in project["files"]), "notes.txt"]
    )
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in project["files"]} == before
    conn = sqlite3.connect(tmp_path / "data" / "work" / "clips.db")
    rows = conn.execute("SELECT name, proxy_bytes FROM clips ORDER BY name").fetchall()
    conn.close()
    assert rows == [
        ("a_1080p.MP4", 2048),
        ("b_hlg4k.mov", 2048),
        ("c_noaudio.mp4", 2048),
        ("d_corrupt.mp4", 0),
    ]


def test_second_scan_skips_and_list(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    project["files"][3].unlink()  # no corrupt file this time: exit code 0
    project["files"] = project["files"][:3]
    assert cli.main(["--scan", "--proxies"]) == 0
    capsys.readouterr()
    assert cli.main(["--scan", "--proxies"]) == 0
    out = capsys.readouterr().out
    assert out.count("(unchanged)") == 3
    assert out.count("(present, valid)") == 3
    assert cli.main(["--list"]) == 0
    table = capsys.readouterr().out
    assert "a_1080p.MP4" in table and "1920x1080" in table and "59.940" in table
    assert "3840x2160" in table


def test_scan_without_proxies(project: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["--scan"])
    assert project["proxy_calls"] == []
    assert "Proxies total" not in capsys.readouterr().out


def test_source_change_during_scan_is_loud(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probe = fake_probe()

    def changing_probe(path: Path, timeout: float) -> MediaInfo:
        if path.name == "b_hlg4k.mov":
            with path.open("ab") as handle:  # (test only) simulate something writing to it
                handle.write(b"!")
        return probe(path)

    monkeypatch.setattr(cli, "probe_file", changing_probe)
    assert cli.main(["--scan"]) == 2
    err = capsys.readouterr().err
    assert "SOURCE FILES CHANGED DURING THE SCAN" in err
    assert "b_hlg4k.mov" in err
    (path,) = (project["source"].parent / "data" / "work" / "runs").glob("ingest_*.json")
    run = read_manifest(path)
    assert run.status == "failed" and run.exit_code == 2  # what main() returned
    assert run.error is not None and run.error.startswith("SourceChangedError")


def test_source_check_runs_even_if_the_scan_fails(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken_scan(*args: Any, **kwargs: Any) -> Any:
        with project["files"][0].open("ab") as handle:
            handle.write(b"!")
        raise IngestError("boom")

    monkeypatch.setattr(cli, "scan", broken_scan)
    assert cli.main(["--scan"]) == 2  # the source change wins over the scan error
    assert "SOURCE FILES CHANGED" in capsys.readouterr().err


def test_outputs_inside_a_source_are_refused(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The project's data folder itself is a configured source: nothing may be written.
    project["settings"] = make_settings(tmp_path / "data")
    (tmp_path / "data").mkdir()
    for argv in (["--scan"], ["--list"]):
        assert cli.main(argv) == 1
        assert "UnsafeOutputError" in capsys.readouterr().err
    # Refused before anything was created there (no work folder, no database, no logs).
    assert not (tmp_path / "data" / "work").exists()
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == []


def test_proxy_error_is_reported(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(*args: Any, **kwargs: Any) -> bool:
        raise IngestError("ffmpeg failed")

    monkeypatch.setattr(cli, "build_proxy", failing)
    assert cli.main(["--scan", "--proxies"]) == 1
    assert capsys.readouterr().out.count("ERROR    proxy") == 3


def test_missing_source_folder(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings: IngestSettings = make_settings(tmp_path / "nowhere")
    project["settings"] = settings
    assert cli.main(["--scan"]) == 1
    err = capsys.readouterr().err
    assert "Source folder not found" in err
    assert "set 'source' in config/ingest.yaml" in err


@pytest.mark.parametrize("argv", [[], ["--proxies"], ["--list", "--proxies"], ["--scan", "--list"]])
def test_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(argv)
    assert caught.value.code == 2


def test_module_entry_point(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["vienna_daily.ingest", "--list"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("vienna_daily.ingest", run_name="__main__")
    assert caught.value.code == 0
    assert "name" in capsys.readouterr().out


def _proxy_rows(tmp_path: Path) -> dict[str, tuple[str, str]]:
    with sqlite3.connect(tmp_path / "data" / "work" / "clips.db") as conn:
        rows = conn.execute("SELECT name, proxy_status, proxy_reason FROM clips").fetchall()
    return {name: (status, reason) for name, status, reason in rows}


def test_proxy_status_is_stored_and_summarised(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--scan", "--proxies"]) == 1  # the corrupt file could not be probed
    out = capsys.readouterr().out
    assert "Proxies: 3 ok, 0 failed, 1 skipped" in out
    assert "skipped  proxy d_corrupt.mp4: not indexed: ffprobe failed" in out
    assert "  skipped d_corrupt.mp4: not indexed: ffprobe failed" in out  # summary
    rows = _proxy_rows(tmp_path)
    assert rows["a_1080p.MP4"] == ("ok", "")
    assert rows["d_corrupt.mp4"][0] == "skipped"
    assert rows["d_corrupt.mp4"][1].startswith("not indexed: ffprobe failed")


def test_allow_partial_exits_zero(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    assert "--allow-partial: 1 failure(s) allowed, exit code 0" in capsys.readouterr().out


def test_failed_proxy_is_recorded_with_its_reason(
    project: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing(source_file: Path, *args: Any, **kwargs: Any) -> bool:
        raise IngestError(f"ffmpeg failed for {source_file.name}: Conversion failed!")

    monkeypatch.setattr(cli, "build_proxy", failing)
    assert cli.main(["--scan", "--proxies"]) == 1
    out = capsys.readouterr().out
    assert "Proxies: 0 ok, 3 failed, 1 skipped" in out
    assert "  failed  b_hlg4k.mov: ffmpeg failed for b_hlg4k.mov: Conversion failed!" in out
    assert _proxy_rows(tmp_path)["b_hlg4k.mov"] == (
        "failed",
        "ffmpeg failed for b_hlg4k.mov: Conversion failed!",
    )
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0


def test_interrupted_run_records_failure_and_still_checks_sources(
    project: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression (Stage 5 close): a run stopped mid-encode left no trace in clips.db."""

    def interrupted(source_file: Path, *args: Any, **kwargs: Any) -> bool:
        if source_file.name == "b_hlg4k.mov":
            raise KeyboardInterrupt
        output = args[1]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"p")
        return True

    monkeypatch.setattr(cli, "build_proxy", interrupted)
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 130  # never allowed
    captured = capsys.readouterr()
    assert "the clip in progress is recorded in clips.db" in captured.err
    assert "Source check: 4 files unchanged" in captured.out
    rows = _proxy_rows(tmp_path)
    assert rows["a_1080p.MP4"] == ("ok", "")
    assert rows["b_hlg4k.mov"] == ("failed", "interrupted before the proxy was finished")
    assert rows["c_noaudio.mp4"] == ("", "")  # not reached


def test_stale_partial_proxies_are_removed(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proxies = tmp_path / "data" / "work" / "proxies"
    proxies.mkdir(parents=True)
    (proxies / "old.partial.mp4").write_bytes(b"half")
    cli.main(["--scan", "--proxies"])
    assert "removed  old.partial.mp4 (half-written proxy left by an earlier run)" in (
        capsys.readouterr().out
    )
    assert not (proxies / "old.partial.mp4").exists()


def test_allow_partial_needs_scan() -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--list", "--allow-partial"])
    assert caught.value.code == 2


def test_system_exit_during_a_proxy_is_recorded(
    project: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stopped(*args: Any, **kwargs: Any) -> bool:
        raise SystemExit(3)

    monkeypatch.setattr(cli, "build_proxy", stopped)
    with pytest.raises(SystemExit):
        cli.main(["--scan", "--proxies"])
    assert _proxy_rows(tmp_path)["a_1080p.MP4"] == (
        "failed",
        "interrupted before the proxy was finished",
    )


def test_file_system_error_is_recorded_and_the_run_goes_on(
    project: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing(*args: Any, **kwargs: Any) -> bool:
        raise PermissionError("disk full")

    monkeypatch.setattr(cli, "build_proxy", failing)
    assert cli.main(["--scan", "--proxies"]) == 1
    assert "Proxies: 0 ok, 3 failed, 1 skipped" in capsys.readouterr().out
    assert _proxy_rows(tmp_path)["a_1080p.MP4"] == ("failed", "disk full")


def test_unconfirmed_proxy_file_is_rebuilt(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review fix: a proxy file is reused only if clips.db confirms it for this exact source."""
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    first = project["files"][0]
    os.utime(first, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns + 5_000_000_000))
    capsys.readouterr()
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert "proxy    a_1080p.MP4: 0.0 MiB (made in" in out  # rebuilt, not "present, valid"
    assert out.count("(present, valid)") == 2


def test_deleted_clip_is_marked_missing_and_pruned_only_on_request(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--scan"])
    project["files"][3].unlink()
    capsys.readouterr()
    assert cli.main(["--scan", "--allow-partial"]) == 0  # the fixture has one corrupt clip
    out = capsys.readouterr().out
    assert "missing  d_corrupt.mp4 (no longer in the source; row kept)" in out
    assert "d_corrupt.mp4" in _proxy_rows(tmp_path)
    assert cli.main(["--scan", "--prune"]) == 0
    assert "pruned   d_corrupt.mp4 (missing row deleted: --prune)" in capsys.readouterr().out
    assert "d_corrupt.mp4" not in _proxy_rows(tmp_path)


def test_empty_source_folder_aborts_and_changes_nothing(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--scan"]) == 1  # the corrupt file
    before = _proxy_rows(tmp_path)
    db = tmp_path / "data" / "work" / "clips.db"
    stamp = db.stat().st_mtime_ns
    for path in project["files"]:
        path.unlink()  # folder still there, but empty (e.g. card not inserted)
    capsys.readouterr()
    for argv in (["--scan"], ["--scan", "--prune"]):
        assert cli.main(argv) == 1
        err = capsys.readouterr().err
        assert "No .mov/.mp4 files in" in err and "nothing was changed" in err
    assert _proxy_rows(tmp_path) == before
    assert db.stat().st_mtime_ns == stamp


def test_missing_source_folder_changes_nothing(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--scan"])
    before = _proxy_rows(tmp_path)
    project["settings"] = make_settings(tmp_path / "unplugged")
    assert cli.main(["--scan", "--prune"]) == 1
    assert "Source folder not found" in capsys.readouterr().err
    assert _proxy_rows(tmp_path) == before


def test_prune_needs_scan() -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--list", "--prune"])
    assert caught.value.code == 2


def test_every_run_prints_the_code_version(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--list"])
    assert "Code: unknown (not a git checkout)" in capsys.readouterr().out


def test_ingest_does_not_create_the_raw_folder(project: dict[str, Any], tmp_path: Path) -> None:
    """Review fix: ingest makes only its own folders (not settings.yaml's raw_dir)."""
    cli.main(["--list"])
    assert (tmp_path / "data" / "work").is_dir()
    assert not (tmp_path / "raw").exists()


# ------------------------------------------------------------------ run manifest (item 7)


def _manifests(tmp_path: Path) -> list[Path]:
    """Oldest first (two runs can start in the same second, so not by name)."""
    found = (tmp_path / "data" / "work" / "runs").glob("ingest_*.json")
    return sorted(found, key=lambda path: read_manifest(path).started_at)


def test_a_scan_writes_a_run_manifest(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--scan", "--proxies"]) == 1  # the corrupt file
    (path,) = _manifests(tmp_path)
    assert f"Run manifest: {path}" in capsys.readouterr().out
    run = read_manifest(path)
    assert run.stage == "ingest" and run.command == ("vienna_daily.ingest", "--scan", "--proxies")
    assert run.status == "partial" and run.exit_code == 1 and run.finished_at
    assert run.code == "unknown (not a git checkout)"
    assert run.tools == {"ffprobe": "ffprobe 9.1-test", "ffmpeg": "ffmpeg 9.1-test"}
    assert run.databases == {"clips.db": 1}
    sources = [ref for ref in run.inputs if ref.role == "source"]
    assert sorted(Path(ref.path).name for ref in sources) == sorted(
        p.name for p in project["files"]
    )
    assert all(ref.sha256 is None and ref.fingerprint for ref in sources)  # footage not hashed
    (db,) = [ref for ref in run.outputs if ref.role == "clips_db"]
    assert Path(db.path) == tmp_path / "data" / "work" / "clips.db" and db.sha256
    assert len([ref for ref in run.outputs if ref.role == "proxy"]) == 3
    assert run.summary["indexed"] == 3 and run.summary["errors"] == 1
    assert run.summary["proxies_ok"] == 3 and run.summary["failures"] == 1
    assert not list((tmp_path / "data" / "work" / "runs").glob("*.incomplete"))


def test_a_repeated_scan_is_idempotent_and_gets_its_own_manifest(
    project: dict[str, Any], tmp_path: Path
) -> None:
    project["files"][3].unlink()
    project["files"] = project["files"][:3]
    assert cli.main(["--scan", "--proxies"]) == 0
    assert cli.main(["--scan", "--proxies"]) == 0
    first, second = (read_manifest(path) for path in _manifests(tmp_path))
    assert first.run_id != second.run_id
    assert first.status == second.status == "ok"
    assert second.summary["indexed"] == 0 and second.summary["skipped_unchanged"] == 3
    assert first.outputs == second.outputs  # nothing rebuilt: same clips.db, same proxies
    assert first.tools == {"ffprobe": "ffprobe 9.1-test", "ffmpeg": "ffmpeg 9.1-test"}


def test_allowed_failures_are_recorded_as_partial(project: dict[str, Any], tmp_path: Path) -> None:
    assert cli.main(["--scan", "--allow-partial"]) == 0
    run = read_manifest(_manifests(tmp_path)[0])
    assert run.status == "partial" and run.exit_code == 0
    assert run.tools == {"ffprobe": "ffprobe 9.1-test"}  # no proxies: no ffmpeg


def test_an_interrupted_scan_is_recorded_and_resumes(
    project: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def interrupted(source_file: Path, *args: Any, **kwargs: Any) -> bool:
        calls.append(source_file.name)
        if source_file.name == "b_hlg4k.mov":
            raise KeyboardInterrupt
        output = args[1]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"p")
        return True

    monkeypatch.setattr(cli, "build_proxy", interrupted)
    assert cli.main(["--scan", "--proxies"]) == 130
    run = read_manifest(_manifests(tmp_path)[0])
    assert run.status == "interrupted" and run.exit_code == 130
    assert "KeyboardInterrupt" not in (run.error or "")
    # Resume: the next run makes only what is missing (a_1080p's proxy stays confirmed).
    calls.clear()

    def resumed(source_file: Path, *args: Any, **kwargs: Any) -> bool:
        calls.append(source_file.name)
        made = not args[1].exists()
        args[1].write_bytes(b"p")
        return made

    monkeypatch.setattr(cli, "build_proxy", resumed)
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    assert calls == ["a_1080p.MP4", "b_hlg4k.mov", "c_noaudio.mp4"]
    second = read_manifest(_manifests(tmp_path)[1])
    assert second.status == "partial" and second.summary["proxies_ok"] == 3
    assert len(_manifests(tmp_path)) == 2


def test_a_failed_scan_records_the_error(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for path in project["files"]:
        path.unlink()
    (project["source"] / "notes.txt").unlink()
    assert cli.main(["--scan"]) == 1
    run = read_manifest(_manifests(tmp_path)[0])
    assert run.status == "failed" and run.exit_code == 1
    assert run.error is not None and run.error.startswith("IngestError: No ")


def test_list_writes_no_manifest(project: dict[str, Any], tmp_path: Path) -> None:
    assert cli.main(["--list"]) == 0
    assert _manifests(tmp_path) == []


def test_a_manifest_that_cannot_be_written_is_a_clean_error(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "data" / "work").mkdir(parents=True)
    (tmp_path / "data" / "work" / "runs").write_text("not a folder", encoding="utf-8")
    assert cli.main(["--scan"]) == 1
    assert "error: RunManifestError: cannot create run manifest" in capsys.readouterr().err
    assert project["probe_calls"] == []  # refused before the scan started


def test_the_decode_method_is_chosen_once_and_passed_to_every_proxy(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    samples: list[Path] = []

    def choose(
        setting: str, ffmpeg: str, sample: Path, info: object, spec: object, report: Any
    ) -> str:
        report["cpu"], report["qsv"] = 9.5, 1.25
        samples.append(sample)
        return "qsv"

    monkeypatch.setattr(hwaccel_module, "choose", choose)
    cli.main(["--scan", "--proxies"])
    # b_hlg4k.mov has more pixels per second but is turned 90 degrees (qsv cannot take it)
    assert [p.name for p in samples] == ["a_1080p.MP4"]
    assert project["hwaccel"] == "qsv"
    assert "decode   qsv (proxy.hwaccel: auto)" in capsys.readouterr().out


def test_hwaccel_none_and_a_missing_ffmpeg_mean_the_cpu(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace

    settings = project["settings"]
    project["settings"] = replace(settings, proxy=replace(settings.proxy, hwaccel="none"))
    cli.main(["--scan", "--proxies"])
    assert project["hwaccel"] is None
    assert "decode   cpu (proxy.hwaccel: none)" in capsys.readouterr().out

    def no_ffmpeg(name: str) -> str:
        raise ProbeError("ffmpeg not found")

    project["settings"] = settings
    monkeypatch.setattr(cli, "find_tool", no_ffmpeg)
    cli.main(["--scan", "--proxies"])
    assert project["hwaccel"] is None
    assert "decode   cpu (proxy.hwaccel: auto)" in capsys.readouterr().out


def test_rebuild_and_fallback_notes_are_printed(
    project: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--scan", "--proxies"])
    out = capsys.readouterr().out
    assert "note     a_1080p.MP4: rebuilding the proxy (59.94 fps, more than" in out


def test_the_decode_choice_and_each_clips_decoder_go_into_the_run_manifest(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def choose(
        setting: str, ffmpeg: str, sample: Path, info: object, spec: object, report: Any
    ) -> str:
        report["cpu"], report["qsv"], report["cuda"] = 9.5, 1.25, None
        return "qsv"

    monkeypatch.setattr(hwaccel_module, "choose", choose)
    cli.main(["--scan", "--proxies"])
    (path,) = (project["source"].parent / "data" / "work" / "runs").glob("ingest_*.json")
    decode = read_manifest(path).details["proxy_decode"]
    assert decode["setting"] == "auto" and decode["chosen"] == "qsv"
    assert decode["sample"] == "a_1080p.MP4"  # b_hlg4k.mov is turned 90 degrees
    assert decode["sample_seconds"] == {"cpu": 9.5, "qsv": 1.25, "cuda": None}
    clips = {Path(k).name: v for k, v in decode["clips"].items()}
    assert clips["a_1080p.MP4"] == {"decoder": "qsv"}
    assert clips["b_hlg4k.mov"] == {"decoder": "cpu", "fell_back_to_cpu": "qsv failed: boom"}


def test_a_missing_ffmpeg_is_recorded_in_the_decode_details(
    project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_ffmpeg(name: str) -> str:
        raise ProbeError("ffmpeg not found")

    monkeypatch.setattr(cli, "find_tool", no_ffmpeg)
    cli.main(["--scan", "--proxies"])
    (path,) = (project["source"].parent / "data" / "work" / "runs").glob("ingest_*.json")
    decode = read_manifest(path).details["proxy_decode"]
    assert decode["chosen"] == "cpu" and decode["error"] == "ffmpeg not found"


def test_scan_holds_the_heavy_job_lock_and_list_does_not(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import os
    import socket

    from vienna_daily.core.job_lock import DIR_ENV, LOCK_NAME

    lock = Path(os.environ[DIR_ENV]) / LOCK_NAME  # tests: the override folder (conftest)
    lock.parent.mkdir(parents=True, exist_ok=True)
    owner = {"host": socket.gethostname(), "started": "x", "job": "menu: Run the tests",
             "token": "other", "holders": [{"pid": os.getpid(), "created": ""}]}  # fmt: skip
    lock.write_text(json.dumps(owner), encoding="utf-8")
    assert cli.main(["--scan", "--proxies"]) == 1
    err = capsys.readouterr().err
    assert "JobLockError: Another heavy job is running: 'menu: Run the tests'" in err
    assert project["probe_calls"] == [] and project["proxy_calls"] == []
    assert cli.main(["--list"]) == 0  # reading the index is not heavy
    lock.unlink()
    assert cli.main(["--scan", "--allow-partial"]) == 0  # the fixture has one corrupt clip
    assert not lock.exists()  # released after the scan


def test_footage_copied_into_a_date_folder_is_indexed_again_without_errors(
    project: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same bytes at a new path (a date subfolder): new rows whose proxies are made again
    (a proxy is trusted only for the row it was confirmed for: the fingerprint covers just the
    first and last MiB), and the old rows kept as missing, with no errors."""
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    dated = project["source"] / "2026-11-30"
    dated.mkdir()
    for path in project["files"]:
        shutil.copy2(path, dated / path.name)
        path.unlink()
    capsys.readouterr()
    assert cli.main(["--scan", "--proxies", "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert out.count("(no longer in the source; row kept)") == len(project["files"])
    assert "made in" in out
    with ClipIndex(tmp_path / "data" / "work" / "clips.db") as index:
        rows = index.all()
    new = [r for r in rows if Path(r.path).parent == dated]
    assert len(new) == len(project["files"])
    assert {r.proxy_status for r in new if r.status == "ok"} == {"ok"}
    assert {r.status for r in rows if Path(r.path).parent != dated} == {"missing"}
