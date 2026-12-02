"""Tests for vienna_daily.ingest.safety: read-only guarantees for source folders."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vienna_daily.ingest.errors import IngestError, SourceChangedError, UnsafeOutputError
from vienna_daily.ingest.safety import (
    FileState,
    ensure_outside,
    is_inside,
    list_source_files,
    snapshot,
    verify_unchanged,
)


def test_output_inside_a_source_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "dji_raw"
    source.mkdir()
    for inside in (source, source / "clips.db", source / "sub" / "proxies" / "x.mp4"):
        with pytest.raises(UnsafeOutputError, match="read-only source folder"):
            ensure_outside(inside, [tmp_path / "other", source])
    # Parent folders, siblings and look-alike names are fine.
    for outside in (tmp_path / "data" / "clips.db", tmp_path / "dji_raw2" / "x", tmp_path):
        assert ensure_outside(outside, [source]) == outside


def test_inside_check_resolves_relative_parts(tmp_path: Path) -> None:
    source = tmp_path / "src"
    sneaky = tmp_path / "data" / ".." / "src" / "proxy.mp4"
    assert is_inside(sneaky, source)


@pytest.mark.skipif(os.name != "nt", reason="Windows paths are case-insensitive")
def test_inside_check_ignores_case_on_windows(tmp_path: Path) -> None:
    source = tmp_path / "DJI_Raw"
    assert is_inside(Path(str(tmp_path).upper()) / "dji_raw" / "a.mp4", source)


def test_list_source_files(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    (first / "sub").mkdir(parents=True)
    second.mkdir()
    for path in (first / "X.MP4", first / "sub" / "y.mov", second / "z.mp4", first / "n.txt"):
        path.write_bytes(b"x")
    (first / "folder.mp4").mkdir()  # a folder with a video name is not a file
    files = list_source_files([first, second], [".mp4", ".mov"])
    assert files == [first / "sub" / "y.mov", first / "X.MP4", second / "z.mp4"]
    with pytest.raises(IngestError, match="Source folder not found"):
        list_source_files([tmp_path / "missing"], [".mp4"])


def test_unchanged_sources_pass(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    path.write_bytes(b"12345")
    before = snapshot([path])
    assert before == {path: FileState(5, path.stat().st_mtime_ns)}
    assert verify_unchanged(before) == 1


def test_size_change_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    path.write_bytes(b"12345")
    before = snapshot([path])
    with path.open("ab") as handle:
        handle.write(b"6")
    with pytest.raises(SourceChangedError, match=r"SOURCE FILES CHANGED.*size 5 -> 6"):
        verify_unchanged(before)


def test_mtime_change_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    path.write_bytes(b"12345")
    before = snapshot([path])
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(SourceChangedError, match="mtime_ns"):
        verify_unchanged(before)


def test_vanished_file_and_every_problem_reported(tmp_path: Path) -> None:
    gone, touched = tmp_path / "gone.mp4", tmp_path / "touched.mp4"
    gone.write_bytes(b"1")
    touched.write_bytes(b"1")
    before = snapshot([gone, touched])
    gone.unlink()
    touched.write_bytes(b"22")
    with pytest.raises(SourceChangedError) as caught:
        verify_unchanged(before)
    assert "gone.mp4: missing after the scan" in str(caught.value)
    assert "touched.mp4: size 1 -> 2" in str(caught.value)


def test_mocked_stat_change_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.mp4"
    path.write_bytes(b"1")
    before = {path: FileState(1, 111)}  # what the scan saw first

    def stat(self: Path, *args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(st_size=1, st_mtime_ns=222)  # same size, newer mtime

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(SourceChangedError, match="mtime_ns 111 -> 222"):
        verify_unchanged(before)
