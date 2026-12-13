"""Tests for vienna_daily.ingest.index (SQLite clip index). ffprobe is mocked."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from ingest_fakes import GPS, fake_probe, write_sources

from vienna_daily.contracts import ClipRecord, MediaInfo
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.index import CHUNK, ClipIndex, fingerprint, scan

NOW = datetime(2026, 12, 2, 9, 0, tzinfo=ZoneInfo("Europe/Vienna"))


def _clock() -> datetime:
    return NOW


def test_fingerprint_reads_head_tail_and_size(tmp_path: Path) -> None:
    small = tmp_path / "small.bin"
    small.write_bytes(b"abc")
    assert fingerprint(small, 3) == fingerprint(small, 3)
    big = tmp_path / "big.bin"
    data = bytearray(b"a" * (3 * CHUNK))
    big.write_bytes(data)
    first = fingerprint(big, len(data))
    data[CHUNK + 10] = ord("b")  # the middle is not read: same fingerprint (by design)
    big.write_bytes(data)
    assert fingerprint(big, len(data)) == first
    data[-1] = ord("b")  # the last MiB is read
    big.write_bytes(data)
    assert fingerprint(big, len(data)) != first
    assert fingerprint(small, 3) != fingerprint(small, 4)  # the size is part of it


def test_scan_indexes_and_records_errors(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "work" / "clips.db") as index:
        result = scan(index, files, fake_probe(), _clock)
        assert [Path(p).name for p in result.indexed] == [
            "a_1080p.MP4",
            "b_hlg4k.mov",
            "c_noaudio.mp4",
        ]
        assert [(Path(p).name, m) for p, m in result.errors] == [
            ("d_corrupt.mp4", "ffprobe failed: Invalid data found when processing input")
        ]
        hlg = index.get(files[1])
        assert hlg is not None and hlg.info is not None
        assert (hlg.status, hlg.info.is_10bit, hlg.info.is_hdr, hlg.info.is_4k) == (
            "ok",
            True,
            True,
            True,
        )
        assert hlg.indexed_at == "2026-12-02T09:00:00+01:00"
        assert hlg.size == files[1].stat().st_size
        assert hlg.fingerprint == fingerprint(files[1], hlg.size)
        corrupt = index.get(files[3])
        assert corrupt is not None
        assert (corrupt.status, corrupt.info) == ("error", None)
        assert "Invalid data" in corrupt.error
        assert [r.name for r in index.all()] == [f.name for f in files]


def test_flags_are_stored_as_columns(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    db = tmp_path / "clips.db"
    with ClipIndex(db) as index:
        scan(index, files, fake_probe(), _clock)
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT name, fps, bit_depth, is_10bit, is_hdr, is_4k, has_audio FROM clips "
        "WHERE status = 'ok' ORDER BY name"
    ).fetchall()
    conn.close()
    assert rows == [
        ("a_1080p.MP4", 59.94, 8, 0, 0, 0, 1),
        ("b_hlg4k.mov", 50.0, 10, 1, 1, 1, 1),
        ("c_noaudio.mp4", 30.0, 8, 0, 0, 0, 0),
    ]


def test_no_gps_or_location_is_stored(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    db = tmp_path / "clips.db"
    with ClipIndex(db) as index:
        scan(index, files, fake_probe(), _clock)
    conn = sqlite3.connect(db)
    columns = [row[1].lower() for row in conn.execute("PRAGMA table_info(clips)")]
    everything = " ".join(str(v) for row in conn.execute("SELECT * FROM clips") for v in row)
    conn.close()
    assert not [c for c in columns if "gps" in c or "location" in c or "iso6709" in c]
    assert GPS not in everything
    assert "48.2082" not in everything


def test_unchanged_files_are_skipped(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    calls: list[Path] = []
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(calls), _clock)
        calls.clear()
        result = scan(index, files, fake_probe(calls), _clock)
    assert [Path(p).name for p in result.skipped] == ["a_1080p.MP4", "b_hlg4k.mov", "c_noaudio.mp4"]
    assert result.indexed == []
    assert calls == [files[3]]  # only the error row is probed again


def test_changed_file_is_reindexed_and_loses_its_proxy(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        index.set_proxy(files[0], tmp_path / "p.mp4", 1234)
        old = index.get(files[0])
        assert old is not None
        with files[0].open("ab") as handle:  # (test only) the source really changes
            handle.write(b"more")
        result = scan(index, files, fake_probe(), _clock)
        new = index.get(files[0])
    assert str(files[0]) in result.indexed
    assert new is not None
    assert new.fingerprint != old.fingerprint
    assert (new.proxy_path, new.proxy_bytes) == ("", 0)


def test_touched_file_loses_its_proxy(tmp_path: Path) -> None:
    """Review fix: the fingerprint reads only head + tail, so any mtime change drops the
    proxy (a same-size edit in the middle would otherwise keep a proxy of old content)."""
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        index.set_proxy(files[0], tmp_path / "p.mp4", 1234)
        stat = files[0].stat()
        os.utime(files[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        result = scan(index, files, fake_probe(), _clock)
        record = index.get(files[0])
    assert str(files[0]) in result.indexed  # mtime changed: probed again
    assert record is not None
    assert (record.proxy_path, record.proxy_bytes, record.proxy_status) == ("", 0, "")


def test_set_proxy_needs_an_indexed_clip(tmp_path: Path) -> None:
    with ClipIndex(tmp_path / "clips.db") as index, pytest.raises(IngestError, match="No indexed"):
        index.set_proxy(tmp_path / "x.mp4", tmp_path / "p.mp4", 1)


def test_old_database_gets_the_proxy_status_columns(tmp_path: Path) -> None:
    db = tmp_path / "clips.db"
    with sqlite3.connect(db) as conn:  # the Stage 5 schema before proxy status existed
        conn.execute(
            "CREATE TABLE clips (path TEXT PRIMARY KEY, name TEXT NOT NULL, size INTEGER NOT NULL,"
            " mtime_ns INTEGER NOT NULL, fingerprint TEXT NOT NULL, duration REAL, width INTEGER,"
            " height INTEGER, fps REAL, codec TEXT, pix_fmt TEXT, bit_depth INTEGER,"
            " color_transfer TEXT, color_primaries TEXT, rotation INTEGER, has_audio INTEGER,"
            " creation_time TEXT, is_10bit INTEGER, is_hdr INTEGER, is_4k INTEGER,"
            " status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '', indexed_at TEXT NOT NULL,"
            " proxy_path TEXT NOT NULL DEFAULT '', proxy_bytes INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO clips (path, name, size, mtime_ns, fingerprint, status, error, indexed_at)"
            " VALUES ('p', 'a.mp4', 1, 2, 'fp', 'error', 'bad', 't')"
        )
    conn.close()
    with pytest.raises(IngestError, match="no backup folder was given; nothing was changed"):
        ClipIndex(db)
    with ClipIndex(db, tmp_path / "backups") as index:
        record = index.get("p")
        assert record is not None
        assert (record.name, record.error, record.proxy_status, record.proxy_reason) == (
            "a.mp4",
            "bad",
            "",
            "",
        )
        index.set_proxy_status("p", "skipped", "not indexed: bad")
        assert index.get("p") == record.model_copy(
            update={"proxy_status": "skipped", "proxy_reason": "not indexed: bad"}
        )
    backups = list((tmp_path / "backups").iterdir())
    assert [b.name.startswith("clips-v0-") for b in backups] == [True]
    with sqlite3.connect(backups[0] / "clips.db") as old_copy:  # the backup is the old schema
        columns = [row[1] for row in old_copy.execute("PRAGMA table_info(clips)")]
    old_copy.close()
    assert "proxy_status" not in columns
    with ClipIndex(db):  # version 1 now: no backup folder needed
        pass


def test_set_proxy_status_validates(tmp_path: Path) -> None:
    with ClipIndex(tmp_path / "clips.db") as index:
        with pytest.raises(IngestError, match="must be failed or skipped"):
            index.set_proxy_status("p", "ok", "x")
        with pytest.raises(IngestError, match="needs a reason"):
            index.set_proxy_status("p", "failed", "")
        with pytest.raises(IngestError, match="No indexed clip"):
            index.set_proxy_status("p", "failed", "boom")


def test_deleted_and_renamed_clips_are_marked_missing_and_kept(tmp_path: Path) -> None:
    """Rows are never deleted by a scan: later stages need the clip history."""
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        index.set_proxy(files[2], tmp_path / "c.mp4", 77)
        before = index.get(files[2])
        files[3].unlink()  # d_corrupt.mp4 deleted
        renamed = files[2].with_name("c_renamed.mp4")
        files[2].rename(renamed)
        current = [files[0], files[1], renamed]
        result = scan(index, current, fake_probe(), _clock)
        statuses = {record.name: record.status for record in index.all()}
        kept = index.get(files[2])
        again = scan(index, current, fake_probe(), _clock)
    assert result.missing == sorted([str(files[2]), str(files[3])])
    assert again.missing == []  # already marked: not reported twice
    assert statuses == {
        "a_1080p.MP4": "ok",
        "b_hlg4k.mov": "ok",
        "c_noaudio.mp4": "missing",
        "c_renamed.mp4": "error",  # (the fake probe knows files by name only)
        "d_corrupt.mp4": "missing",
    }
    # Everything but the status is kept: media info and proxy.
    assert before is not None and kept is not None
    assert kept == before.model_copy(update={"status": "missing"})
    assert kept.info is not None and kept.proxy_bytes == 77


def test_missing_clip_that_comes_back_is_probed_again(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        index.set_proxy(files[0], tmp_path / "a.mp4", 5)
        scan(index, files[1:], fake_probe(), _clock)
        assert index.get(files[0]) is not None
        result = scan(index, files, fake_probe(), _clock)
        back = index.get(files[0])
    assert str(files[0]) in result.indexed
    assert back is not None and back.status == "ok"
    assert (back.proxy_status, back.proxy_bytes) == ("ok", 5)  # same file: proxy still valid


def test_prune_deletes_only_missing_rows(tmp_path: Path) -> None:
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        scan(index, files[:2], fake_probe(), _clock)
        assert index.prune_missing() == sorted([str(files[2]), str(files[3])])
        assert [record.name for record in index.all()] == ["a_1080p.MP4", "b_hlg4k.mov"]
        assert index.prune_missing() == []


def test_empty_file_list_changes_nothing(tmp_path: Path) -> None:
    """An unplugged drive must never mark the whole index missing."""
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        before = index.all()
        with pytest.raises(IngestError, match="No source files to scan; the clip index was not"):
            scan(index, [], fake_probe(), _clock)
        assert index.all() == before


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupted_probe_is_recorded_and_nothing_is_removed(
    tmp_path: Path, interrupt: type[BaseException]
) -> None:
    files = write_sources(tmp_path / "src")
    probe = fake_probe()

    def stopping_probe(path: Path) -> MediaInfo:
        if path.name == "b_hlg4k.mov":
            raise interrupt()
        return probe(path)

    with ClipIndex(tmp_path / "clips.db") as index:
        index.put(
            ClipRecord(
                path="gone.mp4",
                name="gone.mp4",
                size=1,
                mtime_ns=1,
                fingerprint="f",
                status="ok",
                indexed_at="t",
            )
        )
        with pytest.raises(interrupt):
            scan(index, files, stopping_probe, _clock)
        record = index.get(files[1])
        assert record is not None
        assert (record.status, record.error) == ("error", "interrupted while probing")
        assert index.get("gone.mp4") is not None  # an interrupted scan removes nothing
        assert index.get(files[2]) is None  # not reached


def test_a_file_that_vanishes_during_the_scan_is_missing_not_an_error(tmp_path: Path) -> None:
    """Review of 2026-12-08: one unguarded stat() used to end the whole scan."""
    files = write_sources(tmp_path / "src")
    gone = files[1]
    real_stat = Path.stat

    def stat(self: Path, **kwargs: object) -> os.stat_result:
        if self == gone:
            raise FileNotFoundError(str(gone))
        return real_stat(self, **kwargs)  # type: ignore[arg-type]  # kwargs are stat()'s own

    with ClipIndex(tmp_path / "clips.db") as index, pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "stat", stat)
        result = scan(index, files, fake_probe(), _clock)
    assert str(gone) not in result.indexed
    assert str(gone) not in [path for path, _ in result.errors]  # skipped, not an error
    assert len(result.indexed) == len(files) - 2  # the gone file and the corrupt fixture
    assert result.missing == []  # the file was listed, it is not missing from the source


def test_every_file_vanishing_during_the_scan_changes_nothing(tmp_path: Path) -> None:
    """The file list is non-empty, every file is gone by the time it is read: refused as a
    whole, the index keeps its rows (the guard after the loop, not the empty-list check)."""
    files = write_sources(tmp_path / "src")
    with ClipIndex(tmp_path / "clips.db") as index:
        scan(index, files, fake_probe(), _clock)
        before = index.all()
        real_stat = Path.stat

        def stat(self: Path, **kwargs: object) -> os.stat_result:
            if self in files:
                raise FileNotFoundError(str(self))
            return real_stat(self, **kwargs)  # type: ignore[arg-type]  # kwargs are stat()'s own

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Path, "stat", stat)
            with pytest.raises(IngestError, match="No source files to scan"):
                scan(index, files, fake_probe(), _clock)
        assert index.all() == before
