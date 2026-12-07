"""devtools.store_files: backup and create-only restore of data/store/runs and content/."""

from __future__ import annotations

from pathlib import Path

import pytest

from vienna_daily.core.config import Config
from vienna_daily.core.safe_files import SUMS_FILE, sha256
from vienna_daily.devtools import store_files
from vienna_daily.devtools.store_files import StoreFilesError, backup, read_sums, restore


def make_store(root: Path) -> Path:
    store = root / "data" / "store"
    runs = store / "runs" / "daily_fact"
    runs.mkdir(parents=True)
    (runs / "daily_fact_20261206T090000_aaaaaaaa.started.json").write_text("{}\n", "utf-8")
    (runs / "daily_fact_20261206T090000_aaaaaaaa.json").write_text('{"s": 1}\n', "utf-8")
    (store / "content").mkdir()
    (store / "content" / "2026-12-02_daily_fact.json").write_text('{"f": 1}\n', "utf-8")
    (store / "shot_plans").mkdir()
    (store / "shot_plans" / "shot-plan-2026-12-07-01.json").write_text('{"p": 1}\n', "utf-8")
    (store / "shot_plans" / "shot-plan-2026-12-07-01.decision.json").write_text("{}\n", "utf-8")
    (store / "shot_rejects").mkdir()
    (store / "shot_rejects" / "reject-DJI_0001-232-260.json").write_text('{"r": 1}', "utf-8")
    (store / "content.db").write_bytes(b"database: not part of this backup")
    return store


def test_backup_then_restore_drill(tmp_path: Path) -> None:
    store = make_store(tmp_path / "project")
    made = backup(store, tmp_path / "backups")
    assert set(made.sums) == {
        "runs/daily_fact/daily_fact_20261206T090000_aaaaaaaa.started.json",
        "runs/daily_fact/daily_fact_20261206T090000_aaaaaaaa.json",
        "content/2026-12-02_daily_fact.json",
        "shot_plans/shot-plan-2026-12-07-01.json",  # plans and decisions are precious too
        "shot_plans/shot-plan-2026-12-07-01.decision.json",
        "shot_rejects/reject-DJI_0001-232-260.json",  # the lead's rejected ranges
    }
    assert b"\r" not in (made.folder / SUMS_FILE).read_bytes()  # LF only
    # Drill: restore into a new folder; every file comes back identical.
    copy = tmp_path / "restored"
    result = restore(made.folder, copy)
    assert sorted(result.copied) == sorted(made.sums)
    for name, digest in made.sums.items():
        assert sha256(copy / name) == digest == sha256(store / name)
    # Into the live store: identical files are left alone, nothing is overwritten.
    again = restore(made.folder, store)
    assert again.copied == [] and sorted(again.already_there) == sorted(made.sums)


def test_restore_puts_back_a_lost_run_manifest_and_never_overwrites(tmp_path: Path) -> None:
    store = make_store(tmp_path / "project")
    made = backup(store, tmp_path / "backups")
    lost = store / "runs" / "daily_fact" / "daily_fact_20261206T090000_aaaaaaaa.json"
    lost.unlink()
    changed = store / "content" / "2026-12-02_daily_fact.json"
    changed.write_text('{"f": 2}\n', "utf-8")
    result = restore(made.folder, store)
    assert result.copied == ["runs/daily_fact/daily_fact_20261206T090000_aaaaaaaa.json"]
    assert result.conflicts == ["content/2026-12-02_daily_fact.json"]
    assert lost.read_text("utf-8") == '{"s": 1}\n'
    assert changed.read_text("utf-8") == '{"f": 2}\n'  # kept, not overwritten


def test_a_damaged_backup_restores_nothing(tmp_path: Path) -> None:
    made = backup(make_store(tmp_path / "project"), tmp_path / "backups")
    (made.folder / "content" / "2026-12-02_daily_fact.json").write_text("x", "utf-8")
    with pytest.raises(StoreFilesError, match="damaged"):
        restore(made.folder, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


@pytest.mark.parametrize("line", ["abc  x.json", f"{'0' * 64}  ../x.json", f"{'0' * 64}"])
def test_unreadable_sums_are_refused(tmp_path: Path, line: str) -> None:
    (tmp_path / SUMS_FILE).write_text(line + "\n", "utf-8")
    with pytest.raises(StoreFilesError, match="unreadable line"):
        read_sums(tmp_path)
    with pytest.raises(StoreFilesError, match="not a verified backup"):
        read_sums(tmp_path / "none")


def test_backup_refuses_an_empty_store_and_a_backup_inside_it(tmp_path: Path) -> None:
    with pytest.raises(StoreFilesError, match="No files"):
        backup(tmp_path, tmp_path / "backups")
    store = make_store(tmp_path / "project")
    with pytest.raises(StoreFilesError, match="must be outside"):
        backup(store, store / "backups")


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "project"
    store = make_store(root)
    config = Config(
        project_root=root,
        data_dir=root / "data",
        work_dir=root / "data" / "work",
        store_dir=store,
        output_dir=root / "data" / "output",
        timezone="Europe/Vienna",
        backup_dir=tmp_path / "backups",
    )
    monkeypatch.setattr(store_files, "load_config", lambda: config)
    assert store_files.main(["backup"]) == 0
    assert "BACKED UP 6 files" in capsys.readouterr().out
    (folder,) = (tmp_path / "backups").iterdir()
    assert store_files.main(["restore", str(folder), str(tmp_path / "copy")]) == 0
    assert "RESTORED 6 files" in capsys.readouterr().out
    (store / "content" / "2026-12-02_daily_fact.json").write_text("other", "utf-8")
    assert store_files.main(["restore", str(folder), str(store)]) == 1
    assert "CONFLICT content/2026-12-02_daily_fact.json" in capsys.readouterr().err
    assert store_files.main(["restore", str(tmp_path / "none"), str(store)]) == 1
    assert "StoreFilesError" in capsys.readouterr().err


@pytest.mark.parametrize("name", [r"\evil.txt", "C:evil.txt", "C:/evil.txt", r"a\..\b", "/x"])
def test_names_that_could_leave_the_folder_are_refused(tmp_path: Path, name: str) -> None:
    (tmp_path / SUMS_FILE).write_text(f"{'0' * 64}  {name}\n", "utf-8")
    with pytest.raises(StoreFilesError, match="unreadable line"):
        read_sums(tmp_path)


def test_restore_never_writes_through_a_link_out_of_dest(tmp_path: Path) -> None:
    made = backup(make_store(tmp_path / "project"), tmp_path / "backups")
    dest = tmp_path / "dest"
    dest.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (dest / "runs").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks needs a privilege on this machine")
    with pytest.raises(StoreFilesError, match="would leave"):
        restore(made.folder, dest)
    assert list(outside.iterdir()) == []


def test_a_crlf_sums_file_from_older_backups_still_verifies(tmp_path: Path) -> None:
    # Backups made before SHA256SUMS was LF-only (e.g. store-files-20261206-094828) have
    # CRLF line ends; they must still read, verify and restore.
    made = backup(make_store(tmp_path / "project"), tmp_path / "backups")
    sums_file = made.folder / SUMS_FILE
    sums_file.write_bytes(sums_file.read_bytes().replace(b"\n", b"\r\n"))
    assert b"\r\n" in sums_file.read_bytes()
    assert read_sums(made.folder) == made.sums
    result = restore(made.folder, tmp_path / "restored")
    assert sorted(result.copied) == sorted(made.sums)
