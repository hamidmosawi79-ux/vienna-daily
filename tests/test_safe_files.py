"""Stage 5.5 item 3: backup first, per-file moves, SHA-256 verification, never overwrite."""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from vienna_daily.core import safe_files
from vienna_daily.core.safe_files import (
    STAGING_SUFFIX,
    SUMS_FILE,
    SafeFilesError,
    backup_files,
    move_verified,
    sha256,
)

CLOCK = lambda: datetime(2026, 12, 2, 15, 0, 0)  # noqa: E731
STAMP = "20261202-150000"


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "project"
    work = root / "data" / "work"
    (work / "content").mkdir(parents=True)
    (work / "content.db").write_bytes(b"facts" * 1000)
    (work / "content" / "a.json").write_text("{}", encoding="utf-8")
    return {"root": root, "work": work, "store": root / "data" / "store", "out": tmp_path / "bk"}


def moves(tree: dict[str, Path]) -> list[tuple[Path, Path]]:
    return [
        (tree["work"] / "content.db", tree["store"] / "content.db"),
        (tree["work"] / "content" / "a.json", tree["store"] / "content" / "a.json"),
    ]


def test_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert sha256(path) == hashlib.sha256(b"abc").hexdigest()


# ------------------------------------------------------------------------------- backup


def test_backup_copies_and_records_checksums(tree: dict[str, Path]) -> None:
    db = tree["work"] / "content.db"
    backup = backup_files([db], tree["root"], tree["out"], "t", CLOCK)
    assert backup.folder == tree["out"] / f"t-{STAMP}"
    copy = backup.folder / "data" / "work" / "content.db"
    assert copy.read_bytes() == db.read_bytes()
    assert backup.sums == {"data/work/content.db": sha256(db)}
    # Byte-exact: LF only, even on Windows, so a plain `sha256sum -c` reads it.
    expected = f"{sha256(db)}  data/work/content.db\n".encode()
    assert (backup.folder / SUMS_FILE).read_bytes() == expected
    assert not (tree["out"] / f"t-{STAMP}{STAGING_SUFFIX}").exists()


def test_backup_must_be_outside_the_project(tree: dict[str, Path]) -> None:
    with pytest.raises(SafeFilesError, match="must be outside"):
        backup_files([tree["work"] / "content.db"], tree["root"], tree["root"] / "bk", "t")


def test_backup_refuses_files_outside_root_and_an_existing_folder(
    tree: dict[str, Path], tmp_path: Path
) -> None:
    stray = tmp_path / "stray.txt"
    stray.write_text("x")
    with pytest.raises(SafeFilesError, match="is not under"):
        backup_files([stray], tree["root"], tree["out"], "t", CLOCK)
    assert not tree["out"].exists()
    (tree["out"] / f"t-{STAMP}").mkdir(parents=True)
    with pytest.raises(SafeFilesError, match="already exists"):
        backup_files([tree["work"] / "content.db"], tree["root"], tree["out"], "t", CLOCK)


def test_a_failed_backup_leaves_no_folder_and_can_be_retried(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #6: an I/O error during the backup removes the incomplete folder."""
    real = shutil.copyfileobj
    calls = {"n": 0}

    def fail_second(*args: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        real(*args)

    monkeypatch.setattr(shutil, "copyfileobj", fail_second)
    files = [source for source, _ in moves(tree)]
    with pytest.raises(SafeFilesError, match=r"Backup failed \(disk full\); nothing was changed"):
        backup_files(files, tree["root"], tree["out"], "t", CLOCK)
    assert list(tree["out"].iterdir()) == []
    monkeypatch.setattr(shutil, "copyfileobj", real)
    assert backup_files(files, tree["root"], tree["out"], "t", CLOCK).folder.is_dir()


# --------------------------------------------------------------------------------- move


def test_move_backs_up_then_moves_and_verifies(tree: dict[str, Path]) -> None:
    before = {target: sha256(source) for source, target in moves(tree)}
    report = move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    for target, digest in before.items():
        assert sha256(target) == digest
    assert not (tree["work"] / "content.db").exists()
    assert not (tree["work"] / "content" / "a.json").exists()
    assert set(report.backup.sums.values()) == set(before.values())
    assert [digest for _, _, digest in report.moved] == list(before.values())


def test_move_never_overwrites(tree: dict[str, Path]) -> None:
    tree["store"].mkdir(parents=True)
    (tree["store"] / "content.db").write_bytes(b"other")
    with pytest.raises(SafeFilesError, match="already exists; nothing was changed"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert (tree["store"] / "content.db").read_bytes() == b"other"
    assert (tree["work"] / "content.db").exists()
    assert not tree["out"].exists()  # refused before the backup


def test_a_destination_that_appears_during_the_move_is_not_touched(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #1: destinations are created exclusively, so a file that appears after the
    pre-check is neither overwritten nor deleted."""
    real = safe_files.backup_files

    def backup_then_race(*args: Any, **kwargs: Any) -> safe_files.Backup:
        result = real(*args, **kwargs)
        tree["store"].mkdir(parents=True)
        (tree["store"] / "content.db").write_bytes(b"someone else")
        return result

    monkeypatch.setattr(safe_files, "backup_files", backup_then_race)
    with pytest.raises(SafeFilesError, match="sources untouched"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert (tree["store"] / "content.db").read_bytes() == b"someone else"
    assert (tree["work"] / "content.db").exists()


def test_a_symlink_destination_is_refused(tree: dict[str, Path], tmp_path: Path) -> None:
    tree["store"].mkdir(parents=True)
    try:
        (tree["store"] / "content.db").symlink_to(tmp_path / "elsewhere.db")
    except OSError:
        pytest.skip("symlinks need extra rights on this Windows account")
    with pytest.raises(SafeFilesError, match="already exists"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert not (tmp_path / "elsewhere.db").exists()


def test_move_refuses_missing_sources_and_empty_plans(tree: dict[str, Path]) -> None:
    with pytest.raises(SafeFilesError, match="Nothing to move"):
        move_verified([], tree["root"], tree["out"], "m")
    with pytest.raises(SafeFilesError, match="Not a file"):
        move_verified(
            [(tree["work"] / "nope", tree["store"] / "nope")], tree["root"], tree["out"], "m"
        )


def test_a_failed_copy_removes_every_new_file(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #7: a copy that fails half-way leaves no half-written destination, so a retry
    works."""
    real = shutil.copystat
    calls = {"n": 0}

    def fail_fourth(*args: Any, **kwargs: Any) -> None:
        calls["n"] += 1  # 2 backup copies, then 2 moves: fail the second move
        if calls["n"] == 4:
            raise PermissionError("copystat failed")
        real(*args, **kwargs)

    monkeypatch.setattr(shutil, "copystat", fail_fourth)
    with pytest.raises(SafeFilesError, match="sources untouched, new copies removed"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert [p for p in tree["store"].rglob("*") if p.is_file()] == []
    assert (tree["work"] / "content.db").exists()
    assert (tree["work"] / "content" / "a.json").exists()
    monkeypatch.setattr(shutil, "copystat", real)
    move_verified(moves(tree), tree["root"], tree["out"], "m2", CLOCK)
    assert (tree["store"] / "content" / "a.json").exists()


def test_a_corrupt_copy_is_detected(tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    real = safe_files.sha256

    def wrong_on_copy(path: Path) -> str:
        return "0" * 64 if path.parent == tree["store"] else real(path)

    monkeypatch.setattr(safe_files, "sha256", wrong_on_copy)
    with pytest.raises(SafeFilesError, match="does not match"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert not (tree["store"] / "content.db").exists()
    assert (tree["work"] / "content.db").exists()


def test_a_source_changed_during_the_move_is_kept(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qodo #2: a write to a source while it is moved stops the move before any delete."""
    real = safe_files.copy_exclusive

    def copy_then_write(source: Path, target: Path, expected: str) -> None:
        real(source, target, expected)
        if source.name == "content.db" and tree["store"] in target.parents:
            source.write_bytes(b"a later write")

    monkeypatch.setattr(safe_files, "copy_exclusive", copy_then_write)
    with pytest.raises(SafeFilesError, match="changed during the move"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert (tree["work"] / "content.db").read_bytes() == b"a later write"
    assert not (tree["store"] / "content.db").exists()


def test_a_source_that_cannot_be_deleted_is_reported(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.unlink

    def refuse(self: Path, missing_ok: bool = False) -> None:
        if tree["work"] in self.parents:
            raise PermissionError("in use")
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(SafeFilesError, match="could not be deleted"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
