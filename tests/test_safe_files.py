"""Stage 5.5 item 3: backup first, per-file moves, SHA-256 verification, never overwrite."""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vienna_daily.core.safe_files import (
    SUMS_FILE,
    SafeFilesError,
    backup_files,
    move_verified,
    sha256,
)

CLOCK = lambda: datetime(2026, 12, 2, 15, 0, 0)  # noqa: E731


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "project"
    work = root / "data" / "work"
    (work / "content").mkdir(parents=True)
    (work / "content.db").write_bytes(b"facts" * 1000)
    (work / "content" / "a.json").write_text("{}", encoding="utf-8")
    return {"root": root, "work": work, "store": root / "data" / "store", "out": tmp_path / "bk"}


def test_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_backup_copies_and_records_checksums(tree: dict[str, Path]) -> None:
    db = tree["work"] / "content.db"
    backup = backup_files([db], tree["root"], tree["out"], "t", CLOCK)
    assert backup.folder == tree["out"] / "t-20261202-150000"
    copy = backup.folder / "data" / "work" / "content.db"
    assert copy.read_bytes() == db.read_bytes()
    assert backup.sums == {"data/work/content.db": sha256(db)}
    assert (backup.folder / SUMS_FILE).read_text() == f"{sha256(db)}  data/work/content.db\n"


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
    (tree["out"] / "t-20261202-150000").mkdir(parents=True)
    with pytest.raises(SafeFilesError, match="already exists"):
        backup_files([tree["work"] / "content.db"], tree["root"], tree["out"], "t", CLOCK)


def moves(tree: dict[str, Path]) -> list[tuple[Path, Path]]:
    return [
        (tree["work"] / "content.db", tree["store"] / "content.db"),
        (tree["work"] / "content" / "a.json", tree["store"] / "content" / "a.json"),
    ]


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
    (tree["store"]).mkdir(parents=True)
    (tree["store"] / "content.db").write_bytes(b"other")
    with pytest.raises(SafeFilesError, match="already exists; nothing was changed"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert (tree["store"] / "content.db").read_bytes() == b"other"
    assert (tree["work"] / "content.db").exists()
    assert not tree["out"].exists()  # refused before the backup


def test_move_refuses_missing_sources_and_empty_plans(tree: dict[str, Path]) -> None:
    with pytest.raises(SafeFilesError, match="Nothing to move"):
        move_verified([], tree["root"], tree["out"], "m")
    with pytest.raises(SafeFilesError, match="Not a file"):
        move_verified(
            [(tree["work"] / "nope", tree["store"] / "nope")], tree["root"], tree["out"], "m"
        )


def test_a_bad_copy_undoes_the_move_and_keeps_sources(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_copy = shutil.copy2
    calls = {"n": 0}

    def corrupt(source: Path, target: Path) -> object:
        result = real_copy(source, target)
        calls["n"] += 1
        if calls["n"] == 4:  # 2 backup copies, then 2 moves: corrupt the second move
            Path(target).write_bytes(b"corrupt")
        return result

    monkeypatch.setattr(shutil, "copy2", corrupt)
    with pytest.raises(SafeFilesError, match="sources untouched, new copies removed"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
    assert (tree["work"] / "content.db").exists()
    assert (tree["work"] / "content" / "a.json").exists()
    assert not (tree["store"] / "content.db").exists()
    assert not (tree["store"] / "content" / "a.json").exists()


def test_a_source_that_cannot_be_deleted_is_reported(
    tree: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(SafeFilesError, match="could not be deleted"):
        move_verified(moves(tree), tree["root"], tree["out"], "m", CLOCK)
