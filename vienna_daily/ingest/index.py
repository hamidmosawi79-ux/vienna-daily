"""SQLite clip index (data/work/clips.db): one row per source file.

A file whose size, mtime and fingerprint are unchanged since its last successful probe is
skipped. A file that fails to probe gets status "error" with the message; the scan goes on.
No GPS or other location metadata is stored (see probe.py).

Each clip also records its proxy status: "" (not attempted yet), "ok", "failed" or
"skipped", with a reason for failed/skipped.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from vienna_daily.contracts import ClipRecord, ContractError, MediaInfo, validate
from vienna_daily.core.migrations import Database, MigrationError, load_migrations, migrate
from vienna_daily.ingest.errors import IngestError, ProbeError

CHUNK = 1024 * 1024  # fingerprint reads the first and the last MiB
STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_MISSING = "missing"  # was indexed, no longer in the source; row and data are kept
PROXY_OK = "ok"
PROXY_FAILED = "failed"
PROXY_SKIPPED = "skipped"
INTERRUPTED_PROBE = "interrupted while probing"

log = logging.getLogger("vienna_daily.ingest.index")

# Schema: numbered SQL files in vienna_daily/ingest/migrations (docs/adr/0003).
DATABASE = Database(
    "clips.db",
    load_migrations("vienna_daily.ingest"),
    # Columns that code before migrations added on open; used only to adopt such databases.
    legacy_columns={
        "clips": (
            ("proxy_status", "TEXT NOT NULL DEFAULT ''"),
            ("proxy_reason", "TEXT NOT NULL DEFAULT ''"),
        )
    },
)


def fingerprint(path: Path, size: int) -> str:
    """sha256 of the first MiB + the last MiB + the size. Fast; opens the file read-only."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:  # read only: sources are never opened for writing
        digest.update(handle.read(CHUNK))
        if size > CHUNK:
            handle.seek(max(CHUNK, size - CHUNK))
            digest.update(handle.read(CHUNK))
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


@dataclass
class ScanResult:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)  # (path, message)
    missing: list[str] = field(default_factory=list)  # newly marked: no longer in the source


def _record(data: dict[str, Any], where: str = "new clip record") -> ClipRecord:
    """A ClipRecord from loose values, validated (ContractError -> IngestError)."""
    try:
        return validate(ClipRecord, data, where)
    except ContractError as exc:
        raise IngestError(str(exc)) from exc


def _to_record(row: sqlite3.Row) -> ClipRecord:
    info = None
    if row["status"] in (STATUS_OK, STATUS_MISSING) and row["duration"] is not None:
        info = dict(
            duration=row["duration"],
            width=row["width"],
            height=row["height"],
            fps=row["fps"],
            codec=row["codec"],
            pix_fmt=row["pix_fmt"],
            bit_depth=row["bit_depth"],
            color_transfer=row["color_transfer"],
            color_primaries=row["color_primaries"],
            rotation=row["rotation"],
            has_audio=bool(row["has_audio"]),
            creation_time=row["creation_time"],
        )
    return _record(
        dict(
            path=row["path"],
            name=row["name"],
            size=row["size"],
            mtime_ns=row["mtime_ns"],
            fingerprint=row["fingerprint"],
            status=row["status"],
            indexed_at=row["indexed_at"],
            error=row["error"],
            info=info,
            proxy_path=row["proxy_path"],
            proxy_bytes=row["proxy_bytes"],
            proxy_status=row["proxy_status"],
            proxy_reason=row["proxy_reason"],
        ),
        f"clips.db row {row['name']}",
    )


class ClipIndex:
    def __init__(self, db_path: Path, backup_dir: Path | None = None) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        try:
            migrate(self._conn, DATABASE, backup_dir)
        except MigrationError as exc:
            self._conn.close()
            raise IngestError(str(exc)) from exc

    def __enter__(self) -> ClipIndex:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def get(self, path: Path | str) -> ClipRecord | None:
        row = self._conn.execute("SELECT * FROM clips WHERE path = ?", (str(path),)).fetchone()
        return _to_record(row) if row else None

    def all(self) -> list[ClipRecord]:
        rows = self._conn.execute("SELECT * FROM clips ORDER BY name, path").fetchall()
        return [_to_record(row) for row in rows]

    def put(self, record: ClipRecord) -> None:
        """Insert or replace the row for record.path (the proxy columns are kept as given)."""
        info = record.info
        values: dict[str, Any] = {
            "path": record.path,
            "name": record.name,
            "size": record.size,
            "mtime_ns": record.mtime_ns,
            "fingerprint": record.fingerprint,
            "status": record.status,
            "error": record.error,
            "indexed_at": record.indexed_at,
            "proxy_path": record.proxy_path,
            "proxy_bytes": record.proxy_bytes,
            "proxy_status": record.proxy_status,
            "proxy_reason": record.proxy_reason,
            "duration": info.duration if info else None,
            "width": info.width if info else None,
            "height": info.height if info else None,
            "fps": info.fps if info else None,
            "codec": info.codec if info else None,
            "pix_fmt": info.pix_fmt if info else None,
            "bit_depth": info.bit_depth if info else None,
            "color_transfer": info.color_transfer if info else None,
            "color_primaries": info.color_primaries if info else None,
            "rotation": info.rotation if info else None,
            "has_audio": int(info.has_audio) if info else None,
            "creation_time": info.creation_time if info else None,
            "is_10bit": int(info.is_10bit) if info else None,
            "is_hdr": int(info.is_hdr) if info else None,
            "is_4k": int(info.is_4k) if info else None,
        }
        columns = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        with self._conn:
            self._conn.execute(
                f"INSERT OR REPLACE INTO clips ({columns}) VALUES ({marks})", tuple(values.values())
            )

    def set_proxy(self, path: Path | str, proxy_path: Path, proxy_bytes: int) -> None:
        """Record a valid proxy (status "ok")."""
        self._update_proxy(path, str(proxy_path), proxy_bytes, PROXY_OK, "")

    def set_proxy_status(self, path: Path | str, status: str, reason: str) -> None:
        """Record that there is no valid proxy ("failed" or "skipped") and why."""
        if status not in (PROXY_FAILED, PROXY_SKIPPED):
            raise IngestError(f"Proxy status must be failed or skipped, got {status!r}")
        if not reason:
            raise IngestError(f"A {status} proxy needs a reason")
        self._update_proxy(path, "", 0, status, reason)

    def mark_missing(self, present: Iterable[Path | str]) -> list[str]:
        """Set status "missing" on rows whose path is not in `present` (all other columns,
        incl. media info and proxy, are kept: later stages need the clip history).

        Returns the paths newly marked, sorted. Rows are deleted only by prune_missing()."""
        keep = {str(path) for path in present}
        rows = self._conn.execute("SELECT path FROM clips WHERE status != ?", (STATUS_MISSING,))
        gone = sorted(row["path"] for row in rows if row["path"] not in keep)
        with self._conn:
            self._conn.executemany(
                "UPDATE clips SET status = ? WHERE path = ?", [(STATUS_MISSING, p) for p in gone]
            )
        return gone

    def prune_missing(self) -> list[str]:
        """Delete every row with status "missing" (only on explicit request: --prune)."""
        rows = self._conn.execute("SELECT path FROM clips WHERE status = ?", (STATUS_MISSING,))
        gone = sorted(row["path"] for row in rows)
        with self._conn:
            self._conn.execute("DELETE FROM clips WHERE status = ?", (STATUS_MISSING,))
        return gone

    def _update_proxy(
        self, path: Path | str, proxy_path: str, proxy_bytes: int, status: str, reason: str
    ) -> None:
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE clips SET proxy_path = ?, proxy_bytes = ?, proxy_status = ?, "
                "proxy_reason = ? WHERE path = ?",
                (proxy_path, proxy_bytes, status, reason, str(path)),
            )
        if cursor.rowcount != 1:
            raise IngestError(f"No indexed clip for {path}")


def scan(
    index: ClipIndex,
    files: Iterable[Path],
    probe: Callable[[Path], MediaInfo],
    clock: Callable[[], datetime],
) -> ScanResult:
    """Index every file; skip unchanged ones (size + mtime + fingerprint, last probe ok).

    The fingerprint reads only the head and tail of a file, so the proxy state is kept only
    when size, mtime AND fingerprint are all unchanged: any change (even a touch) means the
    proxy must be rebuilt. Known limit: a same-size edit in the middle of a file whose mtime
    is also restored is not detected (sources are read-only camera originals).

    After every file was handled, rows for files no longer listed get status "missing" (a
    deleted or renamed clip); their data and proxy are kept, and a clip that comes back is
    probed again. Nothing is ever deleted here (see ClipIndex.prune_missing). An empty file
    list is refused before anything is written: an unplugged drive must not mark the whole
    index missing. An interrupted scan marks nothing missing.
    """
    result = ScanResult()
    files = list(files)
    if not files:
        raise IngestError("No source files to scan; the clip index was not changed")
    present: list[Path] = []  # the files that were there when read (see mark_missing below)
    for path in files:
        try:
            stat = path.stat()
            digest = fingerprint(path, stat.st_size)
        except FileNotFoundError:  # gone since it was listed: missing, not an error
            log.warning("Vanished during the scan, not indexed: %s", path)
            continue
        present.append(path)
        existing = index.get(path)
        if (
            existing is not None
            and existing.status == STATUS_OK
            and (existing.size, existing.mtime_ns) == (stat.st_size, stat.st_mtime_ns)
            and existing.fingerprint == digest
        ):
            result.skipped.append(str(path))
            continue
        # Any change (size, mtime or fingerprint) means the old proxy no longer applies.
        keep_proxy = (
            existing is not None
            and existing.fingerprint == digest
            and (existing.size, existing.mtime_ns) == (stat.st_size, stat.st_mtime_ns)
        )
        common: dict[str, Any] = {
            "path": str(path),
            "name": path.name,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "fingerprint": digest,
            "indexed_at": clock().isoformat(timespec="seconds"),
            "proxy_path": existing.proxy_path if existing and keep_proxy else "",
            "proxy_bytes": existing.proxy_bytes if existing and keep_proxy else 0,
            "proxy_status": existing.proxy_status if existing and keep_proxy else "",
            "proxy_reason": existing.proxy_reason if existing and keep_proxy else "",
        }
        try:
            info = probe(path)
        except ProbeError as exc:
            log.warning("Could not probe %s: %s", path, exc)
            index.put(_record({**common, "status": STATUS_ERROR, "error": str(exc)}))
            result.errors.append((str(path), str(exc)))
            continue
        except (KeyboardInterrupt, SystemExit):
            # Record the clip in progress (it will be probed again next run), then stop.
            index.put(_record({**common, "status": STATUS_ERROR, "error": INTERRUPTED_PROBE}))
            raise
        index.put(_record({**common, "status": STATUS_OK, "info": info}))
        result.indexed.append(str(path))
    if not present:  # every file vanished during the scan: changes nothing (as an empty list)
        raise IngestError("No source files to scan; the clip index was not changed")
    result.missing = index.mark_missing(present)
    for name in result.missing:
        log.warning("No longer in the source (marked missing, row kept): %s", name)
    return result
