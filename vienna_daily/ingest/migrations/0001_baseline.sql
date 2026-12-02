-- clips.db version 1: the schema of the real database on 2026-12-02 (Stage 5, with proxy
-- status). Databases created before migrations are adopted as this version (see
-- vienna_daily/core/migrations.py). Never edit this file: add 0002_*.sql instead.

CREATE TABLE clips (
    path TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    duration REAL,
    width INTEGER,
    height INTEGER,
    fps REAL,
    codec TEXT,
    pix_fmt TEXT,
    bit_depth INTEGER,
    color_transfer TEXT,
    color_primaries TEXT,
    rotation INTEGER,
    has_audio INTEGER,
    creation_time TEXT,
    is_10bit INTEGER,
    is_hdr INTEGER,
    is_4k INTEGER,
    status TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    indexed_at TEXT NOT NULL,
    proxy_path TEXT NOT NULL DEFAULT '',
    proxy_bytes INTEGER NOT NULL DEFAULT 0,
    proxy_status TEXT NOT NULL DEFAULT '',
    proxy_reason TEXT NOT NULL DEFAULT ''
);
