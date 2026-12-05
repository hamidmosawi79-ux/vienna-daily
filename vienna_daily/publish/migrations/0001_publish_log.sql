-- publish.db version 1: one row per duplicate key (video sha256 : platform : profile).
-- Never edit this file: add 0002_*.sql instead (docs/adr/0003, 0006).

CREATE TABLE publish_log (
    key TEXT PRIMARY KEY,
    video_sha256 TEXT NOT NULL,
    platform TEXT NOT NULL,
    profile TEXT NOT NULL,
    fact_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('started', 'succeeded', 'failed', 'needs_review')),
    attempts INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL DEFAULT '',
    remote_id TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT ''
);
