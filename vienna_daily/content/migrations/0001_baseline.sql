-- content.db version 1: the schema of the real database on 2026-12-02 (Stage 4 + audit
-- columns). Databases created before migrations are adopted as this version (see
-- vienna_daily/core/migrations.py). Never edit this file: add 0002_*.sql instead.

CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    topic TEXT NOT NULL,
    english TEXT NOT NULL,
    persian TEXT NOT NULL,
    sources TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    research_answer TEXT NOT NULL DEFAULT '',
    verification TEXT NOT NULL DEFAULT 'null',
    approved_at TEXT NOT NULL DEFAULT '',
    rejected_at TEXT NOT NULL DEFAULT ''
);

-- Rejected facts that were replaced by a new draft for the same date (audit trail).
CREATE TABLE facts_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    topic TEXT NOT NULL,
    english TEXT NOT NULL,
    persian TEXT NOT NULL,
    sources TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    research_answer TEXT NOT NULL,
    verification TEXT NOT NULL,
    approved_at TEXT NOT NULL,
    rejected_at TEXT NOT NULL,
    replaced_at TEXT NOT NULL
);
