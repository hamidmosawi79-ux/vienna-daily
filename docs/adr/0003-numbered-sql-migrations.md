# 0003. Database schema changes are numbered SQL migrations

- Status: Superseded by [0006](0006-store-databases-migrate-only-on-request.md) (store databases no longer migrate on open); implemented in Stage 5.5 item 4
- Date: 2026-12-02

## Context

`content.db` holds approved facts that cannot be rebuilt. Today it gets missing columns from
ad-hoc `ALTER TABLE` code on open; `clips.db` has no migration path at all. Neither records a
schema version, and nothing is backed up before a change. Alembic would add a dependency and
an ORM-style workflow for two small SQLite files.

## Decision

Each database has a folder of numbered SQL files (`0001_baseline.sql`, `0002_...sql`). The
database records its version (`PRAGMA user_version`). On open, missing migrations run in
order inside a transaction, after a timestamped backup copy of the file. Migration 0001
matches the current real schema exactly. The ad-hoc `ALTER TABLE` code is removed only after
the migrations replace it.

## Example

```sql
-- 0002_clips_add_scene_count.sql
ALTER TABLE clips ADD COLUMN scene_count INTEGER;
```

A database at version 1 is backed up, gets 0002, and ends at version 2.

## Consequences

Every schema change is a reviewed file with a test that migrates a version-1 fixture to the
latest version without data loss. Downgrades are done by restoring the backup, not by
"down" migrations.
