# 0006. Precious databases migrate only on request; rebuildable ones may migrate on open

- Status: Accepted (lead decision, checkpoint A/B, 2026-12-02). Supersedes 0003.
- Date: 2026-12-02

## Context

ADR 0003 introduced numbered SQL migrations and said that missing migrations run when a
database is opened. For a database whose contents cannot be rebuilt, that is a silent change
of precious data during an ordinary run. Such a run may be unattended, and nobody reads its
backup message. Databases in `data/work` (`clips.db`) can be rebuilt from the source footage;
databases in `data/store` (`content.db`, later the publish log) cannot.

## Decision

Everything in ADR 0003 stays, except "on open":

- Schemas are numbered SQL files, and the version is `PRAGMA user_version`.
- Migration 0001 is the baseline.
- A verified backup is made before every migration of an existing database.
- All steps run in one transaction, with schema checks.
- Downgrade means restoring the backup.

Changed:

- **Databases in `data/store` never migrate on open.** They are defined with
  `auto_migrate=False`.
  - A normal run that finds such a database outdated stops with "run migrate_db --apply
    first" and changes nothing.
  - Only `python -m vienna_daily.devtools.migrate_db --apply` migrates them, after a dry run
    on copies (the default).
  - A missing store database is still created at the latest version.
- **Databases in `data/work` may migrate on open**, with the same backup first.
- **Every migration of a store database is announced before it is applied.** The PR carries
  the dry-run output: versions, row counts and checksums. The restore procedure is in
  `docs/EXTENDING.md` ("Restore a database backup", `restore_db`).

## Example

```text
$ python -m vienna_daily.content.daily_fact --approve 2026-12-02
error: StoreError: content.db is at schema version 1, this code needs 2. It holds precious
data and is not migrated automatically: run .venv\Scripts\python.exe -m
vienna_daily.devtools.migrate_db --apply first (it backs up, migrates and checks). Nothing
was changed.
```

## Consequences

- Precious data changes shape only when a person runs one command and can read its report.
- A code update that adds a store migration stops content runs until that command runs. This
  is intended: STATUS.md and the PR say so.
- A new database in `data/store` must be defined with `auto_migrate=False` (test:
  `test_the_store_policy_of_the_real_databases`).
