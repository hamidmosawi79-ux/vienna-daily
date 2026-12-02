# Extending Vienna Daily

How to add things without breaking what exists. Each section says what works **today** and
what changes when the Stage 5.5 foundation items land. Read `docs/adr/` first for the
decisions behind these rules, and follow `CONTRIBUTING.md` (one pull request per change).

General rules for every extension:

- New behaviour sits behind a feature flag in config, default **off** (Stage 5.5 item 6).
- Settings live in `config/*.yaml`; secrets only in `.env`. No hard-coded model names,
  API versions, sizes or paths in code.
- Every new module has tests; unit tests never touch the network or real footage.
- Nothing is published unless `dry_run: false` **and** a person approves that output.

## Add a fact topic

Today: add a line under a category in `config/topics.yaml`. The pick is deterministic: the
category for a date is `date.toordinal() % <number of categories>`, and the topic within it
rotates by `len(topics)` of that category. So reordering, adding a topic or adding a category
all change which topic future dates get (past facts are stored and do not change). Do it in
its own pull request and say so.

## Add a fact source (a different way to produce a Daily Fact)

Today: the only source is the Gemini flow in `vienna_daily/content/` (research with search
grounding, writing, grounded verification). Model names are in `config/content.yaml`.

After Stage 5.5 item 2 (plugin registry): a fact source is a module implementing the
fact-source Protocol and listed in config; adding one needs no edit to existing modules. Its
output must pass the fact contract (item 1), and a fact still needs a person's approval
(`FactStore.approved`) before anything renders it.

## Add an output profile (a new video size or length)

Planned for Stage 7. Profiles are defined in `config/render.yaml` (`youtube_long`
1920×1080 about 3 min; `vertical` 1080×1920 45–60 s). A new profile, for example a 4:5 feed
format, is a config entry: size, target duration, safe zone, loudness target. Rules that
apply to every profile: never upscale; text only inside the profile's safe zone (tested);
faces and plates blurred; one end-to-end smoke test per profile in CI.

## Add a publishing platform

Planned for Stage 8, as a publisher plugin (item 2). Official platform APIs only, never a
username and password login. The publisher must do nothing with `dry_run: true` (tested:
no network call), and needs a separate approval per output and per platform.

## Configuration

Every `config/*.yaml` file starts with `config_version` and is strict: an unknown key is an
error, so a typo never falls back to a default silently. Versions and migrations live in
`vienna_daily/core/config_schema.py`. To change a file's layout:

1. bump that file's `current` version in `SCHEMAS`;
2. add a migration from the old version (a function: old mapping -> new mapping);
3. update `config/<file>.yaml` to the new version;
4. add a test that loads the old layout through the migration.

An old file still loads (with a warning naming the file); a file newer than the code is an
error. All paths come from `config/settings.yaml` (`paths.*`); code never builds a data path
from a hard-coded folder name. Input folders (source footage) are set per stage and are never
created by the code.

## Change a database schema

Schemas are numbered SQL files (docs/adr/0003): `vienna_daily/content/migrations/` for
`content.db`, `vienna_daily/ingest/migrations/` for `clips.db`. Never edit an existing file.

1. Add the next file, e.g. `0002_add_scene_count.sql` (plain SQL; no BEGIN/COMMIT, the runner
   wraps each file in a transaction and sets `PRAGMA user_version`).
2. Add a test that migrates a database at the previous version, with rows, to the new version
   and checks every old row is unchanged (`table_checksums` before and after).
3. Before merging, run `python -m vienna_daily.devtools.migrate_db` (a dry run on copies of
   the real databases: versions, row counts, checksums) and put its output in the PR.
4. After merging, `python -m vienna_daily.devtools.migrate_db --apply` (or the next normal run)
   migrates the real files; every migration of an existing database first writes a verified
   backup to `paths.backup_dir`. A database newer than the code, or with a schema that differs
   from what its migrations build, is refused.

How a migration runs: under the database's write lock, the version is read, the schema must
equal the schema of that version (else refused, nothing changed, no backup), a verified backup
is written, then all missing steps run in ONE transaction, each followed by a schema check;
any failure rolls everything back. Migration files must end every statement with `;` (checked
when the files load). `paths.backup_dir` must be a folder only your user account can change:
backups are written with exclusive creates, but a folder other accounts can rename entries in
is not a safe place for the only copy of precious data.

## Data folders: precious vs rebuildable

| Folder (`config/settings.yaml`) | Holds | Rule |
|---|---|---|
| `paths.store_dir` (`data/store`) | **Precious**, cannot be rebuilt: `content.db`, `content/` (approved facts and their audit trail) | Never deleted, moved or replaced without a verified backup outside the project first |
| `paths.work_dir` (`data/work`) | **Rebuildable** only: `clips.db`, `proxies/` | May be deleted and rebuilt from the source footage |
| `paths.output_dir` (`data/output`) | Finished outputs (previews, videos) | Rebuildable from store + work |

A new stage puts anything a person approved, wrote or paid for (API calls) in the store, and
anything it can recompute in work. The two must be separate folders (checked when the config
loads).

Moving or replacing data:

- never move, replace or delete a whole folder: work file by file;
- use `vienna_daily.core.safe_files.move_verified`: it backs up every file it touches to a
  timestamped folder outside the project (with `SHA256SUMS`), refuses to overwrite, verifies
  every copy by SHA-256, and deletes sources only after all copies match;
- tools that move data run as a dry run by default and need `--apply`
  (example: `python -m vienna_daily.devtools.move_store`, which moved the fact data from
  `data/work` to `data/store` in Stage 5.5);
- clip history is never deleted automatically: clips that leave the source are marked
  `missing`; only `--prune` deletes rows.
