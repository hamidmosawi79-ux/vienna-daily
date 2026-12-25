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

A fact source is a plugin (docs/adr/0005). The built-in one is `gemini_daily`
(`vienna_daily/plugins/fact_source/gemini_daily.py`, wrapping the Gemini flow in
`vienna_daily/content/`; model names in `config/content.yaml`). To add one:

1. Write a class in a new module under `vienna_daily/plugins/fact_source/` with the class
   attributes `name`, `interface_version = FACT_SOURCE_INTERFACE` and `settings_model` (a
   pydantic model; `NoSettings` if none), built as `cls(settings, context)` with a
   `FactSourceContext` (config, fact store, clock), and the methods `make(day) -> FactFile`
   and `recheck(fact) -> FactFile` (`vienna_daily/plugins/protocols.py`). Building it must
   not call an API or write files (it is built for every review).
2. Add an entry under `fact_sources:` in `config/plugins.yaml` (`enabled: false` until it is
   ready), and to use it set `active.fact_source`.
3. The conformance tests (`tests/plugins/test_conformance_fact_sources.py`) pick it up
   without a new test; add tests of its own logic.

No existing module changes. Its output must pass the fact contract, and a fact still needs a
person's approval (`FactStore.approved`) before anything renders it.

## Add an overlay template

Same steps under `vienna_daily/plugins/overlay/` and `overlay_templates:`: the class has
`canvas_size` and `render(OverlayText) -> Image` (a transparent RGBA layer of exactly
`canvas_size`), built as `cls(settings)`. The built-in one is `default` (the brand's layout
from `config/brand.yaml`). A template whose canvas is not the frame's size is refused.
The finished videos do not use a template: the render draws the two-line captions of
`vienna_daily/overlay/captions.py` (style: `captions` in `config/brand.yaml`).

A plugin written for an older interface version is refused at start-up with
"supports interface N, this code needs M: update the plugin".

## Add an output profile (a new video size or length)

Profiles are defined in `config/render.yaml` (contract `RenderProfile`,
`vienna_daily/contracts/render.py`): `long_16x9` 1920×1080, 150–210 s, and `vertical_9x16`
1080×1920, 45–60 s. Both are H.264 High, yuv420p, 29.97 fps constant (`fps: "30000/1001"`,
every 4th frame of the 119.88 fps sources), 11M video bitrate with maxrate 12M and bufsize
24M, AAC 48 kHz stereo 192k, and MP4 with faststart. Since config_version 2 (Stage 7) each
profile also names its `encoders` in order (Quick Sync `h264_qsv`, then `libx264`), its
`safe_zone` (px kept free of text on each edge; 9:16 keeps the bottom and right free for the
platform UI) and `text` timing (`{}` = the whole video, or `head_seconds` + `tail_seconds`).

A new profile, for example a 4:5 feed format, is one entry under `profiles:` (size, duration
range, rate, bitrates, safe zone, text timing). The codec fields accept only what the code can produce and check;
another codec needs a contract version bump and code. `vienna_daily/edit/profiles.py` gives:
- `encode_args(profile)`: the ffmpeg output options (no scaling: frames are already the
  profile's size; we never upscale);
- `verify_output(path, profile)`: the ffprobe gate after every render (codec and profile,
  pixel format, size, constant frame rate, the x264 rate control used, AAC format, MP4,
  faststart). `tests/test_render_profiles.py` encodes a test clip in every profile and
  checks it; CI installs ffmpeg so this test runs there.

Still to come (Stage 7b-7e): text only inside the safe zone (tested), loudness target,
faces and plates blurred, one end-to-end smoke test per profile in CI.

## Add a publishing platform

Stage 8, as a publisher plugin (`vienna_daily/plugins/protocols.py` `Publisher`). Official
platform APIs only, never a username and password login.

1. A class in a new module under `vienna_daily/plugins/publisher/` with `name`,
   `interface_version = PUBLISHER_INTERFACE`, `settings_model` (no credential in it: such
   names are refused), `credential_names` (e.g. `("YOUTUBE_REFRESH_TOKEN",)`) and
   `publish(job, video, credentials) -> PublishReceipt`. Building it has no side effects.
2. An entry under `publishers:` in `config/plugins.yaml` (`enabled: false` until ready).
3. The credentials in `.env` or in the Windows Credential Manager (service `vienna-daily`,
   user = the credential's name). Never in YAML.

Core (`vienna_daily/publish/core.py`) does the rest; a plugin cannot change it:
- publishing is off unless BOTH `dry_run: false` (settings.yaml) and the feature flag
  `real_publish` is on (`config/flags.yaml`); otherwise the publisher is never built or
  called;
- the duplicate key (file SHA-256, platform, profile) in `data/store/publish.db`: a
  succeeded key is skipped, an aborted (`started`) or `failed` one may run again;
- if the plugin returned but its receipt is invalid or the file changed during the upload,
  the key becomes `needs_review`: the upload may exist, so nothing runs again for it until
  a person checks the platform (Stage 8 adds a command to resolve such rows);
- credential values (also URL-encoded, escaped or base64) are removed from logs, errors and
  publish.db, and a plugin's exception is never chained into the error core raises.

Publishing is at-least-once in two cases only: the process dies during the upload, or
publish.db cannot record a success (the error then names the upload id).

Only one real publish runs at a time: it holds `data/store/publish.lock` for the whole run,
and a second run stops with "Another publish is running". A lock left by a crash is
reported as stale and never removed automatically: check publish.db for rows in `started`
and the platform for the upload, then delete the lock file by hand. `doctor` shows the
lock's state. A publish also needs a separate approval per output and per platform
(Stage 8).

The command for one output is `python -m vienna_daily.publish --plan
data/output/<platform>/daily_fact_<date>/publish_plan_<profile>.json`: a dry run by default
(no credential read); a real upload also needs `--confirm PUBLISH`, the lead's per-video
confirmation. A platform without an enabled publisher is refused with its name.

### YouTube (built in: `vienna_daily/plugins/publisher/youtube.py`)

YouTube Data API v3, resumable upload in 16 MiB chunks (a dropped link or a 5xx resumes from
what the server holds; a 4xx stops at once), uploaded **private** (`privacy_status` in
plugins.yaml) so the lead checks it on YouTube before making it public. The approved title
and description are sent unchanged; a title over 100 characters, a description over 5000
bytes, or `<` / `>` in either is refused before any request. One-time set-up by the lead:

1. In a Google Cloud project, enable "YouTube Data API v3" and create an OAuth client of type
   "Desktop app" (OAuth consent screen: add the channel's Google account as a test user).
2. Put `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET` in `.env` (or the Credential Manager).
3. Run `python -m vienna_daily.devtools.youtube_auth`: it opens Google's consent page (scope
   `youtube.upload` only), then stores `YOUTUBE_REFRESH_TOKEN` in the Windows Credential
   Manager. The token is never printed or written to a file.
4. `python -m vienna_daily.devtools.doctor` shows the three as "set (value not shown)".

Note: Google keeps videos uploaded by an unverified API project private ("locked") until the
project passes Google's API audit; the lead can still publish them by hand in YouTube Studio.

### Facebook and Instagram (built in: `publisher/facebook.py`, `publisher/instagram.py`)

Meta Graph API v27.0, both with the token of one Facebook Page. Local files, no public URL.
- **Facebook**: the 9:16 video as a Reel, the 16:9 video as a normal Page video. `published:
  false` (plugins.yaml): a draft Reel / an unpublished video, which the lead publishes in Meta
  Business Suite.
- **Instagram**: every profile as a Reel. Its API has no private or draft state: a published
  Reel is **public at once**. Limits checked before any request: caption 2200 characters, 30
  hashtags, 300 MB (a 16:9 video of more than about 195 s at 12 Mbit/s is larger).

One-time set-up by the lead:
1. An Instagram professional account linked to the Facebook Page.
2. On developers.facebook.com, an app of type Business; `META_APP_ID` and `META_APP_SECRET` in
   `.env`. Your own Page and account work without Meta's app review while you have a role in
   the app; other accounts need it.
3. In Meta's Graph API Explorer, a user token for that app with `pages_show_list`,
   `pages_read_engagement`, `pages_manage_posts`, `instagram_basic`, `instagram_content_publish`.
4. `python -m vienna_daily.devtools.meta_auth` asks for that token (hidden) and stores the Page
   token and the two ids in the Windows Credential Manager.

### TikTok (built in: `publisher/tiktok.py`)

Content Posting API, file upload. `mode: inbox` (default): the video lands in the account's
TikTok inbox; the lead pastes the caption (`caption_<profile>.txt`) and posts it in the app.
`mode: direct` posts with the approved caption and `privacy_level` (default `SELF_ONLY`);
TikTok lets an app it has not audited post to private accounts only.

One-time set-up by the lead:
1. On developers.tiktok.com, an app with Login Kit (desktop, redirect URI
   `http://127.0.0.1:*/callback/`) and the Content Posting API (scope `video.upload`; for
   `direct` also `video.publish`).
2. `TIKTOK_CLIENT_KEY` and `TIKTOK_CLIENT_SECRET` in `.env`.
3. `python -m vienna_daily.devtools.tiktok_auth` (with `--direct` for that mode). TikTok
   replaces the refresh token at each upload; the publisher stores the new one in the Windows
   Credential Manager, so it must never be in `.env`.

These three publishers follow the platforms' documentation of December 2026 and are tested
against fakes only: the first real upload of each is the live test (start with Facebook and
TikTok, where nothing becomes public by itself). For the chunked 16:9 Facebook upload Meta
documents the parameters but shows no example answers.

## Feature flags

Every new capability is behind a feature flag, and every flag is off by default. The one
place they are switched is `config/flags.yaml`; the flags that exist are listed, with what
each switches on, in `FLAGS` in `vienna_daily/core/flags.py`. flags.yaml may name only those
flags, each `true` or `false`; a known flag left out is off. `doctor` lists the flags that
are on.

To add a flag, in the PR that adds the capability:
1. an entry in `FLAGS` (name -> what it switches on);
2. a line `name: false` in `config/flags.yaml` (a test checks every flag is listed, off);
3. the code asks `flags.is_on("name")` (asking for an unknown name is an error).

Today's flags: `real_publish` (publish for real; also needs `dry_run: false`). `dry_run` in
settings.yaml stays the global safety switch, not a flag. Plugins have their own
`enabled: false` in plugins.yaml.

## Configuration

Every `config/*.yaml` file starts with `config_version` and is strict: an unknown key is an
error, so a typo never falls back to a default silently. Every file is read with
`StrictLoader`: the only booleans are the words `true` and `false` (an unquoted yes / no / on /
off / y / n / True is refused, naming the file, line and key; quote it if text is meant), and a
key given twice is refused. Versions and migrations live in
`vienna_daily/core/config_schema.py`. To change a file's layout:

1. bump that file's `current` version in `SCHEMAS`;
2. add a migration from the old version (a function: old mapping -> new mapping);
3. update `config/<file>.yaml` to the new version;
4. add a test that loads the old layout through the migration.

An old file still loads (with a warning naming the file); a file newer than the code is an
error. All paths come from `config/settings.yaml` (`paths.*`); code never builds a data path
from a hard-coded folder name. Input folders (source footage) are set per stage and are never
created by the code.

## External services and the machine check

- **Gemini**: every call goes through `GeminiClient` (`vienna_daily/content/gemini.py`).
  Model names and the API version (`api_version`) are in `config/content.yaml`.
- **ffmpeg / ffprobe**: found through `vienna_daily/core/media_tools.py` (`find_tool`) and run
  through an injected `Runner` (subprocess.run-compatible), so tests pass a fake runner.
- **Tests never use the network.** `tests/conftest.py` makes socket connections and DNS
  lookups fail in every test that is not marked `live`. Use the fakes in
  `tests/content_fakes.py`, or the recorded responses in `tests/fixtures/gemini`
  (`tests/gemini_recorded.py`). To record them again, delete the files and run
  `.venv\Scripts\python.exe -m vienna_daily.devtools.record_gemini`. That makes two live
  calls with the key in `.env`; the key never reaches a file.
- **Machine check:** `.venv\Scripts\python.exe -m vienna_daily.devtools.doctor` (read only)
  checks the config files, the ffmpeg/ffprobe versions, the folders, free disk space, the
  Gemini key (never shown) and the database versions. Run it after setting up a machine or
  updating the code. It exits with code 1 if anything would make a run fail.
- Publishing platforms (YouTube, Instagram, Facebook, TikTok) are publisher plugins (ADR 0005, item 2).

## Run manifests (reproducibility)

Every run of a stage that writes data records a run manifest next to its outputs:
`<stage's data folder>/runs/<stage>_<started>_<run id>.json` (contract `run_manifest`,
`vienna_daily/contracts/run.py`). It holds the git commit, the SHA-256 and `config_version`
of every config file (and one hash over all of them), every contract's schema version, the
databases' `user_version`, tool versions (ffmpeg / ffprobe), model names, every input and
output file (SHA-256 where cheap; a fingerprint such as size + mtime for large footage), the
stage's counts, and the status: `running`, `ok`, `partial`, `failed` (with the error) or
`interrupted`. A manifest left at `running` means the process died.

A new stage wraps its work in `RunRecorder` (`vienna_daily/core/run_manifest.py`), adds its
inputs, outputs and counts, and sets `exit_code`. Stages must be safe to re-run: a re-run
skips work whose inputs did not change and resumes after an interruption (ingest: unchanged
files are skipped, proxies rebuilt only when not confirmed for that exact source). Read-only
commands (e.g. `ingest --list`) write no manifest.

In `data/store` (precious) the recorder runs with `create_only=True`: no file under
`data/store/runs/` is ever overwritten, renamed or deleted. The start is recorded in
`<name>.started.json` and the end in `<name>.json` (a run that died has only the first).
`daily_fact --date` writes to `data/store/runs/daily_fact/`. If the start cannot be recorded
the run is refused before any API call; if only the end cannot, the saved fact is kept and
printed (exit code 1). Back up and restore these files (and `content/`) with
`python -m vienna_daily.devtools.store_files backup` / `restore BACKUP DEST`: verified copies
with SHA256SUMS in `paths.backup_dir`; restore is create-only (an identical file is skipped,
a different one is never overwritten and is reported).

## Change a stage contract

Data that crosses a stage boundary is a contract model in `vienna_daily/contracts/`
(docs/adr/0004). These models are frozen pydantic models, and unknown fields are errors. The
writer validates before writing; the reader validates on reading (`validate`,
`read_fact_file`). The JSON Schema of every model is committed in `docs/contracts/`.

1. Change the model, bump its `VERSION`, and for a file contract also its `schema_version`
   (`Literal[N]`). Add an upgrade step N-1 -> N to `UPGRADES`; older files are upgraded in
   memory when read and are never rewritten for it.
2. `python -m vienna_daily.devtools.contract_schemas --write` adds the new snapshot. It never
   overwrites one, and old snapshots stay.
3. Add a sample file of the new version to `tests/contracts/fixtures/`. Existing fixtures are
   permanent: never edit or delete one.
4. CHANGELOG line. A model that changes without a version bump fails `test_contracts.py`
   (and CI).

Updating pydantic (pinned to its minor version) can change the generated schemas without any
contract change: regenerate the snapshots in that update PR, with no version bump.

## Change a database schema

Schemas are numbered SQL files (docs/adr/0003, amended by 0006): `vienna_daily/content/migrations/` for
`content.db`, `vienna_daily/ingest/migrations/` for `clips.db`. Never edit an existing file.

1. Add the next file, e.g. `0002_add_scene_count.sql` (plain SQL; no BEGIN/COMMIT, the runner
   wraps each file in a transaction and sets `PRAGMA user_version`).
2. Add a test that migrates a database at the previous version, with rows, to the new version
   and checks every old row is unchanged (`table_checksums` before and after).
3. Before merging, run `python -m vienna_daily.devtools.migrate_db` (a dry run on copies of
   the real databases: versions, row counts, checksums) and put its output in the PR.
4. After merging, stop every run and use `python -m vienna_daily.devtools.migrate_db --apply`
   to migrate the real files. Every migration of an existing database first writes a verified
   backup to `paths.backup_dir`. A database newer than the code, or with a schema that differs
   from what its migrations build, is refused.

**Precious databases never migrate on open.** A database in `data/store` (`content.db`) is
defined with `auto_migrate=False`. A normal run that finds it outdated stops with "run
migrate_db --apply first" and changes nothing. Only rebuildable databases in `data/work`
(`clips.db`) migrate when opened, with a backup first. A new database in `data/store` must also
be defined with `auto_migrate=False`.

How a migration runs: under the database's write lock, the version is read, the schema must
equal the schema of that version (else refused, nothing changed, no backup), a verified backup
is written, then all missing steps run in ONE transaction, each followed by a schema check;
any failure rolls everything back. Migration files must end every statement with `;` (checked
when the files load). `paths.backup_dir` must be a folder only your user account can change:
backups are written with exclusive creates, but a folder other accounts can rename entries in
is not a safe place for the only copy of precious data.

## Restore a database backup

Each migration backup is a folder `<paths.backup_dir>/<db>-v<version>-<timestamp>/`; a backup
made at any other time (`python -m vienna_daily.devtools.backup_db`, or the menu's backup item)
is `<paths.backup_dir>/db-<db>-<timestamp>/`. Both hold the database file and a `SHA256SUMS`
file. Restoring never overwrites anything:

1. **Restore to a copy and check it.** The destination must not exist yet:

       .venv\Scripts\python.exe -m vienna_daily.devtools.restore_db ^
           D:\ViennaDaily-backups\content-v0-<timestamp>\content.db ^
           D:\ViennaDaily-restore\content.db ^
           --compare <a database it must equal, e.g. an earlier backup>

   The tool first checks the backup against `SHA256SUMS`. It then copies the backup with an
   exclusive create, verifies the copy, and opens it read-only. It prints the schema version,
   the integrity check result, and the row count and SHA-256 of each table. With `--compare`, it
   exits 1 on any difference.
2. **Put it back (only if needed).** Stop every run first.
   - Rename the live file aside, together with any `-wal`/`-shm`/`-journal` files. Keep them,
     e.g. as `content.db.replaced-<timestamp>`.
   - Run the same command with the live path as the destination, e.g.
     `data\store\content.db`.
   - Check out the code version that matches the restored schema version. Newer code refuses
     an older `content.db` until `migrate_db --apply` runs again.

A restore drill was run before the first real migration (PR #6). The drill restored each
migration backup to a copy and compared it with the Checkpoint A backup. Both were identical.

## Roll back a release

Releases are git tags `vX.Y.Z` (semantic versioning, notes in `CHANGELOG.md`). One command
rolls the CODE back to a release; data is never touched:

    .venv\Scripts\python.exe -m vienna_daily.devtools.rollback v0.2.0            # plan + checks
    .venv\Scripts\python.exe -m vienna_daily.devtools.rollback v0.2.0 --apply    # roll back

- The plan (default) changes nothing. It shows the tag's commit, the lock file it installs
  from and, for each database, its schema version against the newest version the code at the
  tag knows (counted from the tag's `migrations/` files).
- `--apply` runs `git switch --detach <tag>`, then reinstalls `.venv` from the tag's own lock
  file (`requirements.txt`, or `requirements.lock` before item 8). It prints how to return.
- It refuses, and changes nothing, if the tag is not `vX.Y.Z` or does not exist, if tracked
  files have uncommitted changes, or if **a database is newer than the code at the tag**. Old
  code must never open a schema it does not know.
  - A `data/store` database (precious): restore a backup made before that migration
    ("Restore a database backup" above), then run the rollback again.
  - `clips.db` (`data/work`, rebuildable): move it aside by hand; the old code rebuilds it.
- Back to the latest code: `git switch main`, then
  `.venv\Scripts\python.exe -m pip install -c requirements.txt -e ".[dev]"`.
- It switches the main checkout: stop every run first. Long jobs run in their own worktree
  (CONTRIBUTING.md) and are not affected.
- Run it with the project's `.venv` Python (it refuses `--apply` otherwise). `pip -c` does not
  remove packages the tag's lock does not list; they stay installed and unused.
- The schema check is deliberately strict: a database the old code never opens still blocks
  (e.g. `publish.db` for a release without publishing).
- It checks the databases where TODAY's `config/settings.yaml` puts them. If a release moved
  a database (the tag's settings name another folder), check that folder by hand first.
- Git removes tracked files the tag does not have, e.g. `data/store/.gitkeep` (and the folder,
  if it is otherwise empty). Untracked data files are never touched.
- Run manifests are not checked: code older than the proxy performance PR (#21, e.g.
  v0.2.0) reads only run_manifest v1 and refuses the v2 manifests newer runs wrote ("newer
  ... update the code"). Nothing in the pipeline reads them back; the files stay as they are.
- v0.1.0 predates `data/store` and the migrations (it keeps content.db in `data/work`), so
  the tool refuses it with today's data. v0.2.0 is the first release it can return to.

## Dependency updates (Dependabot)

`requirements.txt` is the lock: `pip freeze --exclude-editable` output, exact `==` pins, no
hashes (README, "Update the lock file"). `pyproject.toml` holds the allowed ranges. CI and
every clone install with `pip install -c requirements.txt -e ".[dev]"`.

Dependabot (`.github/dependabot.yml`) checks every Monday:

- **pip**: rewrites pins in `requirements.txt`; changes a `pyproject.toml` range only when a
  new pin falls outside it. Minor and patch updates come as one grouped PR; each major
  update is its own PR.
- **github-actions**: one grouped PR for the actions in `.github/workflows/`.
- At most 2 open PRs per ecosystem.

**Rule: no auto-merge.** Branch protection is not available on our plan, so nothing merges
automatically. A Dependabot PR is merged only by the maintainer (Claude, on the lead's
instruction), by hand, after its CI is green, **one at a time**: merge one, let CI on main
go green, then rebase the next one (`@dependabot rebase`) and wait for its CI again. A red PR
is not merged; it is fixed on its own branch or closed with the reason. After a merge,
reinstall in each clone: `pip install -c requirements.txt -e ".[dev]"`.

Dependabot bumps each pin on its own and does not re-resolve the whole set, so a bump can
clash with another pin. CI (Windows, pinned install) is the check for that. A clashing PR is
closed with the reason, and an `ignore` rule in `.github/dependabot.yml` (with a comment:
why, and when to remove it) stops it from coming back. Current rule: tenacity >=9.2.0
(google-genai 3.7.0 needs <9.2.0).

## Data folders: precious vs rebuildable

| Folder (`config/settings.yaml`) | Holds | Rule |
|---|---|---|
| `paths.store_dir` (`data/store`) | **Precious**, cannot be rebuilt: `content.db`, `content/` (approved facts and their audit trail), `runs/` (run manifests, create-only) | Never deleted, moved or replaced without a verified backup outside the project first |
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
