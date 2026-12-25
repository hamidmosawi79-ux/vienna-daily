# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Every release has a git tag `vX.Y.Z`.

## [Unreleased]

### Changed

- The text of the videos is now two short lines at a time (English white, Persian gold below it) in
  one box of fixed size and place, changing like subtitles, instead of the whole fact in large
  white boxes. The wording is unchanged and complete; breaks fall at pauses, not inside phrases.
  The fixed title is no longer drawn. Style: `captions` in config/brand.yaml (version 2).

### Added

- Publishers for Facebook (Page Reel for 9:16, Page video for 16:9; unpublished by default),
  Instagram (Reels; public at once, the API has no draft) and TikTok (to the account's inbox by
  default, or direct), through the official APIs with local files. One-time set-up:
  `devtools.meta_auth`, `devtools.tiktok_auth`. A request whose outcome is unknown after it may
  have published is recorded as needs_review and never repeated. Tested against fakes only.
- Menu: publish one approved output (a dry run, or a real upload after typing PUBLISH).
- `enabled` in config/privacy.yaml (version 7) switches the privacy blur on or off. The lead
  set it to **off** on 2026-12-24 until the first videos were watched: the render then
  pixelates nothing and needs no privacy proof, and the review package says
  "Privacy blur: OFF". Older config files keep the blur on.
- `python -m vienna_daily.render --platform` can be repeated to render several platforms in
  one run.
- Stage 8 publishing: `python -m vienna_daily.publish --plan PLAN` publishes one approved
  output (a dry run unless dry_run is false, real_publish is on and `--confirm PUBLISH` is
  given; secrets are read only for a real upload). The YouTube publisher plugin (official
  Data API v3, resumable upload with resume after a dropped link, private by default,
  YouTube's text limits checked before any request), `devtools.youtube_auth` (one-time
  OAuth with PKCE; the refresh token goes to the Windows Credential Manager, never shown),
  and doctor lines for each enabled publisher's credentials (names only).
- `python -m vienna_daily.pipeline --date D` (and menu: Health): where one date stands,
  read only: footage, Daily Fact, shot plan, privacy proof, render, review, publish, each
  DONE / LEAD (waiting for the lead) / TODO / WAIT, with the exact next command.
- Stage 7c video chain (`render/chain.py`): per shot the source is read once at 29.97 fps in
  its output windows, pixelated first (detection every 2nd frame, areas held between), then
  cut, scaled and encoded per profile (h264_qsv, else libx264) and joined by stream copy;
  sections of 6 shots with a 0.5 s dip to black between them (`video:` in render.yaml).
  HDR sources are refused (no tone mapping yet).
- Stage 6: supersede an approved shot plan (`scenes --date D --supersede PLAN --reason ...`):
  the new plan is a draft with a create-only ShotPlanSupersede record; the old plan stops
  counting only when the new one is approved, and stays readable and unchanged. Render
  refuses a superseded plan.
- Stage 6: people close to the camera (YOLOX-s on the proxies, height in the output) lower a
  shot's score from `people.close_px` and exclude it from `people.exclude_px`
  (config/scenes.yaml); clip notes count both. Analysis cache version 7 (re-analysis).
- Stage 7b privacy blur: face, plate, person and vehicle detection (YuNet, LPD-YuNet,
  YOLOX-s, all OpenCV Zoo), irreversible pixelation inside the output windows only, the
  blind labelled check set with recall per plan / extra / all frames (`render.checkset`),
  and the lead's proof sheet per plan (`render.proof`). docs/MODELS.md: model licences,
  training data and the known face-recall limit.

### Fixed

- Render: the video bitrate target is 11M (was 12M, the same as maxrate). Quick Sync passes its
  target by about 5 % on detailed shots, so an unblurred video failed the QA bitrate gate.
- Final render: the sound of every shot is cut to the shot's whole output frames, so it no
  longer runs ahead of the picture (0.18 s over 30 shots); a failed QA names the reason.
- Privacy proof: a full run no longer fails while writing proof.json (numpy values from the
  face detector), and a stopped run goes on with the shots it has not finished.

## [0.3.0] - 2026-12-07

Stage 6 (scenes) complete: shot plans from the footage, the contact sheet, the lead's
approval. First approved plan: shot-plan-2026-12-07-02 (test footage, 30 shots + 9 vertical).
Third rollback point. Nothing is published (`dry_run: true`, flag `real_publish` off).

### Added

- Stage 6 review fixes (2026-12-07): the lead's rejected clip ranges (`scenes --reject-range`,
  ShotReject v1 files in data/store/shot_rejects/, backed up and restored with the store
  files, a note on the sheet, never picked again); near-duplicate shots skipped by a 16x16
  difference hash of the usable area (`similar.min_look_distance`, analysis cache v6).
- Stage 6 fixes (2026-12-07, #35-#38): exposure on the proxies' raw luma (crushed / blown
  shares in the colour range; penalty from 0.5 %, a shot above 2 % blown or 5 % crushed is
  not used; no correction); day / night per clip from the capture time and Vienna's
  sunrise / sunset (+-30 min), one time of day per plan (default day), ShotPlan v2 records
  it; calibrated score spread (`scoring.calibration`); `crop.center_bias` 1.0; at most 25 %
  of a plan's shots from one clip (`variety.max_clip_share`), shots per clip in the summary.

- Footage source: one standalone folder, `E:\used` (`config/ingest.yaml`); the old
  project's folder is no longer used. README "Adding footage": copy (never move) into a new
  date subfolder, then scan and proxies. Test: footage copied into a date subfolder gets new
  rows, the old rows are kept as missing, with no errors.
- Stage 6e: the contact sheet (`scenes/sheet.py`, PNG in `data/output/shot_plans/`): one
  tile per shot with its middle frame, the usable area (outside darkened, yellow border), the
  16:9 (green) and 9:16 (cyan) windows and the centre tick, offsets, the 9:16 upscale factor
  when above 1.0, close-up faces, profiles and clip notes; the header gives the profile
  lengths, the warnings and the offset report (per orientation: centred, shifted left/right,
  bands 2-10 / 10-25 / >25 %, the largest). `python -m vienna_daily.scenes` gains
  `--approve/--reject PLAN [--note]`, `--sheet PLAN` and `--test-crop PLAN --shot ID
  [--seconds 10]` (`scenes/preview.py`: the 9:16 window cut from the source after a
  fingerprint check, lanczos to 1080x1920, H.264 to `data/output/test_crops/`). A dry run
  writes its sheet as `dry-run-<date>.png`.
- Stage 6d: `scenes/plan.py` and `python -m vienna_daily.scenes --date YYYY-MM-DD
  [--dry-run]`. Deterministic greedy selection by score: no overlap, at least 20 s between
  picks from one clip, at most 2 shots from one clip in a row, nothing that overlaps an
  APPROVED plan within 30 days of the date. long_16x9 fills to the middle of 150-210 s,
  vertical_9x16 takes the best 9:16-capable of those shots (45-60 s); too little footage
  gives no plan. Every clip reports its unused footage; the plan warns below 7 plans. Plans
  are written create-only as drafts to `data/store/shot_plans/shot-plan-<date>-<nn>.json`; a
  new plan for a date is refused while one is approved or undecided. Drafts never block
  each other: approving (`plan.decide`) re-checks every shot against all approved plans
  within 30 days, before or after, and refuses with the overlapping shots and dates. History
  is matched by clip fingerprint. Runs under the heavy-job lock.
- Crop placement (lead's review of 6b/6c): a centre prior. A window's position scores its
  share of the shot's edges, minus `crop.fast_motion_penalty` (1.0) x the fast
  motion it holds (roadside objects rushing past, blurred), minus `crop.center_bias` (0.5) x its
  distance from the centre; it leaves the centre only when one side clearly holds more
  detail. The analysis keeps separate edge and fast-motion profiles (cache layout 3,
  ANALYSIS_VERSION 3).
- Stage 6c: `scenes/framing.py`, the face penalty and the crop windows of a candidate.
  YuNet looks for faces in every sampled frame (usable area only); the largest face's share
  decides: up to 0.02 no penalty, from 0.08 the shot is excluded, a linear penalty between.
  Crop windows are in upright source pixels inside the usable area, fixed per shot, placed
  where the candidate's edges and motion are (a 64-column energy profile per sample): 16:9
  never upscales (a usable area under 1080 rows is excluded), 9:16 may upscale up to
  `crop.max_upscale_9x16` (1.26) and keeps its factor for the flag; 1080p sources are 16:9
  only. The analysis now samples colour frames (still converted before the crop); cache
  layout 2 and ANALYSIS_VERSION 2 (old cache entries are rebuilt).
- Stage 6b: `scenes/analysis.py`, shot candidates (scene cuts, plus 6 s windows every 2 s
  in long runs; nothing crosses a cut) and raw measures from the 540p proxies, inside the
  usable area: sharpness, brightness, clipped share and motion at 2 fps, and EBU R128
  momentary loudness. Raw measures are cached per clip in `<work_dir>/scenes/` keyed by the
  analysis / numpy / OpenCV / model versions, sample rate, scene threshold, usable area and
  the proxy file; candidates and 0..1 scores are derived from the cache each time.

- Launcher menu for Hamid: `vienna.bat` starts `python -m vienna_daily.devtools.menu`
  (numbered, grouped tasks; each shows its command and exit code; typed confirmations for
  risky ones; one heavy job at a time via the shared job lock (below) and publish.lock;
  update only on a clean main; restore only into a new folder; desktop shortcut on request).
  `daily_fact --pending` lists the drafts waiting for review.
- `devtools/backup_db`: verified backup of content.db, publish.db and clips.db at any time
  (read-only source; integrity and row checksums; SHA256SUMS; create-only). The menu's backup,
  and the backup before rollback / migrate apply, now take files AND databases.
- Shared heavy-job lock (`core/job_lock`, `menu-job.lock` in the repository's `.git` folder,
  shared by all worktrees): the menu, `ingest --scan` and every run_detached job take it; a
  child joins its parent's lock (token in the environment) and keeps it running if the parent
  is killed; holders are recorded with their process start time (no pid-reuse mix-ups). A stale lock is reported, never silently removed; `python -m
  vienna_daily.core.job_lock status|clear|run` and a menu item clear it (stale only, typed
  CLEAR). run_detached refuses a commit without the lock module. `pid_alive` moved to
  core/job_lock (publish.lock imports it).
- backup_db review fixes: one read snapshot for the whole backup (no live integrity check that
  holds a lock); a missing data folder or no database at all is an error; the menu backup runs
  both parts even if one fails and says the backup is NOT complete; unfinished
  `.incomplete` backup folders are not listed.

- Stage 6a: contract `shot_plan` v1 (plus `shot_plan_decision`), `config/scenes.yaml`
  (look-back, analysis, scoring, faces, variety, `crop.max_upscale_9x16` 1.26, usable-area
  rules by file name), the YuNet face model (`assets/models`, MIT, checked by SHA-256), new
  dependencies numpy and opencv-python-headless, and `docs/FOOTAGE.md`.

### Changed

- Faster proxies: at most `proxy.max_fps` (30) frames per second (119.88 / 59.94 fps sources
  become 29.97), and hardware decode (`proxy.hwaccel`: auto times the real proxy pipeline on
  the CPU and d3d11va / qsv / cuda / d3d12va once per run and uses the fastest; qsv also
  scales on the GPU, and turns 180-degree clips there; the CPU is the fallback for any clip).
  Rebuilt proxies say why.
  `config/ingest.yaml` is config_version 3; older files get the defaults. Existing proxies
  above 30 fps count as outdated and are rebuilt by the next proxy run.
- Run manifests are contract `run_manifest` v2: a `details` section (ingest: the decode
  choice, its sample timings and each clip's decoder). v1 manifests still read.
- `python -m vienna_daily.devtools.proxy_benchmark`: before/after proxy timings on the first
  seconds of real clips, with an estimate for a full rebuild.

- Proxy encodes (Stage 5.6) have no wall-clock timeout any more: ffmpeg reports progress
  (`-progress pipe:1`) and is stopped only after `proxy.stall_minutes` (new in
  `config/ingest.yaml`, config_version 2, default 10) without progress. A PC sleep restarts
  the stall timer instead of failing the encode. Version-1 files get the default.

## [0.2.0] - 2026-12-06

Stage 5.5 (foundations) complete: every item of docs/PLAN.md is done. Second rollback point.
Nothing is published (`dry_run: true`, flag `real_publish` off).

After updating a clone: `pip install -c requirements.txt -e ".[dev]"` (the lock was renamed).

### Added

- Run manifests (Stage 5.5 item 7a): contract `run_manifest` v1 and `core/run_manifest.py`;
  every `ingest --scan` writes `data/work/runs/ingest_<started>_<id>.json` (commit, config
  hashes, contract and DB versions, tool versions, inputs, outputs, counts, status).
- Daily Fact run manifests (Stage 5.5 item 7b): `daily_fact --date` records a create-only
  manifest in `data/store/runs/daily_fact/` (fact JSON and content.db written exactly as
  before). `python -m vienna_daily.devtools.store_files backup|restore`: verified backup and
  create-only restore of `data/store/runs` and `content/`.
- One-command rollback (Stage 5.5 item 9b): `python -m vienna_daily.devtools.rollback <tag>`
  shows the plan and checks; `--apply` switches to the tag and reinstalls from its lock file.
  Refuses if a database is newer than the tag's code (docs/EXTENDING.md).
- Dependabot (Stage 5.5 item 8): weekly grouped updates for pip and GitHub Actions, at most
  2 open PRs each, merged by hand one at a time after green CI (docs/EXTENDING.md).
  The lock file is renamed `requirements.lock` -> `requirements.txt` (Dependabot does not
  read `.lock`); install with `pip install -c requirements.txt -e ".[dev]"`.
- Feature flags (Stage 5.5 item 6): `config/flags.yaml` is the one place that switches
  capabilities on. Every flag is off unless set to `true`; only flags listed in
  `vienna_daily/core/flags.py` (`FLAGS`) are allowed; `doctor` lists the flags that are on.
- Publish lock: `data/store/publish.lock` is held for the whole real publish run. A second
  run is refused ("Another publish is running", naming the process). A lock left by a crash
  is reported as stale (with what to check) and never removed automatically. `doctor` shows
  the lock state. STATUS.md lists the accepted known limits of publishing.
- Render profiles and publish core (Stage 5.5 item 2b):
  - `config/render.yaml` (contract `RenderProfile`): `long_16x9` 1920x1080 and
    `vertical_9x16` 1080x1920; H.264 High, yuv420p, 30 fps constant, 12M (maxrate 12M,
    bufsize 24M), AAC 48 kHz stereo 192k, MP4 + faststart. `edit/profiles.py` gives the
    ffmpeg options and an ffprobe gate (`verify_output`: also square pixels, the MP4 brand
    and the duration range), tested on a real encode of every profile. CI installs ffmpeg
    9.1.0 and requires these tests to run.
  - Publishing is off by default: a real publish needs `dry_run: false` (settings.yaml) AND
    `real_publish: true` (new `config/publish.yaml`). Otherwise no publisher is called.
  - `Publisher` plugin interface (version 1) and contracts `PublishJob`, `PublishReceipt`,
    `PublishResult`, `PublishRecord`. No platform yet (Stage 8).
  - Duplicate guard: key = video SHA-256 + platform + profile in the new
    `data/store/publish.db` (own migrations, never auto-migrated, created by the first real
    publish). Succeeded keys are skipped; aborted or failed attempts may run again; an
    upload with an invalid receipt or a file changed meanwhile becomes `needs_review` and is
    never retried automatically.
  - Credentials only from `.env` or the Windows Credential Manager (`keyring`, new pinned
    dependency with 5 transitive pins); never in YAML (credential-like plugin settings are
    refused), never in logs, errors or publish.db.
  - `doctor` checks render.yaml, publish.yaml, whether real publishing is on, and
    publish.db; `migrate_db` covers publish.db.
- Plugin registry (Stage 5.5 item 2a, docs/adr/0005):
  - `vienna_daily/plugins/protocols.py`: typed Protocols with an interface version each
    (FactSource 1, OverlayTemplate 1). Every plugin class declares `name`,
    `interface_version` and `settings_model` (pydantic).
  - `config/plugins.yaml` (config_version 1) lists the plugins and the active one per kind.
    `registry.load_plugins()` checks it at start-up and fails fast: module only under
    `vienna_daily.plugins.`, class shape, interface version, settings. Disabled entries are
    never imported; a new entry is off unless `enabled: true`.
  - Built-in plugins `gemini_daily` (wraps DailyFactMaker) and `default` (the brand's
    overlay). `daily_fact` now gets its fact source and preview overlay from the registry;
    behaviour unchanged, and a broken plugins.yaml stops it before any API call.
  - `doctor` checks plugins.yaml too.
  - New contract `OverlayText` (snapshot `docs/contracts/overlay_text.v1.schema.json`).
  - Conformance tests per kind (`tests/plugins/test_conformance_*.py`) run every entry of
    plugins.yaml plus a test dummy that registers through a test plugins.yaml.
- External services and `doctor` (Stage 5.5 item 5):
  - `python -m vienna_daily.devtools.doctor`: read-only machine check. It covers the config
    files, the ffmpeg/ffprobe versions, the data and source folders, free disk space
    (`--min-free-gb`, default 20), `GEMINI_API_KEY` (never shown) and the database schema
    versions. Exit code 1 on any FAIL.
  - `vienna_daily/core/media_tools.py`: the one adapter that finds ffmpeg/ffprobe and reads
    their versions. Ingest no longer imports a private function from the overlay preview.
  - Unit tests never use the network: `tests/conftest.py` blocks socket connections and DNS
    in every test not marked `live`.
  - Recorded Gemini responses (`tests/fixtures/gemini`, written by
    `python -m vienna_daily.devtools.record_gemini`) are replayed in `test_content_recorded.py`.
- Stage contracts (Stage 5.5 item 1, docs/adr/0004): frozen pydantic models in
  `vienna_daily/contracts/` for the fact file (`schema_version` 1; version-0 files are
  upgraded in memory), content.db fact rows, clips.db rows and media info, validated at both
  ends of every boundary. JSON Schema snapshots in `docs/contracts/`, checked by tests
  (`python -m vienna_daily.devtools.contract_schemas`). pydantic is a direct dependency
  (pinned to 2.14.x).
- Approval bound to content (Stage 5.5 item 1b, ADR 0004): approving stores the SHA-256 of
  the fact's canonical content (`approved_sha256`, content.db migration 0002, applied only by
  `migrate_db --apply`). `FactStore.approved(day, content_dir)` returns the approved fact
  file and refuses it (`ApprovalError`) if the file or the database row changed after
  approval; `approved_overlay_spec` (the render entry point) uses only that. Review refuses
  when content.db and the fact file differ.
  Review can approve or reject again an approved fact whose approval is no longer valid;
  `FactStore.add()` stores drafts only; the review screen also shows the research answer.
  Re-approving CHANGED content first re-runs the content gates (`DailyFactMaker.recheck`:
  whitespace, text and number rules, length, repeat check, a fresh 4.1 verification, layout
  fit); the old row goes to facts_history in the same transaction. The on-screen source then
  comes from the fresh verification only. Unchanged content is re-hashed without the gates.
- Docs (Stage 5.5 item 10): `docs/adr/` (ADR 0001-0003 and a template), `docs/EXTENDING.md`,
  `docs/BACKLOG.md`.
- Config (Stage 5.5 item 3): every `config/*.yaml` has `config_version` and rejects unknown keys;
  files without a version (version 0) are migrated in memory with a warning.
- `paths.store_dir` (`data/store`) for precious data (`content.db`, `content/`); `data/work`
  holds rebuildable data only. `vienna_daily.core.safe_files` (backup first, per-file moves,
  SHA-256 verified, never overwrite) and `python -m vienna_daily.devtools.move_store`
  (dry run by default).
- Database migrations (Stage 5.5 item 4): numbered SQL files per database, version in
  `PRAGMA user_version`, a verified backup before migrating an existing database, the schema
  checked after every migration; pre-migration databases are adopted as version 1 only if
  they match the baseline exactly. `python -m vienna_daily.devtools.migrate_db` (dry run on
  copies by default). Optional `paths.backup_dir` (default `<project>-backups`).
- Precious databases (`content.db` in data/store) never migrate on open: a normal run stops
  with "run migrate_db --apply first". Only rebuildable databases (`clips.db`) migrate on open.
- `python -m vienna_daily.devtools.restore_db BACKUP DEST [--compare REF]`: restores a
  database backup to a new location (never overwrites), verified against SHA256SUMS, opened
  read-only and compared row by row; the procedure is in docs/EXTENDING.md.

### Removed

- The ad-hoc `ALTER TABLE` code in `FactStore` and `ClipIndex` (replaced by migrations).
- `paths.raw_dir` (never used); `Paths.ensure()` now creates output folders only.

### Changed

- Every config file is read as strict YAML: only `true` / `false` are booleans (`yes`, `no`,
  `on`, `off`, ... are refused with file, line and key), and a key given twice is refused.
- `SHA256SUMS` in backups is written with LF line ends on Windows too, so a plain
  `sha256sum -c` works; older CRLF files still verify.
- The real-publish switch is now the feature flag `real_publish` in `config/flags.yaml`;
  `config/publish.yaml` is removed (it held only that switch). A real publish still also
  needs `dry_run: false`.
- `config/content.yaml` is `config_version` 2: the Gemini API version is the setting
  `api_version` (v1beta), no longer hard-coded. Version-1 files are read as v1beta.
- New fact files are written as `fact_file` v1: `schema_version` first, `approved_at` and
  `rejected_at` always present (empty until a review).

- The content CLI reads and writes facts in `paths.store_dir` and refuses to run while
  `content.db` or `content/` is still in `paths.work_dir`.

- The pre-commit-hooks checks (check-yaml, end-of-file-fixer, trailing-whitespace,
  check-added-large-files, detect-private-key, check-merge-conflict) run as local
  `.venv` `python -m pre_commit_hooks.<module>` hooks: Smart App Control blocked their
  `.exe` launchers and refused commits. `pre-commit-hooks` is a dev dependency (locked
  6.0.0, with `ruamel.yaml` 0.19.1); a test keeps the config in this form.

## [0.1.0] - 2026-12-02

Baseline release and first rollback point: Stages 0–5. Nothing is published (`dry_run: true`).

### Added

- **Stage 0:** project plan approved (now `docs/PLAN.md`).
- **Stage 1:** repository skeleton and core: typed read-only config (`config/settings.yaml` +
  `.env`), logging, project paths, `dry_run` defaulting to true.
- **Stage 1-c:** quality gates: ruff, mypy (strict), pytest with coverage ≥ 90%, pre-commit
  hooks with secret scanning, CI on Windows, `requirements.lock`.
- **Stage 1-d:** project moved to the SSD (`D:\ViennaDaily`).
- **Stage 2:** inventory of the old project (`docs/old_project_inventory.md`).
- **Stage 3 / 3-b:** brand assets and the bilingual (English + Persian, RTL) overlay.
- **Stage 4:** Daily Fact content: grounded Gemini research, styled bilingual writing, fact
  store and CLI.
- **Stage 4.1:** fact verification gate (a separate grounded call must answer SUPPORTED).
- **Stage 4.2:** Persian must contain exactly the English numbers; non-draft facts are never
  replaced.
- **Stage 4.3:** audit trail in the fact database; rejected attempts are logged; per-model
  thinking level.
- **Stage 4.4:** content safety rules and the human approval gate (`--approve` / `--reject`);
  later stages may use approved facts only.
- **Stage 4.5:** number and ranking rule fixes.
- **Stage 5:** read-only ingest of source footage into `data/work/clips.db` and 540p proxies,
  with per-clip proxy status (ok / failed / skipped + reason), a summary and non-zero exit
  on any failure (`--allow-partial`), a single source path in `config/ingest.yaml`, clips
  that leave the source kept as `missing` (`--prune` deletes), an empty or missing source
  refused, and the git SHA printed and logged on every run.
- Pull requests only: `CONTRIBUTING.md` and a local pre-push hook that refuses pushes to `main`.
- `vienna_daily.devtools.run_detached`: long jobs run in their own git worktree, detached from
  the session (WMI), with sleep blocked and a UTF-8 log that records the commit SHA.

### Fixed

- **Stage 5:** a proxy run stopped mid-encode no longer leaves a half-written
  `.partial.mp4` behind and is recorded as failed in `clips.db`.
- **Stage 5:** the logged code version ignores `GIT_*` variables inherited from a git hook
  (it reported the wrong repository's commit; PR #3).

[Unreleased]: https://github.com/hamidmosawi79-ux/vienna-daily/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/hamidmosawi79-ux/vienna-daily/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hamidmosawi79-ux/vienna-daily/releases/tag/v0.1.0
