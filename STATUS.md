# STATUS
Plan: see docs/PLAN.md.
Project path: D:\ViennaDaily (SSD). Ingest (Stage 5) reads the one source folder in
config/ingest.yaml, read only: D:\DShorts_Core\assets\dji_raw.
Data: data\store = PRECIOUS (content.db, content\: facts, cannot be rebuilt); data\work =
rebuildable only (clips.db, proxies). Rules: docs/EXTENDING.md ("Data folders"). Backups
outside the repo: D:\ViennaDaily-backups.
Workflow: feature branch + PR, merge on green CI (CONTRIBUTING.md). Long-running jobs run in
their own git worktree and log the commit SHA.

## Done
- Stage 0: plan approved
- Stage 1: repo + skeleton + core
- Stage 1-c: quality gates
- Stage 1-d: moved to SSD + review fixes
- Stage 2: old project inventory (docs/old_project_inventory.md)
- Stage 3: brand assets + overlay
- Stage 3-b: overlay refinements
- Stage 4: Daily Fact content (vienna_daily/content: Gemini wrapper, grounded research +
  styled bilingual writing, fact store, CLI). First real draft: 2026-12-02 (transport/trams).
  - Known limit: topics recur every 40 days; expand topics/angles later.
- Stage 4.1: fact verification gate (a separate short grounded call must answer SUPPORTED,
  with sources, for the final English; stored as "verification" in the fact JSON).
  2026-12-02 rerun: trams fact rejected (CONTRADICTED: 29 lines, not 28); U-Bahn colours
  fact verified.
- Stage 4.2: review fixes. Store refuses to replace a non-draft fact (CLI checks before any
  API call; JSON is written only after the store accepts). Persian must contain exactly the
  English numbers (digits/separators normalised) and no links. On-screen source is the first
  resolved source.
- Stage 4.3: audit trail in DB (research_answer + verification columns; older databases are
  migrated on open), rejected attempts log their English candidate, per-model thinking level
  (gemini-3.5-flash: low; one real run: ~70% fewer tokens per accepted fact, still verified).
- Stage 4.4: content safety + approval. No ranking words (even as idioms); each number keeps
  what it measures; at most 2 numbers per fact. Verify runs on a different model first
  (gemini-2.5-flash; API pinned to v1beta, the SDK default v1 refuses search for 2.5), checks
  what numbers describe and time words, and must answer with exactly one verdict word.
  official_source recorded; official sources preferred on screen. Human gate:
  --approve / --reject (drafts only); later stages may use only status "approved".
  Rejected facts can be remade (old row kept in facts_history); approved facts are protected.
  Connection errors: 1 retry per model.
  - Known limit: verify can answer SUPPORTED to false claims (seen 3 times); human approval
    is required before any use.
- Stage 4.5: line names not counted as numbers; 'most'/'least' allowed
- Stage 5: ingest + clip index (vienna_daily/ingest; PR #1). Read-only scan of the one source
  folder into data/work/clips.db (media info, 10-bit/HDR/4K flags, no GPS) and 540p proxies
  in data/work/proxies. Per-clip proxy status ok / failed / skipped + reason; summary; exit 1
  on any failure unless --allow-partial. Clips no longer in the source are marked "missing"
  (row kept; --prune deletes); an empty or missing source folder aborts and changes nothing.
  - Proxy ROOT CAUSE (first real run, 2026-12-01 23:51): 0 of 3 proxies were made, not 1.
    The run was stopped from outside about 150 s into the first encode (no proxy step logged;
    the last write to 9e90…partial.mp4 was at 23:53:59; that file had no moov atom). Each
    encode takes 12–60 min (4K 120 fps HEVC: ~2.2 s per source second), so clips 0010 and
    0011 were never started. The code made this invisible: the stop left the .partial.mp4
    behind and wrote nothing to clips.db, and the CLI printed no per-clip status.
  - Fix: an interrupted encode deletes its partial file and records the clip as failed
    ("interrupted"); stale partials are removed at the next run; every clip stores its proxy
    status + reason; the CLI prints a summary and exits non-zero on any failure. Regression
    tests failed before the fix. Review fixes (Qodo): OSError fails one clip only, proxy
    reused only if clips.db confirms it for the same size + mtime + fingerprint, odd ffprobe
    values are a per-file error, ingest no longer creates raw_dir.
  - WHO stopped the first run: the Claude Code session that started it. The run was that
    session's background task (started 23:51:29); the session ended at 23:54:00 (its last
    transcript event) and its background tasks were killed with it: the run log has only
    its "started" line (no exit/finished line) and the partial was last written 23:53:59.
    A second outside stop seen on 2026-12-02: the PC slept 07:59–09:58 during the next run
    (encode paused 2 h, then went on). Rule from now on: long jobs run detached from the
    session (own process started outside the session's process tree, sleep blocked while
    it runs, own log file that records the commit SHA), from their own git worktree.
    A third: the 2nd run's 0010 encode was failed as "timed out after 6144 s" although it was
    progressing: the wall-clock timeout counted the 2 h of sleep. (Its "exit code 0" was the
    outer wrapper's echo; ingest itself ended with exit=1 when its tree was killed.)
  - Final real run (detached, own worktree, log D:\ViennaDaily-wt\stage5-f9a6925.log):
    commit f9a69258b34cc6cb5199076b57d22ab6ad84c22f (dirty=False), 11:34–13:41 on
    2026-12-02. Stale 0011 partial removed; 0009 reused (present, valid); 0010 and 0011
    built from scratch and validated. Proxies: 3 ok, 0 failed, 0 skipped; no partials left;
    source check passed (and an independent size + mtime comparison); exit=0.
  - Sizes: "~45 GB" is the SOURCE footage (10.1 + 17.2 + 17.2 GB). Proxies (540p H.264
    CRF 28, total 423.7 MiB):
    | clip | source | proxy | encode time | speed |
    |---|---|---|---|---|
    | 0009 (33.5 min, 1080p 59.94 fps) | 9.4 GiB | 188.0 MiB | 697 s | 2.9x realtime |
    | 0010 (25.6 min, 4K 119.88 fps) | 16.0 GiB | 152.4 MiB | 3,720 s | 0.41x realtime |
    | 0011 (27.7 min, 4K 119.88 fps) | 16.0 GiB | 83.3 MiB | 3,857 s | 0.43x realtime |
  - CANONICAL DATA: D:\ViennaDaily\data\work\clips.db (+ data\work\proxies) is the one live
    clip index: the final run's validated copy, moved into place 2026-12-02 13:41; proxy paths
    refreshed by a short scan from the main checkout at f9a6925 (3 present, valid). The
    previous data/work is kept at D:\ViennaDaily-backups\work-before-v0.1.0-20261202-134146
    (old clips.db + the 0009 proxy + a stale partial). content.db and data\work\content (the
    Stage 4 fact store) stayed live in data\work (moved back unchanged, same SHA-256); since
    Stage 5.5 item 3 they live in data\store.
  - Known limits: 4K 120 fps proxies are slow (~0.42x realtime, decode-bound; ~3.9x with
    qsv since the proxy performance PR); a same-size
    edit in the middle of a file with its mtime restored is not detected (head + tail
    fingerprint).

- Stage 5.5 item 9a (PR #2): PRs only (pre-push guard that checks every ref, installed as
  a standalone copy; CONTRIBUTING.md), CHANGELOG.md (Keep a Changelog), and
  vienna_daily.devtools.run_detached for long jobs (WMI start outside the session, sleep
  blocked, empty stdin, no inherited GIT_* variables, UTF-8 log with the commit SHA).
  - Incident while building it (2026-12-02 10:11): a test's `git init` ran inside the
    commit hook with the hook's GIT_DIR / GIT_INDEX_FILE, staged a test file into the real
    index and set core.bare=true in .git/config. Found and repaired 13:42 (unstaged; core.bare
    set back to false); refs, reflogs and fsck were clean, no commit was affected. Fixed in
    code: tests and run_detached strip every GIT_* variable (test included).
- v0.1.0 tagged (f6dd53e), accepted by the lead as the baseline; GO for Stage 5.5 on
  2026-12-02.
- Stage 5.5 item 10 (PR #4): docs/adr (0001-0003), docs/EXTENDING.md, docs/BACKLOG.md.
- Stage 5.5 item 3: every config/*.yaml versioned (`config_version`) and strict (unknown keys
  are errors), version-0 migration; settings.yaml raw_dir removed and ensure() creates output
  folders only; precious data in data\store (paths.store_dir).
  - Real move 2026-12-02 14:44 (`move_store --apply`): content.db + content\ (6 files) from
    data\work to data\store. Backup first: D:\ViennaDaily-backups\store-move-20261202-144451
    (SHA256SUMS inside). All 6 SHA-256 equal before and after (independent check);
    content.db integrity_check ok; facts: 1 row (2026-12-02, draft; none approved yet).
  - E:\ViennaDaily-raw (empty, made by the old ensure() on 2026-12-01) is no longer used or
    created; left in place (outside the repo; can be deleted by hand).
- Stage 5.5 item 4 (PR #6, merged 5c9e001): numbered SQL migrations for content.db and
  clips.db (`PRAGMA user_version`, baseline 0001 = the real schema), a verified backup before
  migrating, one transaction with schema checks, `migrate_db` (dry run on copies / --apply),
  `restore_db`. Precious content.db never migrates on open (a normal run stops: "run
  migrate_db --apply first"); clips.db migrates on open.
  - Checkpoint A (approved by the lead): backup D:\ViennaDaily-backups\checkpoint-A-20261202-151737
    (content.db 1cfd497b…633cfc, clips.db 1ffcce9e…8a4781); dry run on copies unchanged.
  - Real migration 2026-12-02 16:53 from 5c9e001 (`migrate_db --apply`): both v0 -> v1, data
    unchanged (facts 1 row 87dcd16b…8969, facts_history 0, sqlite_sequence 1 row, clips 3 rows
    010e313f…08fc), integrity ok. Backups: D:\ViennaDaily-backups\content-v0-20261202-165358
    and clips-v0-20261202-165358 (SHA256SUMS inside). Independent check: old columns identical
    to checkpoint A. A second --apply changed nothing.
  - Restore drill with the real backups: restored to D:\ViennaDaily-restore-drill-20261202-165411
    (a copy location), both identical to checkpoint A. Procedure: docs/EXTENDING.md.
- Tooling: the six pre-commit-hooks checks run as local `.venv` `python -m` hooks (Smart App
  Control blocked their .exe launchers and refused commits). pre-commit-hooks 6.0.0 and
  ruamel.yaml 0.19.1 added to requirements.txt; no other pin changed. After merging, run
  `pip install -c requirements.txt -e ".[dev]"` in each clone's .venv.
- Chore (Claude tooling): `.claude/settings.json` denies Claude Read on caches, .venv,
  .serena, proxies, outputs, logs, LUTs and media/db files; `.serena/` git-ignored; CLAUDE.md
  gained a project map, commands and the planned output targets. No code changes.
- Chore (PR #14): logs/ readable by Claude again (removed from the deny list); CLAUDE.md
  rule 14: read logs only with `tail -n 200` or `grep`; hook install commands listed.
- Stage 5.5 item 1b (PR #11): approval bound to the content (SHA-256, content.db migration
  0002, ADR 0004). Re-approving changed content re-runs the content gates first. After the
  merge, content runs stopped until the real content.db was migrated to v2 (ADR 0006).
  - Migration 0002 applied 2026-12-05 (lead's go, run by the lead). Fresh backup first:
    D:\ViennaDaily-backups\before-apply-0002-20261205-222021 (content.db sha256
    0560fe5a…b36f, the same as on 2026-12-02; fact files copied; the copy opened read-only
    with the same row counts and table hashes). The dry run matched PR #11 exactly; the
    apply's own backup: content-v1-20261205-222410.
  - Result: content.db schema v2, integrity ok; facts 1 / facts_history 0 /
    sqlite_sequence 1 (all "unchanged"); new column approved_sha256 = '' (the one fact is
    a draft). clips.db stayed v1 (3 rows, unchanged). A second --apply changed nothing
    (same file sha256 b27aada0…, no new backup). `daily_fact --approve 2026-12-02`
    answered N works again ("No change."; db and fact file byte-identical).
- Chore: .gitignore also ignores credential files (credentials.json, token.json,
  client_secret*.json, *.key, *.pem), node_modules/ and *.mp4/*.mov anywhere. None was ever
  committed (full history checked).
- Stage 5.5 item 5: Gemini API version in config
  (content.yaml v2), ffmpeg/ffprobe adapter (core/media_tools.py), no network in unit tests
  (tests/conftest.py guard), recorded Gemini responses (devtools/record_gemini, replayed in
  tests), and `python -m vienna_daily.devtools.doctor` (read-only machine check; first run on
  this PC: 14 checks OK). Platforms are left to item 2 (publisher plugins).
- Stage 5.5 item 2a: plugin registry (docs/adr/0005). Protocols with interface versions
  (vienna_daily/plugins/protocols.py), config/plugins.yaml loaded and checked at start-up
  (registry.py, fails fast), built-in plugins gemini_daily (fact source) and default
  (overlay); daily_fact uses them with unchanged behaviour. New contract OverlayText.
  Conformance tests per kind plus a test dummy. Item 2b (render profiles, publish contracts,
  publish log in data/store/publish.db) follows.
- Stage 5.5 item 2b: render profiles (config/render.yaml: long_16x9 1920x1080, vertical_9x16
  1080x1920; H.264 High yuv420p 30 fps CFR 12M/maxrate 12M/bufsize 24M, AAC 48 kHz stereo
  192k, MP4 faststart) with an ffprobe gate tested on real encodes (CI installs ffmpeg).
  Publish core: off unless dry_run false AND real_publish true (now a flag); duplicate key
  (video sha256 + platform + profile) in data/store/publish.db (created by the first real
  publish, never auto-migrated); credentials only from .env or the Windows Credential
  Manager (keyring added to requirements.txt). Stage 8 creates local review packages only;
  official platform API adapters are not implemented. After
  merging, run `pip install -c requirements.txt -e ".[dev]"` in each clone's .venv.
- Publish lock: data/store/publish.lock is held for the whole real publish run; a second run
  is refused ("Another publish is running"); a lock left by a crash is reported as stale and
  never removed automatically. doctor shows the lock state.
- Stage 5.5 item 6: feature flags. config/flags.yaml is the one place; every flag is off
  unless set to true, only flags known in code (core/flags.py FLAGS) are allowed, and doctor
  lists the flags that are on. The real-publish switch is now the flag `real_publish`;
  config/publish.yaml is gone (it held only that switch). dry_run stays in settings.yaml.
- Strict YAML for every config file (2026-12-06): the flags.yaml reader (StrictLoader in
  core/config_schema.py) now reads settings, ingest, content, topics, plugins, render, brand
  and flags. Only the words true / false are booleans; yes / no / on / off / y / n / True ...
  are refused with the file, line and key named (`dry_run: off` was read as false = real
  publishing). A key given twice is refused. The committed config files read exactly as before.
- Stage 5.5 item 7a (2026-12-06): run manifests. contracts/run.py (run_manifest v1) and
  core/run_manifest.py (RunRecorder); every `ingest --scan` writes
  data/work/runs/ingest_<started>_<id>.json: commit, config hashes, contract and DB versions,
  ffprobe/ffmpeg versions, every source (size + mtime), clips.db (SHA-256), every proxy,
  counts and status (running / ok / partial / failed / interrupted). Re-runs stay idempotent
  and resume (tested). code_version moved from ingest/cli.py to core/run_manifest.py.
- Stage 5.5 item 7b (2026-12-06): `daily_fact --date` records a run manifest in
  data/store/runs/daily_fact/ (create-only: <name>.started.json at the start, <name>.json at
  the end; nothing there is ever overwritten, renamed or deleted). Fact JSON and content.db
  are written exactly as before (tested byte for byte / row for row). devtools/store_files:
  verified backup + create-only restore of data/store/runs and content/ (drill tested).
  No real Gemini call and no real write into data/store during development.
  First real backup: D:\ViennaDaily-backups\store-files-20261206-094828 (5 files, verified).
- SHA256SUMS LF-only (2026-12-06): safe_files writes SHA256SUMS with LF line ends on
  Windows too, so a plain `sha256sum -c` works. Readers still accept older CRLF files
  (tests use a CRLF backup; the real 2026-12-06 backup, CRLF and unchanged, was checked
  read only with read_sums + sha256: 5/5 OK).
- Repo moved (2026-12-05): primary repo github.com/hamidmosawi79-ux/vienna-daily (every
  branch and the v0.1.0 tag, SHAs verified). The old repo hamidmosawi77-max/vienna-daily is
  kept read-only (remote old-origin; PRs #1-#14 stay there) until the lead archives it.
  Actions on the new account started only after its first run; CI is green here. Branch
  protection is still unavailable (free plan, HTTP 403): the local pre-push guard stays.
- Stage 5.5 item 8 (2026-12-06): dependencies. The lock is renamed requirements.lock ->
  requirements.txt (Dependabot only reads *.txt/*.in); same content, same pip freeze
  recipe. Dependabot: pip + github-actions, weekly, grouped, max 2 open PRs each, no
  auto-merge (docs/EXTENDING.md "Dependency updates"). After merging, in each clone:
  `pip install -c requirements.txt -e ".[dev]"`.
- Stage 5.5 item 9b (2026-12-06): one-command rollback, devtools/rollback (plan by default,
  --apply: git switch --detach <tag> + reinstall from the tag's lock). Refuses a dirty tree, a
  non-release tag, and any database newer than the tag's code (store: restore a backup first;
  clips.db: rebuildable). Real dry run to v0.1.0 refuses (content.db v2, clips.db v1).
- Stage 5.6 (2026-12-06): proxy stall timeout. ingest/encode.py runs ffmpeg with
  `-progress pipe:1 -nostats` and fails only after proxy.stall_minutes (config/ingest.yaml
  v2, default 10, at least 1 enforced) with NO progress (out_time_us / total_size). No
  wall-clock limit. Two checks more than 60 s apart (the PC slept) restart the stall timer,
  logged. A stall sends "q", kills after 10 s, removes only the partial proxy, and names the
  clip and the last progress time. A finished proxy is still checked with ffprobe.
- Proxy performance (2026-12-06): config/ingest.yaml v3 adds proxy.max_fps (30: faster
  sources get an even fps step, 119.88/59.94 -> 29.97, before the scale) and proxy.hwaccel
  (auto: once per run, the real proxy pipeline is timed for 5 s of the most demanding clip on
  the CPU and every listed method (d3d11va, qsv, cuda, d3d12va); the fastest clean one wins).
  qsv keeps frames on the GPU (fps + vpp_qsv scale; a 180-degree clip, as all DJI clips are,
  is turned on the GPU and its tag cleared, like the CPU proxy; 90-degree clips use the CPU).
  A clip whose hardware encode or check fails is redone on the CPU; rebuilds and take-overs
  are printed. The run manifest (contract run_manifest v2: `details`) records the auto choice,
  its sample timings and each clip's decoder (and why the CPU took over). CPU and QSV proxies
  match (ffprobe fields identical; SSIM 0.966 DJI SDR, 0.985 synthetic HLG). HLG proxies stay
  8-bit HLG-tagged, not tone-mapped, on both paths (as before). devtools/proxy_benchmark
  times before/after on real clips (PR #21: 4K 0.44x -> 3.95x realtime with qsv).
- Proxy rebuild (2026-12-06, lead's OK): `ingest --scan --proxies` at 49b22ac (clean),
  detached, sleep blocked, 927 s, exit 0. 3 rebuilt (59.94/119.88 fps > 30), 0 failed, 0 CPU
  fallbacks, all decoded with qsv; every proxy passes the check (960x540, 29.97 fps, full
  duration, 8-bit, audio); spot frames upright; 380 MiB total. Manifest
  data/work/runs/ingest_20261206T154832_81be7bfb.json, log
  D:\ViennaDaily-logs\proxy-rebuild-49b22ac.log.
- Launcher menu (2026-12-06): vienna.bat -> devtools/menu (Health, Footage, Daily fact,
  Safety, Maintenance; later stages when their command exists). Commands shown before, exit
  code after; typed confirmations; rollback/migrate apply take a fresh backup first; update
  only on a clean main; restore only into a new empty folder; plain-word errors, tracebacks in
  data/output/logs/menu.log. No heavy-job lock existed besides publish.lock, so the menu
  holds menu-job.lock, now shared (core/job_lock, in .git so every worktree sees it): ingest
  --scan and every run_detached job take it too; a stale lock is reported, never removed automatically
  (menu item / `job_lock clear`). New: daily_fact --pending, devtools/backup_db (verified DB backup; the menu
  backup = store_files + backup_db; first real run 2026-12-06: content.db and clips.db backed
  up, content.db restore-checked identical; publish.db not present yet). Separate review of
  backup_db: fixes in their own PR (snapshot, missing folders = error, menu runs both parts).
- Stage 6a (2026-12-06): contract shot_plan v1 + shot_plan_decision (create-only plan files in
  data/store/shot_plans; only approved plans count for the 30-day no-reuse history; render
  refuses an unapproved plan). config/scenes.yaml v1. numpy + opencv-python-headless and the
  YuNet face model (MIT, SHA-256 checked) run on this PC (Smart App Control did not block
  them; ~8 ms per 540p frame). Dashboard measured on real frames: 0010/0011 bottom 29 % not
  usable (rule DJI_20261112*), 0009 none. Decision: full-bleed 9:16, upscale up to 1.26x
  (flagged per shot); 16:9 never upscales; 1080p is 16:9 only. docs/FOOTAGE.md: mount the
  camera so the dashboard is out of frame.
- Stage 6 (DONE 2026-12-07, v0.3.0; plan approved 2026-12-06): 6a done (PR #23); launcher
  menu (#24-#26); 6b done
  (#27: scenes/analysis.py, candidates + raw measures from the proxies, cache in
  <work_dir>/scenes keyed by versions); 6c done (#28: scenes/framing.py, YuNet faces, face
  penalty 0.02 -> 0.08 = excluded, 16:9 window never upscaled, 9:16 window up to 1.26x and
  flagged, both inside the usable area); placement fix (#30: centre prior, edges for detail,
  fast roadside motion counts against, cache v3); 6d done (#29: scenes/plan.py +
  `python -m vienna_daily.scenes --date D [--dry-run]`: deterministic greedy selection with
  the variety rule, look-back over approved plans only, unused footage per clip + warning
  below 7 plans, create-only draft plans `shot-plan-<date>-<nn>.json` in
  data/store/shot_plans; approving re-checks every shot against all approved plans in the
  look-back (both directions); drafts never block each other); 6e code (this PR:
  scenes/sheet.py contact sheet with the usable area, both windows, offsets, upscale and face
  flags, notes, and the offset report; `--approve/--reject PLAN [--note]`, `--sheet PLAN`,
  `--test-crop PLAN --shot ID` (scenes/preview.py, lanczos from the source, fingerprint
  checked), #31); real run 2026-12-06 in the clean main checkout at df2d26d: verified
  store_files backup D:\ViennaDaily-backups\store-files-20261206-204500 (5 files); plan
  data/store/shot_plans/shot-plan-2026-12-07-01.json (DRAFT, 3 clips analysed in 3 min:
  long_16x9 30 shots 180 s, vertical_9x16 8 shots 48 s, 9:16 windows at 1.25x, no face
  close-ups, no warning: 84 min unused = ~27 plans; 0009 is 1080p: 16:9 only, no
  usable-area rule; offsets 16:9 27/30 centred, largest 14 %; 9:16 5/8 centred, largest
  24 % (s003)); contact sheet data/output/shot_plans/shot-plan-2026-12-07-01.png; test crop
  data/output/test_crops/shot-plan-2026-12-07-01-s003-9x16.mp4 (0010, 10 s, 862x1534 ->
  1080x1920 lanczos, keeps the source's 119.88 fps). STOPPED for the lead's review.
  Follow-ups done in #34: store_files backs up and restores shot_plans/ (plans and
  decisions, drill-tested); the "9:16 upscaled" line counts only the vertical shots used.
  Stage 6 fixes after the review (2026-12-07): #35 exposure on the raw luma (all proxies
  are TV range; penalty + exclude, no correction), #36 day/night per clip + ShotPlan v2,
  #37 score spread (day footage 10th/50th/90th pct 0.30/0.60/0.90) + center_bias 1.0, #38
  per-clip cap 25 % + per-clip counts. No real plan until the lead approves the new dry-run
  sheet. Occlusion check: none for now (decided 2026-12-07); the lead's review of the
  sheet is the check. Known: the car's right A-pillar shows on the 20261130 clips (e.g. s016,
  0001 ~253-261 s), and wipers will show on rainy days. Usable area: largest measured band per
  session, rounded up (20261130 0.22, 20261201 0.28). The lead rejects single ranges with
  `scenes --reject-range CLIP START END --reason TEXT` (data/store/shot_rejects/, create-only,
  in the store-files backup; never picked again). Near-duplicates (a car at a red light) are
  skipped by look hash (`similar.min_look_distance` 0.15).
  Review round 2 (2026-12-07): #42 dashboard rules from measured frames + sun / flare
  penalty and exclude; #43 usable area = the largest band per session; #44 the lead's
  rejected ranges + near-duplicates. First real plan (2026-12-07, main f301fa4): verified
  store_files backup D:\ViennaDaily-backups\store-files-20261207-113820 (9 files); plan
  data/store/shot_plans/shot-plan-2026-12-07-02.json, the same 30 + 9 shots as the approved
  dry-run sheet f301fa4 (summary identical); APPROVED with note "first plan, test footage,
  lead reviewed sheet f301fa4"; backup after: store-files-20261207-113905 (11 files).
  Rejections stored: 0001 232-260 s (A-pillar), 0005 64-72 s (wipers). Plan -01
  (2026-12-06, old footage source) stays rejected.
- Stage 7b (2026-12-07): privacy blur. render/detectors.py (YuNet faces at full resolution
  plus 4x3 tiles upscaled 2x; LPD-YuNet plates; YOLOX-s people and vehicles, whole frame plus
  3x2 tiles), masks.py (pixelation, head-area and plate-zone fallbacks from 0.7x the readable
  size, a found plate replaces its zone only when sure and big enough), windows.py (output
  windows: privacy is judged and pixelated only inside them, in OUTPUT pixels: faces from
  12 px wide, plates from 10 px tall), checkset.py (blind labelled check set: 100 frames,
  data/store/privacy_check/labels-01.json; recall per plan / extra / all frames),
  proof.py (the lead's proof sheet). Detection every 2nd output frame (same recall as every
  frame). Check set at 39b8baa, every 2nd frame: plates 60/60 = 100 % on the plan frames,
  76/76 overall (gate 95 %); faces 39/45 = 86.7 % on both (known limit, below). Pixelated
  share of the output on plan frames: 16:9 mean 15.4 % (max 46 %), 9:16 mean 12.7 % (max 38 %).
  Detection ~2.5 s per detected 4K frame (with decoding): ~1.9 h for a 180 s video.

## Releases
- v0.3.0 (2026-12-07): Stage 6 (scenes) complete; first approved shot plan
  (shot-plan-2026-12-07-02).
- v0.2.0 (2026-12-06, tag on 13e3d96, GitHub Release): Stage 5.5 complete, accepted at
  Checkpoint C. Rollback check: `rollback v0.2.0` plan reports every database ok.
  Dependabot: #14 closed (tenacity clash; ignore rule, PR #18), #15 cryptography 51 merged.

## Known limits (accepted 2026-12-06)
- Publish is at-least-once in two cases: the process dies during an upload, or publish.db
  cannot record a success after an upload (the error then names the upload id). The next
  run uploads that key again.
- Credential redaction finds a secret as is, URL-encoded, escaped or base64, but not when it
  is encoded together with other text (e.g. base64 of "user:secret").
- The publish lock never removes itself: a lock left by a crash (stale) blocks every publish
  until a person checks publish.db / the platform and deletes it; a lock from another
  computer always counts as running.
- No command yet to resolve a publish.db row in `needs_review`; a person must check the platform
  and resolve the row manually. The Stage 8 dry-run review package does not resolve upload rows.
- HLG/HDR sources: proxies are HLG-tagged, not tone-mapped; decide HDR->SDR handling in
  Stage 6 render.
- Face blur recall is 95.6 % with the head fallback (43/45 readable faces on the blind check
  set, 2026-12-08; 86.7 % before): faces with no person found around them are still missed
  (a 10 px face, f013/f014). The gate keeps this as a floor (check.min_recall_face 0.955). Compensating
  controls: the lead's proof sheet before any render is accepted (`python -m
  vienna_daily.render.proof --plan <plan>`, rejects via `scenes --reject-range`) and a
  Stage 6 penalty for people close to the camera (config/scenes.yaml `people`: the tallest
  person in the output from 360 px penalised, from 720 px excluded). See docs/MODELS.md.

- Shot plans can be superseded (lead's decision 2026-12-07): `scenes --date D --supersede
  PLAN --reason TEXT` writes the replacement as a draft plus a create-only record; the
  old plan counts until the new one is approved through `--approve`.

- Stage 7b follow-up (2026-12-08): head fallback (any person found whose head area is less
  than half covered gets it pixelated): faces 39/45 -> 43/45 = 95.6 % on the check set,
  +0.05 points pixelated area; floor 0.955. Proof sheet: summary page first; a person is
  flagged only when its visible head area is >= 18 output px and still < 50 % covered, one
  tile per person per shot (privacy.yaml v2). That rule always gave 0 after the fallback and
  was replaced (lead 2026-12-08, privacy.yaml v3): the proof flags NEAR MISSES, faces and
  people found with a score from 0.20 up to their threshold (never pixelated), whose face
  could be readable and whose face / head area is < 50 % covered; one tile per near miss per
  shot, 3 sample tiles per shot, summary page first.
- LPD-YuNet grid fix (2026-12-08): the plate model's input is padded with black to a
  multiple of 64 (the scaled image unchanged); "1190 rows for 1160 priors" stopped a proof.
- PR #57 (2026-12-09): LPD-YuNet and YuNet inputs are padded to a 64 px grid without
  resizing or changing the original image coordinates; a 1190 x 1160 failing-size case and
  the near-miss rule stay covered. Separate privacy review found no high-confidence bugs.
  The same PR fixed Windows encoder-abort cleanup and temporary overlay cleanup so a real
  render/stream error is not replaced by a temp-file PermissionError. Local full gates pass
  and GitHub CI is green.
- Stage 7c follow-up (2026-12-08): mask reuse. The proof saves every shot's boxes and
  pixelated areas per detected output frame (privacy_proof/<plan>/masks/<shot>.json, keyed
  by plan SHA-256, model versions, the mask-shaping privacy settings, frame grid 30000/1001
  every 2nd); the chain reads them instead of detecting again and refuses a missing shot or
  any key/clip/time/count mismatch before encoding. Proof and render read the same frames
  (fps filter, then every 2nd frame; checked on 3 real shots: 90/90 frames identical).
- Stage 7c video chain (`render/chain.py`): source -> privacy (pixelate first) -> window ->
  scale -> per-profile H.264 segment -> join; sections and fades from `video:` in
  config/render.yaml. Tested end to end on synthetic frames (libx264 in CI; h264_qsv checked
  locally). HDR sources are refused.
- Stage 7e-7f final render CLI (2026-12-09): invoke
  `python -m vienna_daily.render --plan PLAN --privacy-proof-reviewed`; it validates the
  approved plan/fact and sources, reuses the proof masks, renders every profile,
  muxes a loudness-normalised source-audio timeline, writes QA checks and a
  create-only `RenderManifest` beside every platform/profile video, and records a render run
  manifest. The CLI requires `--privacy-proof-reviewed` after a person inspects all generated
  privacy proof sheets; the Persian menu asks for this confirmation before rendering.
  H.264/ffprobe/MP4 gates support both libx264 and h264_qsv output.
- The render menu now exposes separate actions for YouTube, Instagram, TikTok and Facebook,
  plus an all-platform action. `python -m vienna_daily.render --platform <name>` limits
  distribution and manifests to that configured platform.
- Persian CLI menu (local validation): hierarchical five-section root groups ingest/scene/privacy,
  Fact approval/shot plans, final render/QA, platform review packages, and status/settings;
  every submenu's `0` returns to the root. The menu is framed; Rich 13.9.4 colors its headings
  cyan, frame yellow, options green, and exit/back red.
  Rich styling is applied after `arabic-reshaper` / `python-bidi`; standard streams and Python
  child processes use UTF-8, and `vienna.bat` selects code page 65001. Publishing platform
  entries now prepare local Stage 8 review packages; no platform API is called.
  The render submenu recursively inventories MP4s under `output_dir`, including test crops;
  a file is counted as review-ready only with a valid same-name JSON render manifest, matching
  path/size/SHA-256 and at least one successful QA check. Current checkout has a test-crop MP4;
  it is listed but not counted as review-ready without its QA manifest.
  Validation at this point: full pytest passes with 99% coverage; all 81 menu tests pass; Ruff,
  formatting and mypy pass. The full pre-commit run is blocked only by detect-secrets
  flagging an untracked local config file; that file was not opened or modified. Actual `vienna.bat` inventory and
  menu exit (`0`) smoke-tested. A later status check found local files staged unexpectedly;
  staging was removed without changing their working-tree contents. Cause is unverified.
- Added `engineering-backend-architect.md` and `testing-api-tester.md` from the downloaded
  agency-agents collection to `.github/agents/`. The requested `qa-tester.md` and
  `secrets.baseline` were not present in the source collection.
- Added four project-relevant agents to `.github/agents/`: minimal-change engineering,
  privacy engineering (street-footage faces/plates), code review, and research synthesis
  (grounded Daily Facts). Skipped editing/marketing and browser/API-specialist agents that
  do not fit the current FFmpeg/Python pipeline.
- Claude Code subagents in `.claude/agents/` (code-reviewer, privacy-engineer,
  minimal-change-engineer, fact-checker), project-scoped wrappers over the `.github/agents`
  personas. Backend-architect and API-tester are not activated (no backend/API work yet).
- PR #61's review fixes ported to PR #60 (2026-12-13): the proof refuses any shot whose
  detected frame count differs from what the render's masks need (it accepted up to 10 %
  fewer); `daily_fact --approve/--reject` never creates an empty content.db; a source file
  that vanishes during `ingest --scan` is skipped, not an error (all vanished: nothing
  changes); a shot without its 9:16 window is a ChainError, not StopIteration. PR #61's
  loudness `-v error` fix does not apply here (single-pass loudnorm). PR #61 is superseded.
- Independent review of PR #60 (2026-12-13), both blockers fixed (tests on real ffmpeg
  encodes, tests/test_render_qa.py):
  - black frames: blackdetect ran at `-v error` (its lines are info level), so the check
    never failed; it also had `pix_th=0.98` (nearly every pixel "black") instead of
    `pic_th=0.98`. Now info level, pix_th 0.10 / pic_th 0.98, and a black stretch of
    `video.fade_seconds` (0.5 s) or longer fails (a section fade is black a few frames only).
  - audio: QA now requires one AAC 48 kHz stereo stream within 0.1 s of the video length
    and measures integrated loudness / true peak after the mux (-16 +/- 1.5 LUFS, <= -1.0
    dBTP); silent-only renders are not measured. The mux pads each shot's audio to the shot
    length (a short source track used to shift every later shot earlier).
  - found while testing: a profile whose shots are all silent could not be muxed (loudnorm
    turns digital silence into NaN, AAC refuses it); loudnorm now runs only when a shot has
    sound.
  - Should-fix items from the same review, fixed (2026-12-13):
    - a failed mux/QA moves each platform clip folder of that run to
      `<clip>.failed-<time>` (files kept for inspection, review never sees them) and prints
      where; a re-render can then run. A folder that cannot be moved is named with
      "delete it before a re-render".
    - `config_sha256` refuses a missing render/brand/scenes/privacy config and is computed
      once, before rendering (was: silently skipped, computed after the render).
    - h264_qsv writes no rate settings, so QA now checks its result: the video's average
      bitrate must be known and at most the profile's maxrate + 5 %.
  - Second review (code-reviewer agent, 6b24dff..4e50e6d): no blockers. Fixed: the run
    record lists outputs only when every QA passed (a failed run records the set-aside
    folders under details.set_aside); Ctrl+C during mux/QA also sets the folders aside; the
    set-aside name carries microseconds. Open nits: the black-frame gate (98 % of pixels
    darker than 10 % for >= fade length) is not yet tried on real night/tunnel footage; a
    shot with measured loudness whose track is digital silence would still fail the mux.
  - Lead decision (2026-12-13): loudness target stays -16 LUFS (the Stage 7 note's -14 is
    superseded).

## Next
- Stage 7 final-render implementation is locally validated (2026-12-09): the Persian menu
  supports rendering one configured platform at a time (YouTube, Instagram, TikTok, Facebook)
  or all platforms. Each selected platform gets both profiles, normalized source audio, QA and
  a create-only manifest. `doctor` passes; full pytest, Ruff, mypy and pre-commit pass.
- Stage 8 dry-run review workflow is implemented locally: the review CLI creates a package and
  "would upload" plan only for outputs with a matching render manifest and successful QA, with
  an independent approval/rejection decision per platform/profile. It reads no `.env` secrets
  and calls no platform API; real publish remains gated on a matching approved decision and
  current content hashes. Local validation after the five-section menu and privacy-review gate:
  1,726 passed, 2 skipped, 2 deselected; 96.33% coverage; Ruff, Ruff format check, and mypy
  pass. GitHub CI for commit `d088e49` passed; no real render or upload was run.
- First real render is blocked on human-approved inputs. The available approved plan is
  `shot-plan-2026-12-07-03.json`. After the user rotated the Gemini key and authorized the
  request, a matching `2026-12-07` Fact draft was saved on 2026-12-09
  (`data/store/content/2026-12-07_daily_fact.json`; Gemini verification: SUPPORTED; official
  source available). The database still records this Fact as `draft`; chat approval does not
  satisfy the render gate. Its "up to 180 km" wording also needs a human source review against
  the City's official pages (the first main is 120 km; the second is over 180 km).
  For `2026-12-11`, a Gemini Fact draft was created after explicit authorization, but its
  claim that waiters refill the free water glass is not supported by the linked UNESCO page;
  verification has `official_source: false`. Do not approve it without correction and
  re-verification. No `2026-12-11` shot plan was created: detached-worktree config validation
  stopped after an incorrect helper import, and the temporary worktree was removed clean.
  The stale proof-job lock (PID 19720) was cleared with the non-force stale-lock command after
  confirming the process was absent. The `2026-12-07-03` proof is stale (68 sheets, no masks)
  and needs regeneration and human inspection. No final video or upload has been made.
- 2026-12-13: the regenerated `2026-12-07` Fact was checked by the fact-checker agent against
  wien.gv.at: facts right, wording too strong (exact "65 million" for the official "rund 65
  Millionen", "energy" for electricity, "only gravity" beyond the trip to the city, wien.info
  on screen). Gemini rewrote the text twice with such errors, so the lead's own wording is now
  possible: `daily_fact --date D --english TEXT --persian TEXT` replaces the text of the date's
  existing draft (topic, research answer and research sources stay), runs every content gate
  and one fresh verification, needs an official on-screen source, records
  `models.writing = "human"`, and stays a draft until the lead approves it. A review prompt
  without a terminal (closed input) now means "no change" instead of a traceback.
- 2026-12-13/14: proof of `-03` at 510f2cc (log `D:\ViennaDaily-wt\proof-03-510f2cc.log`)
  detected all 30 shots (about 1.5 h), then ran out of memory building the sheets: every tile
  (about 10,000 near-miss tiles, 0.7 MB each) and every page were held at once. No sheets,
  masks or proof.json were written (the old stale sheets were removed). Fix: tile pages are
  written to `<proof>/.pages` as soon as each is full (memory: one shot's tiles), numbered
  after the summary page at the end; sheet names widen past 99 (proof-001 ...).
  - privacy-engineer analysis of the ~10,000 near misses (about 300 per 90-frame shot): near
    boxes from the 13 YuNet / 7 YOLOX passes are never merged (2-5 boxes per weak object per
    frame), and `proof.follow` (IoU >= 0.3, gap 4) splits one object into many tracks. Near
    boxes are never pixelated, so fixing this changes only what the proof shows. Proposed:
    group near boxes per frame + size-relative tracking, measured on 2-3 plan shots; lead to
    decide.
  - Built (lead 2026-12-14): near boxes of one frame that lie mostly inside each other are one
    near miss (`proof.group_overlap` 0.5); tracks match on overlap OR centre within
    `proof.track_reach` (1.0) box widths, gap `track_gap` 15 (was 4); a near miss is shown
    only when seen in >= `proof.min_seen` (5) detected frames. Masks unchanged (test).
  - Measured on the 3 busiest plan shots (s014/s015/s020, old rule reproduced exactly:
    622/645/665): grouping + tracking 320/418/395; 99.9 % are weak FACES, 60-80 % seen in one
    frame only, ~60 % score 0.20-0.25; seen in >= 5 frames: 38/22/37.
  - Check set (100 labelled frames, +-0.67 s around each detected as the proof does): near
    misses at the labelled frames 575 -> 223; uncovered labelled faces 3, flagged old 1
    (f008), new 1 (f008): no labelled face loses its flag (f013/f014, a 10 px face, were
    flagged by neither, as before).
  - privacy-engineer review of PR #66 (masks unchanged; mask_key does not hash `proof`), all
    fixed: a distance match now needs the same kind and widths within 2x, measured in the
    NARROWER box's width (a wide person box took over a stranger's small face); a box joins a
    group only via its first (largest) box (a queue chained into one group); near misses
    seen in < min_seen frames are counted (summary page, proof.json `near_misses_not_shown`),
    never dropped silently; tiles numbered 1, 2, 3 as shown.
  - A bypass (show short near misses when large or high-scoring) was measured on s014/s015:
    face >= 24 px would add 177/133 tiles per shot, score >= 0.32 would add 45/35 (about
    1,200 over the plan): the flood again. Lead decision 2026-12-14: no bypass. Shown after
    the fixes: s014 31, s015 10. Known limit, as before: a face never found is never flagged.
- 2026-12-14: the corrected 2026-12-07 wording was saved as a draft (verification SUPPORTED,
  writer "human"), but the screen showed wien.info, the tourism board, because it came first
  in the verify sources. Lead decision: prefer wien.gv.at. The on-screen source is now the
  resolved official source listed FIRST in `official_domains` (config order: wien.gv.at,
  wienerlinien.at, ..., wien.info last).
- 2026-12-15: Stage 8 publishing completed in code (dry run by default): `python -m
  vienna_daily.publish --plan PLAN [--confirm PUBLISH]`, the YouTube publisher plugin
  (official Data API v3, resumable, uploads private), `devtools.youtube_auth` (one-time OAuth,
  refresh token in the Windows Credential Manager), doctor shows publisher credentials by
  name. Instagram / TikTok / Facebook have no publisher yet: each needs an app approved by
  Meta / TikTok (review of the app and a public video URL for Instagram) before an official
  upload is possible; their review packages still work. Real uploads wait for the lead's
  YouTube OAuth client (docs/EXTENDING.md "YouTube").
  Review (code-reviewer, PR #67): a failure after the last chunk was sent (or a 200 without
  an id) now raises UploadMayExistError, which core records as needs_review (never uploaded
  again); broken HTTP answers (IncompleteRead, BadStatusLine) are retried as dropped links;
  a Credential Manager error in youtube_auth is a plain message.
- 2026-12-15: `python -m vienna_daily.pipeline --date D` (menu: Health) shows each step of
  one date (DONE / LEAD / TODO / WAIT) and the next command; read only. Real data
  2026-12-07: footage done (80 clips), fact draft waits for the lead, plan -03 approved,
  privacy proof TODO (0 of 30 shots have current masks; ~1.5 h job). Review fixes (PR #68):
  a render counts only for its own plan, masks only for the current models and settings,
  published only by the video's duplicate key; the publish command is shown once it exists.
- 2026-12-15: proof of `-03` at c0976d6 (log `D:\ViennaDaily-wt\proof-03-c0976d6.log`)
  detected all 30 shots (1 h 36 min, 50 sheets), then failed writing proof.json: YuNet gives
  numpy float32 values, which JSON refuses; no masks were written. (The 2026-12-14 run had
  died in a PC crash.) Fix: `Box` always holds Python floats, and every finished shot is kept
  in `<proof>/.shots` until the masks are written, so the same command goes on after a stop
  (kept only for the same plan, settings, models, ffmpeg and code). Checked on the real s003:
  stopped while saving, then finished in 0.3 s instead of 195 s.
  Real run at 949dc6e (log `D:\ViennaDaily-wt\proof-03-949dc6e.log`), 10:55-12:30: exit 0,
  50 sheets, 492 near misses, masks of all 30 shots load as the render loads them. The lead's
  review of the sheets is open. PR #69 review fixes: the code hash is taken once at import, a
  shot without tiles can be kept, tiles are saved without a second copy.
- 2026-12-15: the lead approved the 2026-12-07 Fact and confirmed all 50 proof sheets of -03.
  First real render (YouTube, 0105161, log `D:\ViennaDaily-wt\render-03-youtube-0105161.log`):
  all 30 shots rendered in about 18 min, then QA refused long_16x9: "audio". Cause: the sound
  was cut to the plan's 6.000 s per shot, the picture is 180 frames = 6.006 s (0.18 s over 30
  shots, limit 0.1). Fix: sound cut to whole output frames; a failed QA names the reason.
  Second render at 03ce6aa (log `D:\ViennaDaily-wt\render-03-youtube-03ce6aa.log`), 13:24-13:35:
  exit 0, every QA check passed: the FIRST finished videos (YouTube long_16x9 and vertical_9x16).
  Next: the lead watches and decides both, then the YouTube OAuth set-up and a private upload.
- Later (optional): a menu entry for `scenes --reject-range` (the command line works now).
- Later (optional): a menu entry for the own-wording option (the command line works now).
- 2026-12-15: smaller privacy blur (lead: the blur hid the whole picture), privacy.yaml v4.
  Cause: "plates" found on walls and streets, large weak "faces", and plate zones grown past
  the car. Now a weak plate must lie on a vehicle and fit it (a sure one, 0.6, always counts);
  a face wider than 60 output px needs a score of 0.6 or a found person around it; the plate
  zone grows by 5 % only; found plates have a smaller margin.
  privacy-engineer review of PR #71 (1 blocker, 4 should fix), all fixed: what is refused is
  flagged on the proof (REFUSED FACE / PLATE), sizes are judged in every window that shows the
  box, a face on a person is kept, a plate just below its vehicle counts. Refused ones seen in
  < proof.min_seen frames are not shown (lead rule 2026-12-14) but counted apart on the summary.
  Check set (100 labelled frames, every 2nd frame; these rules were chosen on this set, so the
  numbers are not blind): pixelated share of the output mean 25.3 -> 8.9 %, max 94 -> 36 %;
  plates 76/76; faces 43/45 -> 42/45 = 93.3 %; the lead lowered the face floor from 95.5 % to
  93 % (2026-12-15). On the plan -03 boxes: 464 refused tracks shown, 674 short ones
  counted with their times (proof.json refused_not_shown). Second review pass: a refused plate
  inside a larger flagged box is its own flag; a close-up face cut at the neck is pixelated.
  Existing proof masks no longer match: the proof must be re-run.
- 2026-12-15: privacy policy v5 (lead review of the -03 proof, s001): only what is identifiable
  at OUTPUT size is pixelated: faces >= 40 px tall, heads of people >= 240 px, plates >= 40 px
  wide on a vehicle, plate zones of vehicles >= 100 px wide (`need`, `accept` in privacy.yaml).
  The refused_* flags of v4 are gone; a flag is now a large enough candidate at most 0.05 below
  its score. The box in the sky (s001, 145.94 s) was LPD-YuNet (a "plate" of 489 x 325 px, score
  0.39); the ones on windows were YuNet "faces" with no person (0.20 to 0.58).
  Numbers, and what it gives up (8 of 17 faces >= 24 px hidden, before 17): docs/MODELS.md.
  Plan -03, stored boxes: 895 flags -> 0 shown, 116 short ones counted; masks 5.3 -> 3.8 %.
  `render.proof --shots s001,s004` proves single shots into `<plan>-sample` (never the proof).
  STOP: the full proof is not re-run before the lead approves the sample.
  privacy-engineer review of PR #72 (no blocker, 6 should fix). Fixed: a plate that another
  vehicle holds too no longer switches off a plate zone; a bust's head is sized by its width;
  strongly overlapping cars keep their own zones (second pass);
  refused boxes are counted on the summary; a migrated v4 file gets the 95 % face gate; tests
  for the mask key and the zone. Open, the lead's call (they change the sizes): people cut by
  the frame edge below 240 px, and masks that flicker when a person moves around the minimum.
- 2026-12-17: the lead chose lower sizes in PR #72: faces >= 24 px, heads of people >= 145 px
  (plates and vehicles unchanged). Measured at 82beba8 (log
  `D:\ViennaDaily-wt\measure-82beba8.log`): faces 14/17 = 82.4 %, so the 95 % face gate FAILS
  (with 40 px only 4 faces counted, 4/4); plates 69/69; pixelated 5.5 % / 5.4 % of the output.
- 2026-12-17: the 3 missed faces (f025 twice, f042) had been found, then dropped as too small or
  covered too low. Lead: fix both the blur and the proof (PR #72): people count by head size too
  (a standing person from about 109 px), head margin 25 %, the proof flags every found face or
  head from 14 px that is not fully covered. Measured at e0e92ca (log
  `D:\ViennaDaily-wt\measure-e0e92ca.log`): faces 17/17, plates 69/69, the 95 % gates pass
  (unchanged); pixelated 5.6 % / 5.4 %. Not blind: the fixes were made for these faces.
  privacy-engineer review, fixed: doubtful people are counted as refused by the same size rule;
  found faces seen in < proof.min_seen frames are counted apart with their times (not shown: lead
  rule 2026-12-14); a bust's flag shows its real head size. Open (low): lone faces of 14-23 px
  with a score of 0.35-0.74 and doubtful faces covered 50-94 % are neither flagged nor counted.
  STOP: no merge and no full proof before the lead approves the new 3-shot sample.
- 2026-12-18: fewer plate zones (lead: the blur is still too large), privacy.yaml v6. On the
  stored -03 boxes plate zones were 92 % of the pixelated area. Tried: no zone on a car >= 300 px
  with no plate found (6824fd0, log `D:\ViennaDaily-wt\measure-6824fd0.log`): plates 63/69 =
  91.3 %, the gate FAILED (five real plates on close cars were never found), so it was removed.
  A smaller zone was not tried: sure plates lie all over the car box (only 86 % inside it).
  Kept (a2e8f91, log `D:\ViennaDaily-wt\measure-a2e8f91.log`): vehicles need 140 px for a zone
  (was 100), a found plate replaces its zone from 0.45 (was 0.6). Faces 17/17, plates 68/69 =
  98.6 % (f023, a 47 px plate, 21 % covered, not flagged); pixelated 16:9 / 9:16 5.6 / 5.4 ->
  5.3 / 5.0 %. New 3-shot sample (s001, s004, s005; log `D:\ViennaDaily-wt\sample-a2e8f91.log`).
  STOP: no merge and no full proof before the lead approves this sample.
- 2026-12-18: PR #72 merged (66fba67) after the lead approved the 3-shot sample. Lead's new
  policy (small blur: tight plate boxes, oval face blur from 60 px output, no plate zones, under
  1 % blurred) comes in small PRs: legend, measurements, plate detectors, new blur, Stage 6
  penalty. First: the proof sheet colours each blurred area by kind (face green, head yellow,
  found plate cyan, plate zone orange; flag magenta, video edge white) with a legend below
  every page. The lead marks signs and posters (negative examples) on a local sheet in
  data/work/privacy_check/negatives.
- 2026-12-24: publishers for Facebook, Instagram and TikTok (official APIs, local files), with
  `devtools.meta_auth` and `devtools.tiktok_auth`; every platform in render.yaml now has one.
  Real uploads wait for the lead's own apps and sign-ins (docs/EXTENDING.md) and stay off
  (dry_run, real_publish). Tested against fakes only, never against the live platforms.
- 2026-12-24: the lead switched the face and plate blur OFF for now (`enabled: false` in
  config/privacy.yaml, version 7), to decide after watching the first videos. The render needs
  no proof while it is off; the small-blur work (measurements, plate detectors, new blur) waits
  for that decision. Turning it on again: `enabled: true`, then a proof run per plan.
- 2026-12-25: first render without blur, all platforms (f2a363a, log
  `D:\ViennaDaily-wt\render-03-all-f2a363a.log`): all 30 shots rendered in about 9 min, then QA
  refused long_16x9: 12.62 Mbit/s, limit 12.60 (maxrate 12M + 5 %). Cause: target and maxrate were
  both 12M, and Quick Sync passes its target by about 5 % on detailed shots. The gate is unchanged;
  the target is now 11M: five real shots gave 11.3 to 11.9 Mbit/s (12M: 12.6 to 13.0).
  The blurred YouTube video of 2026-12-15 was set aside by the lead's order as
  `daily_fact_2026-12-07.with-blur-20261215`.
- 2026-12-25: second render without blur (3adcf60, log
  `D:\ViennaDaily-wt\render-03-all-3adcf60.log`): exit 0, all 8 outputs passed QA. The lead
  watched them: the text was too large and untidy. New two-line captions (overlay/captions.py),
  approved by the lead on a sample picture: one English line (white) and one Persian line (gold) at
  a time; the 2026-12-07 fact has 6 parts in 9:16 and 3 in 16:9 (shown in the first 30 s and
  again in the last 20 s). The videos must be rendered again; the old ones are set aside first.
