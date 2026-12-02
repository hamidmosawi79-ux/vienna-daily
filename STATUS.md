# STATUS
Plan: see docs/PLAN.md.
Project path: D:\ViennaDaily (SSD). Ingest (Stage 5) reads the one source folder in
config/ingest.yaml, read only: D:\DShorts_Core\assets\dji_raw. settings.yaml raw_dir
(E:\ViennaDaily-raw) is unused; the folder exists only because core paths.ensure() created it
(empty, 2026-12-01 21:50, from the Stage 4 content CLI). Removal planned in Stage 5.5 item 3.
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
  - Sizes: "~45 GB" is the SOURCE footage (10.1 + 17.2 + 17.2 GB). Proxies are small:
    0009 (33.5 min, 1080p60) -> 188 MiB (~0.78 Mbit/s). Per-clip sizes of all 3 are in the
    PR #1 report.
  - Known limits: proxies are slow (~2 h of encoding for 2.5 h of footage, ~0.45x realtime on
    the 4K 120 fps clips); a same-size edit in the middle of a file with its mtime restored
    is not detected (head + tail fingerprint).

## Next
- Merge PR #1 (Stage 5), then PR #2 (5.5 item 9a), tag v0.1.0.
- Stage 5.5: foundation hardening (docs/PLAN.md), waits for the lead's go.
- Recorded for later: (a) proxy performance PR after v0.1.0: measure x realtime per clip,
  try hardware decode (d3d11va / qsv / cuda, auto-detected, CPU fallback) and 30 fps proxies
  (fps filter; shot selection does not need 120 fps), encode time before/after for each.
  (b) Stage 5.5 item 3: paths.ensure() must never create input folders; remove the unused
  raw_dir setting. (c) Stage 5.5 item 10, docs/BACKLOG.md: "slow motion from 120 fps
  sources, behind a feature flag, default off".
