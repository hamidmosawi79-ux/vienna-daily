# STATUS
Plan: see docs/PLAN.md.
Project path: D:\ViennaDaily (SSD). Raw footage: E:\ViennaDaily-raw (HDD, settings.yaml raw_dir;
not used yet). Ingest (Stage 5) reads the sources in config/ingest.yaml, read only:
D:\DShorts_Core\assets\dji_raw.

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

## Next
- Stage 6: scene detection and selection (see docs/PLAN.md)
