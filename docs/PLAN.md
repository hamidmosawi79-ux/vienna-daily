# Vienna Daily: project plan (Stages 5–8, incl. 5.5)

Stages 0–4.5 are done (see `STATUS.md`): repo and core, brand and bilingual overlay, and the
grounded, verified, human-approved Daily Fact content module.

## Goal

An automated pipeline that turns raw Vienna footage into daily videos: ingest, scene
detection, editing, overlays, content, review and publishing (see `README.md`).

## Rules for every later stage

- Later stages use a Daily Fact **only** through `FactStore.approved()`, i.e. only after a
  human approved it (`python -m vienna_daily.content.daily_fact --approve YYYY-MM-DD`).
- **Nothing is published without Hamid's explicit per-video confirmation.**
- `dry_run` defaults to `true` (`config/settings.yaml`); with it, no stage makes a publishing
  call. Turning it off is a deliberate change, never a default.
- Source footage is read only (see Stage 5).
- Official platform APIs only; no username/password logins (`CLAUDE.md` rule 7).

## Output profiles

Output formats are config-driven, defined in `config/render.yaml`:

| Profile | Size | Aspect | Use | Target duration |
|---|---|---|---|---|
| `long_16x9` | 1920×1080 | 16:9 | Every configured platform | ~3 min |
| `vertical_9x16` | 1080×1920 | 9:16 | Every configured platform | 45–60 s (configurable) |

- The same approved fact and the same shot selection feed every profile; only the render
  differs.
- Each configured platform gets every profile under
  `data/output/<platform>/daily_fact_<date>/<profile>.mp4`. Its manifest and other
  platform-specific files live beside the video in that clip folder.
- Adding a profile later must need a config change only, no code changes.

## Stages

| Stage | Goal | Inputs | Outputs | Done when |
|---|---|---|---|---|
| **5. Ingest and clip index** | Catalogue raw footage without touching it | Source folders from `config/ingest.yaml` (Stage 5: read-only use of the old project's raw folder; since 2026-12-06 one standalone folder, `E:\used`); ffprobe; ffmpeg for proxies | `data/work/clips.db` (path, size, mtime, fingerprint, duration, resolution, fps, codec, bit depth, colour, rotation, audio, creation time, flags `is_10bit`/`is_hdr`/`is_4k`; no GPS/location); low-res proxies in `data/work/proxies/` | All source files indexed and the originals unchanged (size + mtime checked before/after); 10-bit/HDR/4K files flagged; ffprobe/ffmpeg mocked in tests; CI green |
| **5.5. Foundation hardening** | Make every future change isolated, tested and reversible. No product features | Existing modules (core, content, overlay, ingest), config, DBs, CI | Versioned contracts, plugin registry, validated + migratable config, DB migrations, adapters + `doctor`, feature flags, run manifests, release process, docs (see Stage 5.5 details) | Every item in the Stage 5.5 checklist is done or explicitly waived by Hamid; coverage ≥ 90%; ruff + mypy clean; CI green |
| **5.6. Proxy stall timeout** (**done**, 2026-12-06) | Fail a proxy encode only when ffmpeg stops making progress, not after a fixed wall-clock time | ffmpeg `-progress` output; stall limit N minutes in `config/ingest.yaml` | Replaces the wall-clock timeout in `vienna_daily/ingest/proxy.py` | A healthy encode survives a PC sleep (2026-12-02: Windows counted 2 h of sleep and failed a progressing 0010 encode); an encode with no progress for N minutes fails, is recorded and cleaned up; tests with fake progress streams; CI green |
| **6. Scene detection and selection** | Choose usable shots for one date, shared by all profiles | Clip index and proxies; ffmpeg scene and silence detection; face detection | A per-date shot plan JSON (clip, in/out, score: sharpness, brightness, motion, face penalty; per-shot 9:16 crop window) and a contact-sheet PNG showing 16:9 and 9:16 framing per shot | Same inputs give the same plan; no duplicate shots across recent dates; plan length fits each profile's target duration; CI green |
| **7. Render the Daily Fact video** | Turn an *approved* fact plus a shot plan into both profiles for every configured platform | `FactStore.approved(date)` only (otherwise refuse), approved shot plan, reviewed privacy proof sheets, `config/render.yaml` profiles and output platforms, brand overlay, LUT, watermark | `data/output/<platform>/daily_fact_<date>/<profile>.mp4` for each platform/profile, plus a manifest beside each video | Refuses unapproved facts and requires explicit `--privacy-proof-reviewed` attestation after a person reviews every proof sheet; every platform receives each profile (`long_16x9` 1920×1080 and `vertical_9x16` 1080×1920); never upscales; text only inside each profile's safe zone (tested); faces and plates blurred; loudness normalised; quality checks (duration, audio, no black frames); ffmpeg-based with bounded memory (old project: MoviePy reached 8.2 GB); end-to-end smoke test for both profiles in CI; CI green |
| **8. Review and publish gate (dry run)** | Prepare a per-platform review package and require an independent decision for every output; never upload automatically | Approved Daily Fact, rendered video and manifest for each configured platform/profile | `review_package.json`, `review.md`, `publish_plan_<profile>.json`, and `caption_<profile>.txt` beside each platform's clip; a create-only `review_decision_<profile>.json` for an explicit approval or rejection | Refuses unapproved facts, changed video/manifest/caption, and failed or missing QA. Package generation reads no `.env` credentials and makes no network call. Real `publish()` also requires the matching approved decision, `dry_run: false`, `real_publish: true`, and an enabled official publisher. SRT subtitles, thumbnails and platform API adapters remain future work |

## Stage details

### Stage 5.5: foundation hardening

Goal: any future change is isolated, tested and reversible. No product features. Audit of the
repo on 2026-12-02 (before Stage 5.5 work): **have** = already exists, **partial** = exists in
part, **missing** = to add.

| # | Item | Audit (2026-12-02) |
|---|---|---|
| 1 | **Stage contracts:** every stage input/output (JSON, DB rows) has a versioned schema (pydantic models with `schema_version`); validated at every stage boundary, fail fast with a clear error; contract tests per boundary | **missing.** Dataclasses + hand validation; fact JSON and `clips.db` rows carry no `schema_version`. pydantic is only a transitive dependency (via google-genai) |
| 2 | **Plugin architecture:** render profiles, publishers (YouTube/Instagram/TikTok), fact sources and overlay templates implement a typed Protocol and are registered via config. New plugin = new module + config entry, no edits to existing modules. Test: a dummy plugin registers without touching core code | **missing.** Only a `GenerateFn` Protocol inside the Gemini wrapper; no registry **2a done 2026-12-05** (protocols, `config/plugins.yaml` registry, fact source + overlay plugins, daily_fact wired, conformance tests); **2b done 2026-12-06** (render profiles + ffprobe gate, publish core with two switches, duplicate key in publish.db, credentials from .env/keyring only) |
| 3 | **Config:** one validated schema with `config_version`; unknown keys are an error; migration function for old versions, with tests | **partial.** Each YAML is validated by its own loader (`core/config.py`, `content/settings.py`, `ingest/settings.py`, `overlay/brand.py`); no `config_version`, unknown keys are ignored, no migrations  **Done 2026-12-02:** every file versioned and strict (`core/config_schema.py`), version-0 migration, `raw_dir` removed, `ensure()` creates outputs only, precious data in `paths.store_dir` |
| 4 | **Database:** versioned migrations (numbered SQL), automatic backup before migrating, test migrating a v1 fixture DB to latest without data loss | **partial.** `content.db` adds missing columns with ad-hoc `ALTER TABLE` on open; `clips.db` has no migration path; no version table, no backup  **Done 2026-12-02 (PR #6):** numbered SQL per database (`core/migrations.py`), verified backup before migrating, all steps in one transaction with schema checks, precious `content.db` migrates only via `migrate_db --apply`, `restore_db` + restore drill; real databases migrated to version 1 with data unchanged |
| 5 | **External services** (Gemini, platforms, ffmpeg) behind adapters; model names and API versions in config; unit tests never hit the network (recorded responses); `doctor` CLI checks ffmpeg version, paths, disk space, credentials, DB version | **partial.** Gemini wrapper + model names in `config/content.yaml`, but `API_VERSION = "v1beta"` is hard-coded; ffmpeg/ffprobe called via subprocess helpers; tests use hand-written fakes, no recorded responses and no network guard; no `doctor` **Done 2026-12-05** (`api_version` in content.yaml; `core/media_tools.py`; network guard in tests/conftest.py; recorded Gemini responses; `devtools/doctor`; platforms come with item 2) |
| 6 | **Feature flags** in config, default off, for every new capability from now on | **missing** (only `dry_run`) **Done 2026-12-06** (`config/flags.yaml`, `core/flags.py`; `real_publish` is the first flag; doctor lists flags that are on) |
| 7 | **Reproducibility:** each run writes a manifest (git commit, config hash, schema versions, ffmpeg version, model name, inputs) next to its outputs; stages are idempotent and resumable | **partial.** Fact JSON + DB audit trail record model/sources; ingest re-runs skip unchanged files. No run manifest **7a done 2026-12-06** (run_manifest contract, `core/run_manifest.py`, ingest writes one per scan); **7b done 2026-12-06** (daily_fact manifests in data/store/runs, create-only; devtools/store_files backup + restore) |
| 8 | **Dependencies:** lock file committed; Dependabot/Renovate PRs merge only on green CI. Pre-commit: ruff, mypy, secret scan. No secrets in repo (env/keyring only) | **done.** `requirements.txt` (the lock) committed and used by CI; pre-commit has ruff, mypy (strict), pytest, detect-secrets, private-key check; `.env` ignored. Dependabot (`.github/dependabot.yml`): pip + github-actions, weekly, grouped; merged by hand after green CI (docs/EXTENDING.md) |
| 9 | **Release safety:** semantic versioning, `CHANGELOG.md`, git tag per release, documented one-command rollback. Branch protection: `main` only via PR with required CI | **done.** CHANGELOG.md, tag per release (v0.1.0; v0.2.0 at Checkpoint C), one-command rollback `devtools.rollback <tag>` (checks schema versions, docs/EXTENDING.md). PRs only via the local pre-push guard: branch protection is refused on the free plan (HTTP 403) |
| 10 | **Docs:** `docs/adr/`, `docs/EXTENDING.md` (add a profile, platform or fact source), `docs/BACKLOG.md` (thumbnails, SRT subtitles, music, scheduling, analytics, 4:5 feed format, all NOT implemented) | **missing** (`docs/` has only `PLAN.md` and `old_project_inventory.md`). **Done 2026-12-02** (ADR 0001–0003; contract and plugin ADRs follow at checkpoint B) |

Rules: coverage ≥ 90%, ruff + mypy clean, CI green, small logical commits.

### Stage 6 additions

- **9:16 crop window per shot:** for each shot, store the 9:16 crop window as an x offset in
  the source (4K) frame, chosen per shot rather than a fixed centre crop.
- **Contact sheet:** shows both the 16:9 and the 9:16 framing for each shot.
- **Privacy:** shots with close-up faces get a score penalty.
- **Decided 2026-12-06 (plan approval):** analysis on proxies only (cache keyed by numpy /
  OpenCV / model / analysis versions); YuNet face model; plans in `data/store/shot_plans/`
  (create-only), approved by a separate decision file, and only approved plans count for the
  no-reuse look-back (30 days, config); "date" is the publication date; each plan reports the
  unused footage per clip and warns below one week of plans; variety rule (max consecutive
  shots per clip, min gap between picks in a clip); usable area per camera mount by
  file-name pattern (dashboard excluded from scoring, crops and render); 9:16 full-bleed with
  an upscale up to `crop.max_upscale_9x16` (1.26), flagged per shot; 16:9 never upscales;
  1080p sources are 16:9 only. Crop placement has a centre prior: a window leaves the centre
  only when one side clearly holds more detail (edges); fast roadside motion counts against
  a position (`crop.center_bias`, `crop.fast_motion_penalty`). Contract: `shot_plan` v1 (`vienna_daily/contracts/scenes.py`).
  PRs 6a-6e; a verified store backup before the first real plan.

### Stage 7 additions

- **Per-profile overlay layout and safe zones**, from `config/render.yaml`. An automated test
  checks that no text box intersects a profile's unsafe zone.
- **Never upscale:** fail if the crop source is smaller than the profile's target size.
- **Privacy:** face and licence-plate blur at render. Detection runs on the SOURCE resolution,
  never the 540p proxies (small faces and plates are missed at 540p; lead, 2026-12-06).
- **Blur switch (lead, 2026-12-24):** `enabled: false` in `config/privacy.yaml` turns the blur
  off until the lead has watched the first videos and decided. The render then pixelates
  nothing and needs no proof; `review.md` says "Privacy blur: OFF". `enabled: true` restores
  everything below.
- **Privacy proof review:** `python -m vienna_daily.render.proof --plan PLAN` writes proof sheets
  and masks; a person must inspect every sheet before final render, which requires the explicit
  `--privacy-proof-reviewed` flag. The menu asks for the same confirmation before invoking it.
- **Persian text:** RTL shaping test.
- **Audio:** loudness normalisation.
- **End-to-end smoke test in CI** on a tiny fixture clip, for both profiles: key frames
  compared against reference images.

### Stage 8 additions

- `python -m vienna_daily.review --date YYYY-MM-DD [--platform NAME]` prepares only a local
  dry-run package; `--approve PLAN --confirm APPROVE` or `--reject PLAN --confirm REJECT`
  records a decision for exactly one platform/profile output. Decisions and plans are
  create-only.
- Real publishing stays behind all existing switches and requires the plan's matching
  approval record. Platform API adapters are not included in this stage; captions are generated
  as text files, while SRT subtitles and thumbnails remain in `docs/BACKLOG.md`.
- `dry_run` stays the default, and review preparation never reads `.env` or calls a platform.

## Open items

- **Privacy in street footage (decided):** people's faces and vehicle number plates appear in
  the DJI street clips. Stage 6 penalises shots with close-up faces; Stage 7 blurs faces and
  plates at render.
- **Raw footage location:** ingest reads the folders in `config/ingest.yaml` (read only).
  `paths.raw_dir` was removed in Stage 5.5 item 3.
- **Platform credentials:** none survived from the old project
  (`docs/old_project_inventory.md`, section 4). Each platform needs official OAuth credentials
  from Hamid before a future API adapter can upload; review package generation needs none.
