# Vienna Daily: project plan (Stages 5–8)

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
| `youtube_long` | 1920×1080 | 16:9 | YouTube (long form) | ~3 min |
| `vertical` | 1080×1920 | 9:16 | Reels / TikTok / Shorts | 45–60 s (configurable) |

- The same approved fact and the same shot selection feed every profile; only the render
  differs.
- Adding a profile later must need a config change only, no code changes.

## Stages

| Stage | Goal | Inputs | Outputs | Done when |
|---|---|---|---|---|
| **5. Ingest and clip index** | Catalogue raw footage without touching it | Source folders from `config/ingest.yaml` (Stage 5: **read-only use of `D:\DShorts_Core\assets\dji_raw`**); ffprobe; ffmpeg for proxies | `data/work/clips.db` (path, size, mtime, fingerprint, duration, resolution, fps, codec, bit depth, colour, rotation, audio, creation time, flags `is_10bit`/`is_hdr`/`is_4k`; no GPS/location); low-res proxies in `data/work/proxies/` | All source files indexed and the originals unchanged (size + mtime checked before/after); 10-bit/HDR/4K files flagged; ffprobe/ffmpeg mocked in tests; CI green |
| **6. Scene detection and selection** | Choose usable shots for one date, shared by all profiles | Clip index and proxies; ffmpeg scene and silence detection; face detection | A per-date shot plan JSON (clip, in/out, score: sharpness, brightness, motion, face penalty; per-shot 9:16 crop window) and a contact-sheet PNG showing 16:9 and 9:16 framing per shot | Same inputs give the same plan; no duplicate shots across recent dates; plan length fits each profile's target duration; CI green |
| **7. Render the Daily Fact video** | Turn an *approved* fact plus a shot plan into one video per output profile | `FactStore.approved(date)` only (otherwise refuse), shot plan, `config/render.yaml` profiles, brand overlay, LUT, watermark | `data/output/video/daily_fact_<date>_<profile>.mp4` per profile, plus a manifest (fact, shots, sources, checksums, profile) | Refuses unapproved facts; one output per profile at that profile's size (`youtube_long` 1920×1080, `vertical` 1080×1920); never upscales; text only inside each profile's safe zone (tested); faces and plates blurred; loudness normalised; quality checks (duration, audio, no black frames); ffmpeg-based with bounded memory (old project: MoviePy reached 8.2 GB); end-to-end smoke test for both profiles in CI; CI green |
| **8. Review and publish gate (dry run)** | Prepare uploads per platform; never upload without Hamid's explicit approval | Rendered videos, manifests, captions and sources; official platform APIs only (e.g. YouTube Data API, private upload first) | A review package and a "would upload" plan file per platform and output; a real upload only when `dry_run: false` **and** a confirmation by Hamid for that output on that platform | With the default `dry_run: true`, no network call happens (tested). Each output on each platform needs its own approval. A real upload needs OAuth credentials Hamid sets up. Nothing is ever published automatically |

## Stage details

### Stage 6 additions

- **9:16 crop window per shot:** for each shot, store the 9:16 crop window as an x offset in
  the source (4K) frame, chosen per shot rather than a fixed centre crop.
- **Contact sheet:** shows both the 16:9 and the 9:16 framing for each shot.
- **Privacy:** shots with close-up faces get a score penalty.

### Stage 7 additions

- **Per-profile overlay layout and safe zones**, from `config/render.yaml`. An automated test
  checks that no text box intersects a profile's unsafe zone.
- **Never upscale:** fail if the crop source is smaller than the profile's target size.
- **Privacy:** face and licence-plate blur at render.
- **Persian text:** RTL shaping test.
- **Audio:** loudness normalisation.
- **End-to-end smoke test in CI** on a tiny fixture clip, for both profiles: key frames
  compared against reference images.

### Stage 8 additions

- Publishing is per platform; each output needs separate approval.
- `dry_run` stays the default.

## Open items

- **Privacy in street footage (decided):** people's faces and vehicle number plates appear in
  the DJI street clips. Stage 6 penalises shots with close-up faces; Stage 7 blurs faces and
  plates at render.
- **Raw footage location:** `paths.raw_dir` in `config/settings.yaml` points to
  `E:\ViennaDaily-raw`, which does not exist yet. Stage 5 ingest reads the folders in
  `config/ingest.yaml` instead (read only).
- **Platform credentials:** none survived from the old project
  (`docs/old_project_inventory.md`, section 4). Each platform needs new credentials from
  Hamid before Stage 8 can do anything beyond a dry run.
