# Old project inventory: D:\DShorts_Core

Stage 2, 2026-12-01. Read-only investigation: nothing in `D:\DShorts_Core` was changed or run.
No secret values appear in this document; only variable and file **names**.

- Snapshot inspected: branch `fix/reel-scene-proxy-threshold` at `9a15718`
  (tag `archive-2026-12-01`), plus `origin/master` and `origin/feature/instagram-graph-api` via git.
- Line references are to that snapshot. The repo is mid-rewrite: many root modules
  (`config/settings.py`, `utils/*.py`) are shims re-exporting from `src/dshorts/...`,
  so references point to the real implementation.
- Handle inconsistency to settle in the new project: the code uses both
  `@wien.vibs` (`src/dshorts/config/settings.py:111`, `:178`, `:250`) and
  `@vienna_streetvibes` (prompts in `core/content_generator.py:21`, `:492`, `core/caption_generator.py:36`).

---

## 1. Content

### Providers and models
| Purpose | Primary | Fallback(s) | Where |
|---|---|---|---|
| Fact / occasion research | Gemini with Google Search grounding (`types.Tool(google_search=...)`) | none: curated static facts | `core/content_generator.py:282-385` |
| Translation + JSON formatting | Gemini (`google-genai`) | OpenAI `gpt-4o` (`chat.completions`, JSON mode) | `core/content_generator.py:158-246`, `:400-459` |
| Gemini text models (tried in order) | `gemini-2.5-flash-lite` → `gemini-2.5-flash` → `gemini-2.5-pro` | | `src/dshorts/config/settings.py:887-891` |
| Story background image | Gemini image `gemini-2.5-flash-image` → `gemini-3.1-flash-image` → `-preview` | Imagen 4 (fast → standard → ultra) → OpenAI `gpt-image-1-mini` / `gpt-image-1` → gradient placeholder (never published) | `core/image_generator.py:1`, `:24`, `:62-110`; settings `:882-905`; publish guard `scripts/instagram_main.py:1170-1181` |
| Reel/Short captions | Gemini | static templates | `core/caption_generator.py:23-48`, `:72+`, `:257-311` |
| Reel overlay text from footage | Gemini vision on sampled frames | static text pools | `media/scene_analyzer.py:61-76`, `:172-210`; `media/overlay_engine.py:41-70` |

Temperature for facts: `FACT_TEMPERATURE = 0.4` (`settings.py:875`). Retries: `MAX_RETRIES = 3`, `RETRY_DELAY = 2.0` s exponential (`settings.py:1043-1044`).

### Daily Fact ("VIENNA DAILY")
Flow: `ContentGenerator.generate()` (`core/content_generator.py:563-585`)
1. **Topic**: `TOPIC_ROTATION` (8 day-categories × 5 topics, `settings.py:920-985`).
   Category = `date.today().toordinal() % 8`, topic = `random.choice` within it.
2. **Research prompt** (`core/content_generator.py:491-503`), quoted:
   > You research for @vienna_streetvibes — a Farsi-language Instagram channel for Persian speakers (Iranians & Afghans) living in or considering moving to Vienna. Research and write ONE 'Vienna Daily' fact about: '{topic}'. Use Google Search to verify it before answering — it must be a real, well-documented fact about Vienna or Austria specifically (never a generic world fact), useful or genuinely surprising for someone who actually lives there. Tone: like a friend who lives there telling you a real tip — short, punchy, max 2 sentences. NOT tourist-guide style. Reply with ONLY the fact itself in English — no preamble, no quotes, no inline source citation.
3. If the grounded response carries **no web source**, it is rejected (`:333-337`) and the
   flow falls back to `_FALLBACK_FACTS` (5 hand-written facts, `:24-60`, source
   "Curated & verified by the @vienna_streetvibes team").
4. **Translate/format prompt** (`core/content_generator.py:469-483`), quoted:
   > You are given a fact about Vienna/Austria that has already been verified against a live web search — do not change, add to, or remove any claim from it. FACT: "{english_fact}" (1) Repeat it verbatim as the "english" field. (2) Translate it into natural, non-literal Farsi as "persian" — like a friend who lives there telling you a real tip, not a tourist-guide translation. (3) image_prompt: 8-12 words describing a specific Vienna visual scene for an AI image generator{ (image_hint)}. Must be purely visual — no text, no people, no logos. {_ACCURACY_RULES} Output ONLY JSON: {"english": "...", "persian": "...", "image_prompt": "...", "confidence": "high|low"}

   `_ACCURACY_RULES` (`:105-115`), quoted:
   > ACCURACY IS CRITICAL — real Viennese residents read this and will notice any mistake: (a) Only state facts you are highly confident are true and well-documented. (b) NEVER invent or guess specific numbers, statistics, prices, dates, founding years, or names. If you are not certain a specific detail is correct, describe the fact in general terms instead of using a number/date/name you are unsure of. (c) confidence: include a "confidence" field, "high" ONLY if you are certain every specific claim (numbers, dates, names) above is factually correct, "low" otherwise — be honest, this is checked.

   Any `confidence != "high"` is rejected (`:143-148`). Label prefixes like "Fact:" are stripped (`:97-100`).
5. Daily Fact is used as a story PNG (`scripts/instagram_main.py:430-447`) and as a
   video (`scripts/run_daily.py:819-828` → `VideoCreator.from_image`; logo intro is never applied to it).

### "Today in Austrian history"
**Not a separate feature in the old project.** The closest is the **"AUSTRIA TODAY"
occasion story**, `ContentGenerator.generate_occasion()` (`core/content_generator.py:517-561`).
Research prompt (`:530-543`), quoted:
> Today is {today}. Research and write ONE short post about a real, verifiable special occasion, holiday, cultural event, or seasonal highlight in Austria on {today} — consider Austrian national holidays, Namenstag (name days), seasonal festivals, historical Austrian dates, cultural events, Viennese traditions. Use Google Search to confirm it is genuinely tied to this date before answering. If nothing specific is confirmed for this exact date, write about a real, currently-relevant seasonal Austrian tradition instead — do not invent a date-specific claim you can't verify. Tone: friendly and informative, max 2 sentences. Reply with ONLY the post text itself in English — no preamble, no quotes, no inline source citation.

Then the same translate prompt, with `image_hint="fitting the occasion"`. Fallback: `_FALLBACK_OCCASIONS` (2 generic entries, `:62-77`).

Separate, manual calendar: `data/calendar_events.json`, 39 `MM-DD` entries (`title`, `fa_title`,
`type`, `priority`). Mostly UN/world days, plus Nowruz and 3 Austria-specific dates
(04-26, 10-15, 11-11). Read by `get_today_occasion()` (`scripts/instagram_main.py:1046-1064`).
**Gap:** the calendar title is never passed to the AI prompt. It only overwrites
`content["topic"]`/`["fa_title"]` (`:1152-1155`), and `StoryDesigner.design()` draws neither,
so the generated text can be about a different occasion than the calendar entry.

### Story text and captions
- Story PNG layout: header title ("VIENNA DAILY" or "AUSTRIA TODAY"), English body, Persian body,
  Persian tagline "اتریش از نگاه ما" (`scripts/instagram_main.py:419`, `:447`), source line, handle.
  See section 2 for layout.
- YouTube metadata prompt (`core/caption_generator.py:24-34`), quoted:
  > You are a YouTube Shorts SEO expert specializing in Vienna/Austria content. Generate metadata for a YouTube Short about: "{topic}" — "{english_fact}" Rules: - Title: max 80 chars, hook-first, end with 🇦🇹 #Shorts, use curiosity gap - Description: 3 sections — (1) engaging 2-line intro, (2) 3-5 bullet points with emojis, (3) CTA + hashtags - Tags: 15 tags, mix of broad (vienna, austria) + niche (vienna history, austrian culture) + trending - First 150 chars of description must contain the main keyword naturally. Output ONLY valid JSON: {"title": "...", "description": "...", "tags": [...]}
- Instagram Reel caption prompt (`core/caption_generator.py:36-47`), quoted:
  > You are an Instagram growth expert for @vienna_streetvibes — Vienna street content for Persian-speaking Austrians. Generate a viral Instagram Reel caption for: "{topic}" — "{english_fact}" Rules: - Hook line: max 120 chars — create curiosity or emotion (shown BEFORE "...more") - Body: 2-3 punchy sentences, no fluff, no generic platitudes - CTA: one clear action ("Follow for daily Vienna 🇦🇹" or "Save this 📌" or "Tag someone who needs to see this") - Hashtags: exactly 15 tags across broad/niche/micro tiers - Do NOT include emoji overload — max 3 emojis total. Output ONLY valid JSON: {"hook": "...", "body": "...", "cta": "...", "hashtags": [...]}
- Street-footage captions are static templates, deliberately mood-only so they never
  contradict what is on screen (`core/caption_generator.py:66-110`). `scripts/auto_daily.py`
  must stay AI-free.
- Scene-analysis vision prompt (`media/scene_analyzer.py:61-76`) asks for JSON
  (`location`, `confidence` 0-100, `landmarks`, …). A place is named only at confidence ≥ 95;
  the caption is assembled in code, never written by the model.

### Sources and citation
- Sources = the **titles** of Google Search grounding chunks (`core/content_generator.py:249-279`),
  de-duplicated. URLs are not kept.
- Drawn on the story PNG as `"Source: " + " · ".join(first 2)`, cut to 70 characters,
  just above the handle (`core/story_designer.py:754-804`; call at `:307`).
- Video captions carry no source.

### Repeat avoidance
- **No memory of past facts.** Repeats are only made less likely by the day-ordinal category
  plus random topic. The same topic recurs about every 8 × 5 days, and the fact text itself
  is never compared.
- `DuplicateDetector.is_duplicate_story(content)` (text hash,
  `src/dshorts/utils/duplicate_detector.py:117-123`) **exists but has no caller**.
- What is enforced: file-level duplicate blocking at upload (story PNG hash, reel size +
  **tail** hash, because all reels share the intro head; `duplicate_detector.py:9-12`, `:125-149`),
  and footage reuse tracking (`ClipUsageTracker`, `src/dshorts/utils/clip_usage_tracker.py:77-153`).

### Languages
English (source/verification language) + Persian/Farsi (translation, "non-literal"). The audience is
Persian speakers (Iranians and Afghans) in Vienna. German is not used anywhere.

### State at archive time
No AI key in `.env`. STATUS.md (2026-11-30) says "No AI key in `.env` → Daily Fact deferred".
Logs repeat "No AI key set (GEMINI_API_KEY / OPENAI_API_KEY both empty in .env)" 7×.

---

## 2. Brand

### Fonts (`assets/fonts/`)
| File | Use | Config |
|---|---|---|
| `assets/fonts/Montserrat-Bold.ttf` (177 KB) | All Latin text, watermark tile text | `FONT_PATH`, `settings.py:404-406`; `WATERMARK_TILE_FONT_PATH`, `:252-255` |
| `assets/fonts/Vazirmatn-Bold.ttf` (120 KB) | All Persian text | `PERSIAN_FONT_PATH`, `settings.py:408-410` |

Persian is shaped with `arabic_reshaper` + `python-bidi` and drawn right-aligned. Font fallback order is
documented in `core/story_designer.py:13-25`, with glyph-testing for "ا".

### Colors
| Name | RGB(A) | Hex | Used for | Where |
|---|---|---|---|---|
| GOLD_COLOR | (255,215,0) | `#FFD700` | Story title, separators, tagline | `settings.py:853`; `story_designer.py:174`, `:190`, `:694`, `:708` |
| WHITE_COLOR | (255,255,255) | `#FFFFFF` | Story English body | `settings.py:854`; `story_designer.py:240` |
| Handle | (180,160,0) | `#B4A000` | Story handle line | `story_designer.py:297` |
| Source line | (200,200,200) | `#C8C8C8` | Story citation | `story_designer.py:804` |
| Anti-crop signature | (255,255,255,90) | `#FFFFFF` @ 35 % | Story brand line under English text | `story_designer.py:747` |
| Text boxes | black, alpha 170 (story), 82 (reel caption, preset), 125 (hook), 160 (tagline strip) | `#000000` | Backgrounds | `story_designer.py:100`, `:687`; `overlay_engine.py:213`, `:392` |
| Story overlay | black, alpha 110 | `#000000` | Darkening over photo | `settings.py:852` |
| Reel caption text | (255,255,255,245), stroke black 145 | `#FFFFFF` | Reel main caption | `overlay_engine.py:228-230` |
| Reel sub-line | (255,215,0,225) | `#FFD700` | Handle under the reel caption | `overlay_engine.py:237` |
| Watermark tile | white, opacity 0.03 | `#FFFFFF` @ 3 % | Forensic tile | `settings.py:264-277` |

Color grade: teal-orange LUT `assets/cinematic_grade_w0200.cube` applied via ffmpeg `lut3d` (`media/color_grade.py`).

### Logo, intro, watermark
- **Logo intro**: configured as `assets/logo_intro.mp4` (preferred) or `assets/logo.png`
  (3.0 s, 0.4 s fade) (`settings.py:416-433`). **Neither file exists** in the archive, and `.env` has
  `LOGO_INTRO_ENABLED=0`. Rule: never on Daily Fact (`media/logo_intro_builder.py`).
- **Watermark** (`media/watermark_module.py:1-30`, settings `settings.py:170-277`), two layers:
  1. Badge `assets/watermark/wien_vibes_glass_watermark.png` (83 KB): 6.5 % of frame width,
     opacity multiplier 2.0 on the PNG's own alpha. It moves every 6 s between `top_left → top_right → mid_left`
     with a 15 % inset on vertical video (`:66-67`), and `top_right → bottom_right → bottom_left` with a 5 % inset on 16:9 (`:71-72`).
  2. Tile: text `@wien.vibs`, Montserrat at 1.8 % of width, 3 % opacity, rotated −28°,
     brick spacing 30 % × 22 % across the whole frame.
- Story anti-crop signature: `WATERMARK_TEXT` at size 22 under the English block (`story_designer.py:717-752`).

### On-screen sizes and positions
**Story PNG** (1080×1920, `core/story_designer.py`)
| Element | Font / size | Position |
|---|---|---|
| Title | Montserrat 70, gold, 2 px black stroke | centre x, y = 55 % of height (`:170`) |
| Separator | gold, 2 px | x 150 to w−150, 18 px under title (`:185-192`) |
| English body | Montserrat 45, shrinks by 4 down to 24 | 28 px under separator, rounded box (pad 24, radius 24) (`:193-246`) |
| Persian body | Vazirmatn 38, shrinks to 24, line spacing 1.5 | ≥ 30 px under English and never above 65 % of height (`:259-276`) |
| Tagline strip | Vazirmatn 38, gold | h−82 (normal) / h−105 (compact) (`:675-713`) |
| Handle | Montserrat 28, `#B4A000` | h−40 (h−20 with tagline) (`:288-300`) |
| Source line | Montserrat 22, `#C8C8C8` | 42 px above handle (`:97`, `:754-804`) |
| Safe margins | L/R 90, top 60, bottom 120 (150 with tagline + source) | `:82-89` |

**Reel/Short video overlay** (`media/overlay_engine.py`)
| Element | Size | Position |
|---|---|---|
| Caption box | radius 26, height 140 | x 90 to w−90 (safe right margin), top = 125/1920 of height (`:205-214`) |
| Main caption | Montserrat 54 (fits down to 24) | box top + 27 (`:224-231`) |
| Handle sub-line | Montserrat 30, gold | box top + 88 (`:233-238`) |
| Hook text | Montserrat 72 | box from 66 % of height (`:379-407`) |

### Every asset file (outside the footage folders)
| Path | Size |
|---|---|
| `assets/fonts/Montserrat-Bold.ttf` | 177 KB |
| `assets/fonts/Vazirmatn-Bold.ttf` | 120 KB |
| `assets/watermark/wien_vibes_glass_watermark.png` | 83 KB |
| `assets/cinematic_grade_w0200.cube` | 983 KB |
| `assets/models/ssd_mobilenet/MobileNetSSD_deploy.caffemodel` | 22.6 MB |
| `assets/models/ssd_mobilenet/MobileNetSSD_deploy.prototxt` | 31 KB |
| `assets/music/instagram/An energetic, high-tempo Electronic Danc (1).mp3` | 675 KB |
| `assets/music/instagram/An energetic, high-tempo Electronic Danc (2).mp3` | 1.2 MB |
| `assets/music/instagram/An energetic, high-tempo Electronic Danc (3).mp3` | 792 KB |
| `assets/music/instagram/Where the Road Goes.mp3` | 6.0 MB |
| `assets/music/instagram/used/An energetic, high-tempo Electronic Danc.mp3` | 573 KB |
| `assets/music/instagram/used/Cycling, High-Energy, 125 BPM, Electroni.mp3` | 745 KB |
| `assets/music/youtube/used/` (same 6 tracks as above) | 10.0 MB total |
| `data/calendar_events.json` | 39 entries |

The music file names look like prompt titles from an AI music generator. Their licence and origin are not
documented in the repo, so they should be checked before reuse. Footage folders are covered in section 5.

---

## 3. Publishing

| Platform | Method / library | Official API? | State at archive time | Where |
|---|---|---|---|---|
| **Instagram** (Stories + Reels) | `instagrapi` (private mobile API), username/password or browser `sessionid` cookie | **No** | Repeatedly blocked: "Your version of Instagram is out of date" (instagrapi #2773/#2791), challenges, cooldowns. Recovered 2026-09-15 with a fresh browser `sessionid`. **Disabled now**: `INSTAGRAM_UPLOAD_ENABLED=false`, no session files. An official Graph API backend exists only on the unmerged branch `origin/feature/instagram-graph-api` (commit `728e01e`, `platforms/instagram_graph_uploader.py`, +1,276 lines) | `platforms/instagram_uploader.py:54-89`, `:227-229`, `:325-357`; STATUS.md:1325-1367, :569 |
| **Facebook** (Page Reels + 16:9 video) | `requests` against Graph API: `video_reels` 3-phase upload (start → `rupload.facebook.com` → finish), resumable `videos` upload for long-form, `.pending.json` crash reconciliation | **Yes** (Graph API, default `v26.0`) | Worked (Reels uploaded during September 2026, STATUS.md:3824, :4439). **Disabled now**: `FACEBOOK_UPLOAD_ENABLED=false` (default false) | `platforms/facebook_uploader.py:11-22`, `:97-98`, `:249-287`, `:789`, `:885`; settings `:126-157` |
| **YouTube** (Shorts + long-form) | `google-api-python-client` + OAuth installed-app flow, scope `youtube`; uploads **private**, later `--publish` makes N public | **Yes** (Data API v3) | Worked (e.g. `yt_fact_20260912_122434.mp4`, STATUS.md:3842). No token or client secret on disk now | `platforms/youtube_uploader.py:35-49`, `:193`, `:271-323`, `:457-515`, `:771`; settings `:910-911` |
| **TikTok** | **No upload code.** Only writes `.tiktok.txt` caption sidecars for manual posting | n/a | Caption files only | `scripts/auto_daily.py:34`; `scripts/tiktok_captions_menu.py` |

`SAFE_MODE` (`settings.py:164-167`, `.env`: `SAFE_MODE=true`) blocks all uploads and even Instagram login (`instagram_uploader.py:306-307`).

### Orchestration
- `scripts/run_daily.py` is the daily pipeline: build stories, Daily Fact video, Street Video and Reel, then
  upload with `--upload-instagram/--upload-youtube/--upload-facebook/--upload-all`. `--publish` makes
  private YouTube videos public. `--shutdown-after` runs `shutdown /s /t 120` (`:9-17`, `:1512-1531`).
- Facebook gotcha: `run_daily.py:1063` `_upload_facebook_video()` is a **second, independent**
  Facebook path next to `scripts/facebook_upload.py`. Fixes had to be made twice (old `.claude/CLAUDE.md`).
- `scripts/upload_all.py` / `Upload_All.bat`: upload everything pending; errors on one platform don't stop the others.

### Scheduling
- **Windows Task Scheduler** via `setup_scheduler.ps1`: task "DShorts Daily Auto", daily at `-RunAt`
  (default 10:00; examples use 16:00), runs `.venv\Scripts\python.exe scripts\run_daily.py --upload-all
  --shutdown-after`, 3 h limit, 1 restart after 30 min, `-WakeToRun` (`setup_scheduler.ps1:27-99`).
  **Not registered on this machine now**: `Get-ScheduledTask` found no DShorts task.
- **GitHub Actions** (no publishing):
  - `.github/workflows/tests.yml`: `on: push, pull_request`, ubuntu, `pytest tests/ -q` plus a `realrender` job.
  - `.github/workflows/weekly-review.yml`, quoted:
    ```yaml
    on:
      schedule:
        - cron: "0 5 * * 0" # 07:00 Vienna in CEST (summer)
        - cron: "0 6 * * 0" # 07:00 Vienna in CET (winter)
      workflow_dispatch: {}
    ```
    Runs `scripts/weekly_review.py` (TODO sweep, dead config, tests) and files a GitHub Issue.

### Telegram
Failure alerts only, with no content delivery or approvals. `send_telegram_alert()` POSTs to
`api.telegram.org/bot<TOKEN>/sendMessage` (`src/dshorts/utils/helpers.py:351-387`; the token is masked in error text).
It is called from `_alert_stage_failure()` (`scripts/run_daily.py:83`), which first records to
`storage/error_log.jsonl` (`utils/error_tracker.py`). Variables: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` (`settings.py:102-103`).

---

## 4. Secrets (names only)

| Where | Found |
|---|---|
| `D:\DShorts_Core\.env` | 4 keys, all non-secret flags: `SAFE_MODE`, `INSTAGRAM_UPLOAD_ENABLED`, `FACEBOOK_UPLOAD_ENABLED`, `LOGO_INTRO_ENABLED` |
| Windows **User** environment variables matching GEMINI/OPENAI/INSTAGRAM/FACEBOOK/TELEGRAM/TOKEN/KEY/GOOGLE/YOUTUBE/TIKTOK/SECRET/META | none |
| Windows **Machine** (system) environment variables, same pattern | none |
| Names returned by `gh secret list -R hamidmosawi77-max/DShorts_Core` | none (empty list, exit 0) |
| GitHub repo variables | none |
| `credentials/` folder (would hold `client_secrets.json`) | exists, **empty** |
| `storage/sessions/` (would hold `youtube_token.json`, `instagram_*.json`, `facebook_token.json`) | only `clip_usage.json`, `content_hashes.json`, `daily_pipeline_claimed_clips.json`; no credential files |

**Conclusion:** the real keys lived only in the old local `.env` and in `credentials/` and `storage/sessions/`.
That checkout was **lost**: STATUS.md:572-577 says "Recovery after the local project was lost … restored by a clean
`git clone`" on 2026-11-28. **No credential survived anywhere on this machine or on GitHub.** Every key has to be
re-issued for the new project.

Variable names the old code read (`.env.example` + `src/dshorts/config/settings.py:100-157`, `:445-473`):
`GEMINI_API_KEY`, `OPENAI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `INSTAGRAM_USERNAME`,
`INSTAGRAM_PASSWORD`, `INSTAGRAM_EMAIL`, `INSTAGRAM_PROXY`, `INSTAGRAM_SESSION_ID`, `INSTAGRAM_HANDLE`,
`FACEBOOK_PAGE_ID`, `FACEBOOK_PAGE_TOKEN`, `FACEBOOK_APP_ID`, `FACEBOOK_API_VERSION`, `COMMENTS_CHANNEL_ID`,
plus the YouTube OAuth files `credentials/client_secrets.json` and `storage/sessions/youtube_token.json`.
`INSTAGRAM_USERNAME`/`PASSWORD`/`SESSION_ID` must **not** be carried over (new rule 7: official APIs only).

---

## 5. Footage

- **Camera:** DJI Osmo Action 5 Pro (`encoder=DJI OsmoAction5 Pro` tag). Older docs and code also mention GoPro.
- **File naming:** `DJI_<YYYYMMDDhhmmss>_<4-digit counter>_D.MP4`, e.g. `DJI_20261110082602_0009_D.MP4`.
  Intake clips: `<source stem>_clip<N>.mp4`.
- **Storage:**
  - New raw files go to `assets/dji_raw/` (`DJI_RAW_DIR`, `settings.py:333-335`).
  - Processed sources are archived to `assets/dji_processed/` (`:336-338`).
  - 9:16 clips go to `assets/clips_ready/` and 16:9 clips to `assets/clips_ready_landscape/` (`:347-352`).
  - Used clips go to `assets/videos/raw/used/`.
  - Separate "processed" databases are kept in `logs/processed_videos*.json`.

### ffprobe (2 samples)
| | `assets/dji_raw/DJI_20261110082602_0009_D.MP4` | `assets/dji_processed/DJI_20261106182003_0007_D.MP4` |
|---|---|---|
| Container | MP4 (`isom`) | MP4 (`isom`) |
| Video | HEVC Main, `hvc1`, yuv420p 8-bit, BT.709 | HEVC Main, `hvc1`, yuv420p 8-bit, BT.709 |
| Resolution | 1920×1080 | 1920×1080 |
| FPS | 59.94 (60000/1001) | 59.94 (60000/1001) |
| Video bitrate | 38.4 Mb/s (total 40.2 Mb/s) | 37.7 Mb/s (total 39.5 Mb/s) |
| Duration | 2,012.6 s (33 min 33 s), 10.1 GB | 655.3 s (10 min 55 s), 3.2 GB |
| Audio | AAC-LC 48 kHz **mono**, 285 kb/s | AAC-LC 48 kHz **mono**, 285 kb/s |
| Extra streams | DJI metadata `djmd`, debug `dbgi`, timecode `tmcd`, 1280×720 MJPEG thumbnail | same |
| Created (UTC) | 2026-11-10 07:26:03 | 2026-11-06 17:20:03 |

STATUS.md also records some 4K HEVC sources (e.g. `DJI_20261112090909_0012_D`, 342 s, 3.2 GB) and some 10-bit clips,
which needed proxies (STATUS.md:79-83, :563-566). Not every file is 1080p 8-bit.

---

## 6. Reel pipeline

Libraries: **MoviePy 1.0.3** (composition), **ffmpeg** (cut, scale, `lut3d` grade, watermark overlay, loudnorm,
`vidstab`, `silencedetect`, scene detect; encoder `h264_amf` with `libx264` fallback), **OpenCV** (optical flow,
Laplacian sharpness, contours), **MobileNet SSD** Caffe model (person detection for subject-aware crop),
**Pillow** (text overlays), Gemini vision (optional overlay text).

Steps:
1. **Intake** (`src/dshorts/pipelines/intake/long_video_intake.py`): find cut candidates from audio silences
   (`silencedetect noise=-30dB d=0.5`, `:388-396`) and visual scene changes (`select='gt(scene,0.4)'` on a 320 px proxy,
   `:416-428`). Plan segments of ideally 25 s, min 12 s, max 35 s, snapping to natural cuts (`:382-491`).
   Split into clips: portrait mode is cropped to 1080×1920, landscape mode is cut only.
2. **Clip scoring** (`clip_scoring.py:45-70`): metadata only, no frame decode.
   +0.4 for 15-35 s, +0.3 for > 2 MB, −0.5 for < 10 s, −0.3 for < 500 KB.
3. **Scene planning** (`media/scene_planner.py`):
   - Scene count comes from target duration ÷ `TARGET_SCENE_DURATION_VERTICAL`, minimum 3.0 s per scene (`:241-310`).
   - Durations are beat-synced to the music, with a rhythmic fallback.
   - A chronological sample is taken across the pool (`:185-205`).
   - The **hook opener** is the clip with the best motion/contrast/brightness score in its first 3 s (`:1332-1364`).
   - Clips are reordered for colour variety, duplicate scenes are avoided, and the loop ending is fixed
     (time-reverse / 0.75× slow-motion / offset zoom, `:50-51`).
   - Clip features are cached per file (`media/clip_feature_cache.py`).
4. **Per-scene processing:**
   - two-pass `vidstab` stabilisation when motion variance is high (`media/stabilizer.py:449-469`, cached in `storage/stabilized_cache`);
   - subject-aware 9:16 crop (`media/crop_engine.py:150-183`);
   - smart zoom from optical flow and sharpness (`media/smart_effects.py:369-506`).
5. **Overlays:** caption box + handle, optional hook text, optional per-scene dynamic subtitles (`media/overlay_engine.py`).
6. **Render** (`media/render_pipeline.py`):
   - Background music is built with ffmpeg for exactly the clip duration (random offset, volume 0.25, fades).
     Original audio is ducked when it is kept.
   - MoviePy writes the video, then ffmpeg scales to exactly 1080×1920 and applies the LUT, watermark and loudnorm.
   - The logo intro is optional.
   - **QualityGuard** checks resolution, duration (Reel ≥ 50 s), audio and black frames. Failures are quarantined to `storage/videos/failed/`.
7. Output examples: `storage/reels/ig_multi_20261201_124053.mp4`, 1080×1920, 30 fps, 54 s, AAC 48 kHz stereo,
   14 scenes, 11 min 19 s render (STATUS.md:20-27).

### Branch `fix/reel-scene-proxy-threshold` (PR #14, **open, not merged**)
- **Memory fix:** real runs on 2026-11-30 peaked at **8.2 GB private memory for a 14-scene Reel** on a 15.8 GB
  machine, because MoviePy keeps every scene's reader open (~0.6 GB per scene).
  - Commit `71ed3c6` extends the long-form "scene proxy + batching" memory bound to short-form renders
    with more than `SHORT_FORM_SCENE_PROXY_MIN_SCENES = 8` scenes (`media/scene_planner.py:53-61`).
  - Peak memory dropped to 4.07 GB (−50 %); wall time went up 44 %.
- **Content-loss fix:** MoviePy's `concatenate_videoclips(padding=-T)` cut T seconds at every batch boundary.
  It dropped 0.3 s per batch and pushed a 12-scene render below the 50 s QualityGuard floor.
- **Golden test baselines:** recaptured in `5da7b6a`.

---

## 7. Known problems

### TODO/FIXME/HACK
**None in the code.** The only matches are inside `scripts/weekly_review.py:13-111`, which is the TODO scanner itself.
Open issues were tracked in `BACKLOG.md`, `STATUS.md` and three `AUDIT_*.md` files instead.

### Log error patterns (last 30 days)
Recent logs start at the 2026-11-28 recovery: `storage/logs/dshorts.log` (7.7 MB), daily `2026112x.log`,
`storage/error_log.jsonl`. 78 warning/error lines in total. Grouped:
| Count | Pattern |
|---|---|
| 8 + 4 + 2 + 2 | Music folder empty / no music, so the video would be silent (`[facebook]`, `[youtube]`, `[instagram]`) |
| 8 + 8 | MoviePy "bytes wanted but 0 read … using the last valid frame" (known last-frame off-by-one) |
| 7 | `No AI key set (GEMINI_API_KEY / OPENAI_API_KEY both empty in .env)` |
| 7 | `COMMENTS_CHANNEL_ID not set in .env` |
| 5 + 2 + 2 | Beat sync degenerate / no music, so the rhythmic fallback was used |
| 4 | `short: nothing produced` |
| 2 + 2 + 2 + 1 | Street Video failed: ffmpeg filter error, QualityGuard quarantine (no audio track, sample rate None) |
| 1 | `h264_amf encode failed — retrying with CPU encoder libx264` |
| `error_log.jsonl` | 2026-11-28: 2× `MUSIC_NOT_FOUND`, 1× `RENDER_EXCEPTION`, 1× `RENDER_QUALITY_GUARD` |

Open items listed in STATUS.md head:
- PR #14 is unmerged.
- An intermittent test flake: `test_import_time_config_and_logger_stay_out_of_the_real_repo`.
- Repeat scenes are not stabilised.
- There is no HDR tone-mapping.
- The Instagram Graph API branch is unmerged.

Structural problems:
- There are two Facebook upload paths.
- `media/video_creator.py` is still about 1,700 lines.
- The test suite has 1,585 tests, which made changes slow.

### 10 most recent commits
```
9a15718 docs: record master merge and isolation-test flake in STATUS
79cfde0 Merge master into fix/reel-scene-proxy-threshold (resolve STATUS.md)
bb5c9bc docs: record the real Reel run under the short-form memory bound in STATUS
5da7b6a test(golden): recapture street_video and youtube_long after the scene-proxy change
b303c54 Merge pull request #13 from hamidmosawi77-max/fix/run-bat-tests-menu
a4e4209 fix(run.bat): working default test suite, real-ffmpeg opt-in, golden gate
71ed3c6 fix: bound short-form render memory and stop batching from cutting content
25605ee Merge pull request #12 from hamidmosawi77-max/docs/status-phase5-longvideo
cf9abba docs: record Phase 5 Long Video real run in STATUS
c5332c6 Merge pull request #11 from hamidmosawi77-max/docs/status-phase5-runs
```

---

## 8. Size

Total **68.3 GB in 23,223 files**, and **97 % of it is footage**.
| # | Folder | Size | What it is |
|---|---|---|---|
| 1 | `assets/` | 66.11 GB | all media |
| 2 | `assets/dji_raw/` | 41.44 GB | 3 unprocessed DJI files (9.6, 16.4, 16.4 GB) |
| 3 | `assets/dji_processed/` | 20.19 GB | 5 archived DJI sources (3.1-5.9 GB each) |
| 4 | `assets/videos/raw/used/` | 4.44 GB | 74 cut clips already used in renders |
| 5 | `storage/` | 1.33 GB | renders, caches, logs |
| 6 | `.venv/` | 0.87 GB | Python environment (0.83 GB site-packages) |
| 7 | `storage/videos/` | 0.78 GB | rendered outputs |
| 8 | `storage/videos/longform/` | 0.58 GB | 16:9 long videos |
| 9 | `storage/stabilized_cache/` | 0.41 GB | vidstab outputs |
| 10 | `storage/reels/` | 0.13 GB | Reels |

Code, docs and tests together are under 50 MB (`.git` is 0.03 GB). The raw footage is the only large thing
worth keeping, and it belongs on the HDD (`E:\ViennaDaily-raw`).
