# Backlog

Ideas that are **not implemented** and not scheduled in `docs/PLAN.md`. An item moves into
the plan only by a decision of the lead; when it is built, it goes behind a feature flag in
config, default off (see `docs/EXTENDING.md`).

| Idea | Notes |
|---|---|
| Thumbnails | One still per output and platform, chosen from the shot plan, with the brand overlay; save beside that platform's video |
| SRT subtitles | Burned-in text already carries the fact; a separate SRT track for accessibility and platforms that index captions; save beside that platform's video |
| Music | Licensed background music only, ducked under any voice, loudness-normalised with the video |
| Scheduling | Publish at a set local time per platform (still after approval, never automatically) |
| Analytics | Read views and retention through the official platform APIs; read only |
| 4:5 feed format | A third output profile (1080×1350) for feeds; a config-only profile once Stage 7 exists |
| Slow motion from 120 fps sources | The 4K clips are 119.88 fps; slow-motion shots behind a feature flag, default off. Proxies stay 30 fps for shot selection (performance PR after Stage 5.5) |
