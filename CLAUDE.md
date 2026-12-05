# Rules for this repo
1. Work on ONE module per stage. Never touch other modules unless the stage says so.
2. Never copy code from the old repo (D:\DShorts_Core). It is read-only reference.
3. Secrets only in .env. Never print, log, or commit secret values.
4. dry_run is true by default. Nothing is published unless dry_run is explicitly false.
5. Every module has tests. All tests must pass before any commit.
6. Python 3.12 inside .venv only. Never use the system Python.
7. Use official platform APIs only. No username/password logins to social platforms.
8. Update STATUS.md at the end of every stage.
9. If something is unclear or a step fails: stop and report. Do not guess.
10. Never bypass checks (no --no-verify, no disabling rules, no "type: ignore" without a written reason).
11. A stage is done only when ruff, mypy, pytest (≥90% coverage) pass locally AND GitHub CI is green.
12. On this machine Windows Smart App Control blocks unsigned .exe launchers.
    Always run tools as `.venv\Scripts\python.exe -m <tool>`. Never disable Smart App Control.
13. The project lives at D:\ViennaDaily. Never move or copy it elsewhere unless a stage says so.
14. Read logs only with `tail -n 200` or `grep`, never the whole file.

# Project map (reference; the rules above take precedence)
- `vienna_daily/`: pipeline package: ingest, scenes, edit, overlay, content, review, publish,
  pipeline, contracts, core, devtools. `tests/`: pytest suite. `config/`: settings (YAML).
- `assets/`: fonts, LUTs, watermark. `docs/`: PLAN, ADRs, EXTENDING, BACKLOG, contracts.
- `data/store`: precious (content.db, facts). `data/work`: rebuildable (clips.db, proxies).
  `data/output`: renders. Raw footage is outside the repo (config/ingest.yaml), read only.
- Commands (PowerShell, from the repo root):
  - Install: `.venv\Scripts\python.exe -m pip install -c requirements.lock -e ".[dev]"`
  - Install hooks (once per clone): `.venv\Scripts\python.exe -m pre_commit install` and
    `.venv\Scripts\python.exe -m vienna_daily.devtools.pre_push_guard --install`
  - Test: `.venv\Scripts\python.exe -m pytest`
  - Lint/format: `.venv\Scripts\python.exe -m ruff check .` and `... -m ruff format .`
  - Types: `.venv\Scripts\python.exe -m mypy`
  - All gates: `.venv\Scripts\python.exe -m pre_commit run --all-files`
  - Machine check (read only): `.venv\Scripts\python.exe -m vienna_daily.devtools.doctor`

# Output targets (planned target, not yet implemented)
Every video in two formats:
- Long YouTube video, about 3 minutes, 1920x1080.
- Vertical video for Reels/TikTok, 1080x1920.
