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
