# Vienna Daily

An automated pipeline that turns raw Vienna footage into daily short videos:
ingest, scene detection, editing, overlays, content, review and publishing.
It runs in `dry_run` mode by default, so nothing is published unless that is turned off explicitly.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements.txt -e ".[dev]"
.\.venv\Scripts\python.exe -m pre_commit install
.\.venv\Scripts\python.exe -m vienna_daily.devtools.pre_push_guard --install
copy .env.example .env   # then fill in values
```

Run tools as `python -m <tool>`: Windows Smart App Control blocks the unsigned
`.exe` launchers that pip writes into `.venv\Scripts`.

## Using the menu

Double-click `vienna.bat` in the project folder (or a desktop shortcut to it: the menu can make
one, item "Create a desktop shortcut"). Type a number and press Enter; after each task the menu
comes back. `0` exits.

- Groups: Health (doctor, version), Footage (scan, list, proxies), Daily fact (make, list
  pending, approve/reject), Safety (backup, list, restore), Maintenance (tests, update,
  rollback, database migration, desktop shortcut). Later stages appear when they exist.
- Every task shows the exact command first and its exit code after (`0 (OK)`).
- Risky tasks ask you to type a word exactly (e.g. `yes`, `RESTORE`, `MIGRATE` or the release
  tag); anything else cancels and nothing runs. Rollback and migration make a fresh backup
  first. Restore only writes into a NEW, empty folder.
- The backup item copies the files of data/store and the databases (content.db, publish.db,
  clips.db), and checks every copy.
- Only one heavy task runs at a time: across two open menus, and against `ingest --scan` or a
  run_detached job started elsewhere; none starts while a publish is running. After a crash
  the menu reports a STALE lock; item "Clear a stale job lock" removes it (type `CLEAR`). Update works only on `main` with no uncommitted changes.
- Errors are shown in plain words; the details go to `data/output/logs/menu.log`.

## Adding footage

The footage folder is `E:\used` (`source` in `config/ingest.yaml`); the pipeline only reads it.

1. COPY (never move) the new clips into a new subfolder named by the shooting date, e.g.
   `E:\used\2026-12-08\`. Keep the camera's file names: usable-area rules
   (`config/scenes.yaml`) match by file name.
2. Menu: Footage -> scan, then Footage -> proxies (or `python -m vienna_daily.ingest --scan
   --proxies`).

A clip that disappears from the folder keeps its row (status `missing`, never an error). A
clip at a new path gets its proxy made again: a proxy is trusted only for the row it was
made for (the fingerprint covers just the first and last MiB), so moving footage costs a
proxy rebuild (about 4x real time for 4K 120 fps, 19x for 1080p).

## Shot plans (Stage 6)

```powershell
.venv\Scripts\python.exe -m vienna_daily.scenes --date 2026-12-07 --dry-run   # show, write no plan
.venv\Scripts\python.exe -m vienna_daily.scenes --date 2026-12-07             # draft + contact sheet
.venv\Scripts\python.exe -m vienna_daily.scenes --approve shot-plan-2026-12-07-01.json
.venv\Scripts\python.exe -m vienna_daily.scenes --reject shot-plan-2026-12-07-01.json --note "why"
.venv\Scripts\python.exe -m vienna_daily.scenes --test-crop shot-plan-2026-12-07-01.json --shot s003
```

Plans are in `data/store/shot_plans/` (never changed); contact sheets in
`data/output/shot_plans/`. Approving refuses a plan that reuses shots of an approved plan
within 30 days (before or after its date): make the draft again.

## Render (Stage 7, first cut)

```powershell
.venv\Scripts\python.exe -m vienna_daily.render.proof --plan shot-plan-2026-12-07-02.json
.venv\Scripts\python.exe -m vienna_daily.render --plan shot-plan-2026-12-07-02.json --dry-run
.venv\Scripts\python.exe -m vienna_daily.render --plan shot-plan-2026-12-07-02.json
```

A render needs the APPROVED plan of a date, the APPROVED Daily Fact of that date, the footage
unchanged since the plan was made, and the proof sheet of that plan; `--dry-run` checks all four
and writes no video. The menu offers it too ("6 Later stages" -> Render, once this module exists):
it asks for the plan file name, since it runs the command with no arguments. Each profile becomes
`data/output/video/daily_fact_<date>_<profile>.mp4`, with the per-shot segments left in
`data/work/render/<plan>/`. Each video carries the shots' own sound, dipped to silence where
the picture dips to black and normalised to -14 LUFS (EBU R128, `audio:` in
config/render.yaml), and the Daily Fact's English and Persian text inside the profile's own
safe zone, for the window its `text:` gives (`render/text.py`). The QA gate and the render
manifest follow in Stage 7e-7f, and nothing is published before Stage 8.

## Update the lock file

After changing dependencies in `pyproject.toml`, reinstall without the lock and regenerate it.
`requirements.txt` is the lock (pip freeze output, exact pins); Dependabot updates it
(docs/EXTENDING.md, "Dependency updates"):

```powershell
.\.venv\Scripts\python.exe -m pip install -U -e ".[dev]"
.\.venv\Scripts\python.exe -m pip freeze --exclude-editable | Out-File -Encoding ascii requirements.txt
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Changes reach `main` only through pull requests with green CI: see `CONTRIBUTING.md`.
Releases are listed in `CHANGELOG.md`.
Design decisions are in `docs/adr/`, how to add profiles, platforms or fact sources in
`docs/EXTENDING.md`, and ideas that are not built in `docs/BACKLOG.md`.

Settings live in `config/settings.yaml`; secrets in `.env`. Progress is tracked in `STATUS.md`.
