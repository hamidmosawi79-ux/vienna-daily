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

Double-click `vienna.bat` in the project folder (or a desktop shortcut to it). The main menu
contains five sections; choose a section to open its submenu. `0` in a submenu returns to the
main menu, and `0` in the main menu exits.
The menu's prompts and status messages are Persian and shaped for right-to-left display;
`vienna.bat` selects UTF-8 before launch. Exact commands and output from the underlying tools are
left unchanged. Rich colors the framed menu after Persian text shaping: headings are cyan,
the frame is yellow, choices are green, and exit/back options are red.

- Sections: Ingest & Analysis (footage scan/list/proxies and scene plans), Render & Stage 7d
  (render and privacy proof), Upload & Publish (YouTube, Instagram, TikTok, Facebook and
  simultaneous publish), Status & Reports (doctor, version, flags and daily facts), and Settings
  & Tools (backup, restore, tests, update, rollback, migration and desktop shortcut). Scene and
  privacy actions appear only when their command entry points exist.
- The platform submenu names are visible, but publishing integrations are not implemented yet;
  selecting one explains that no publish was attempted. The menu never fakes a successful upload.
- The render submenu recursively lists MP4s under `<output_dir>` (including test crops) and
  counts them separately from videos ready to upload. A video counts as ready only when its
  same-name JSON render manifest is valid, its path/size/SHA-256 match, and it has at least one
  successful QA check. Other videos stay listed as needing review; the inventory never uploads.
- The render chain organizes final outputs as
  `<output_dir>/<platform>/daily_fact_<date>/<profile>.mp4`. Every configured platform gets
  every render profile; manifests and platform-specific assets belong beside that platform's
  video. Previews and test crops remain separate. The final-render CLI is still pending.
- Every task shows the exact command first and its exit code after (`0 (OK)`).
- Risky tasks ask you to type a word exactly (e.g. `yes`, `RESTORE`, `MIGRATE` or the release
  tag); anything else cancels and nothing runs. Rollback and migration make a fresh backup
  first. Restore only writes into a NEW, empty folder.
- Shot-plan creation, approval/rejection, clip-range rejection and privacy proof have explicit
  prompts and confirmations. The menu does not offer a final video render until that stage's
  command-line workflow exists.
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
