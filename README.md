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
