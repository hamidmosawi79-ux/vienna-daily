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
