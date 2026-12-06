# Contributing

The rules in `CLAUDE.md` apply to every change. This file covers how changes reach `main`.

## Pull requests only

- **Never push to `main`.** Every change goes on a feature branch and through a pull request.
- **Merge only when CI is green.** CI (`.github/workflows/ci.yml`) runs ruff, ruff format, mypy
  (strict) and pytest (coverage ≥ 90%). It is the final authority, also when a local tool is
  blocked (e.g. by Smart App Control).
- **Never bypass a hook** (`--no-verify` or anything like it). If a hook fails, fix the cause.
- Keep PRs small: one logical change each.

GitHub branch protection is not available for this repository (private, free plan), so the
rule is enforced locally by a pre-push hook that refuses any push that would update or delete
`main` (all refs are checked, including `feature:main`). Tags and feature branches are allowed.

## Setup (once per clone)

```powershell
.\.venv\Scripts\python.exe -m pre_commit install
.\.venv\Scripts\python.exe -m vienna_daily.devtools.pre_push_guard --install
```

The first installs the commit hooks (`.pre-commit-config.yaml`: ruff, mypy, pytest,
secret scan, and file checks: yaml/toml syntax, trailing whitespace, end of file, large files,
private keys, merge conflicts). The file checks run from `.venv` as `python -m` (Smart App
Control blocks .exe launchers), so after a dependency change reinstall with
`pip install -c requirements.txt -e ".[dev]"`. The second installs `.git/hooks/pre-push`,
the "PRs only" guard.

## Workflow

```powershell
git switch main
git pull
git switch -c <short-topic>          # e.g. foundation-10-docs
# ... change, test ...
git commit                           # hooks run here
git push -u origin <short-topic>
gh pr create --base main
gh pr checks --watch                 # wait for green CI
gh pr merge --merge --delete-branch  # only when CI is green
```

After a merge that changes behaviour, add an entry to `CHANGELOG.md` and update `STATUS.md`.

## Long-running jobs

Jobs that run for more than a few minutes (e.g. `ingest --scan --proxies` on real footage):

- **Own worktree at the exact commit**, never the checkout you are working in, and never switch
  branches under a running job or with uncommitted changes:
  `git worktree add --detach D:\ViennaDaily-wt\<name> <sha>`.
- **Detached from the session**, with `vienna_daily.devtools.run_detached` (it starts the job
  through WMI, outside the caller's process tree):

  ```powershell
  .\.venv\Scripts\python.exe -m vienna_daily.devtools.run_detached `
      --worktree D:\ViennaDaily-wt\<name> --log D:\ViennaDaily-wt\<name>.log `
      -- vienna_daily.ingest --scan --proxies
  ```

  A session or terminal that ends cannot kill it, and the PC does not sleep while it runs.
  (Why: the first real ingest run was killed when the session that started it ended, and the
  next one paused for 2 h while the PC slept.)
- **Own log with the commit SHA**: the log (UTF-8) starts with `sha=...` and ends with
  `exit=...`; quote both when reporting the run.
- **One heavy job at a time**: every run_detached job holds the heavy-job lock
  (`menu-job.lock` in the repository's `.git` folder, shared by every worktree;
  core/job_lock), like the menu and `ingest --scan`. A busy lock makes the job exit 1 with the
  reason in its log. A commit without `core/job_lock.py` is not started. The lock stays
  "running" while any process working under it runs (also a child whose parent was killed).
  After a crash it is STALE: check what the job left half done, then
  `python -m vienna_daily.core.job_lock clear` (or the menu). `clear --force` only for a lock
  that can never end by itself (e.g. written under the computer's old name).
- Remove the worktree when done: `git worktree remove D:\ViennaDaily-wt\<name>`.
