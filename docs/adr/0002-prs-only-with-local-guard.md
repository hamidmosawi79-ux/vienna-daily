# 0002. Changes reach `main` only through pull requests

- Status: Accepted
- Date: 2026-12-02

## Context

`main` must always be a working, tested state that can be tagged and rolled back to. GitHub
branch protection is not available for this private repository on the free plan (HTTP 403).

## Decision

Every change is a feature branch and a pull request, merged only when CI is green and the
review bot has no open findings. A local pre-push hook
(`python -m vienna_daily.devtools.pre_push_guard --install`) refuses any push to
`refs/heads/main`. Hooks are never bypassed (`--no-verify` is not used).

## Example

```powershell
git switch -c foundation-3-config
# ... commit ...
git push -u origin foundation-3-config
gh pr create --base main
```

`git push origin HEAD:main` is refused by the guard.

## Consequences

The guard is local only: a clone without it installed can still push to `main`, so
`CONTRIBUTING.md` makes installing it part of setup. If the repository moves to a plan with
branch protection, required CI checks replace the guard (a new ADR).
