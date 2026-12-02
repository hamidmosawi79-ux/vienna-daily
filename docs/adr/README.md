# Architecture decision records

One short file per decision that shapes how the code is built. Number them in order
(`NNNN-short-title.md`), never renumber, and never delete one: a changed decision gets a new
ADR whose status says which one it supersedes, and the old one is marked `Superseded by NNNN`.

Use [`template.md`](template.md). Keep each ADR to about one page, with one concrete example.

| # | Decision | Status |
|---|---|---|
| [0001](0001-record-decisions.md) | Record architecture decisions as ADRs | Accepted |
| [0002](0002-prs-only-with-local-guard.md) | Changes reach `main` only through pull requests | Accepted |
| [0003](0003-numbered-sql-migrations.md) | Database schema changes are numbered SQL migrations | Accepted |

Planned (Stage 5.5 checkpoint B, written before items 1 and 2 are coded): stage contracts
(`schema_version`, where validation happens) and the plugin registry (Protocols, registration
via config).
