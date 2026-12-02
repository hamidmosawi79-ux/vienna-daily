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
| [0004](0004-stage-contracts.md) | Stage contracts: versioned pydantic models, validated at both ends of a boundary | Proposed |
| [0005](0005-plugin-registry.md) | Plugins: typed Protocols, registered explicitly in `config/plugins.yaml` | Proposed |
