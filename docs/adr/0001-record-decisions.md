# 0001. Record architecture decisions as ADRs

- Status: Accepted
- Date: 2026-12-02

## Context

The project is built stage by stage, often by an AI agent working from `docs/PLAN.md` and
`STATUS.md`. Decisions made in one stage (how data is stored, how stages talk to each other)
must still be known, with their reasons, when a later stage is built. Chat history and commit
messages are not a reliable place for that.

## Decision

Every decision that constrains later code is written as a short ADR in `docs/adr/`, reviewed
in the same pull request as the code it describes (or before the code, at a checkpoint).

## Example

[0003](0003-numbered-sql-migrations.md) records why schema changes are numbered SQL files and
not ad-hoc `ALTER TABLE` statements.

## Consequences

A new contributor (person or agent) reads `docs/adr/` before changing architecture. Changing
a decision means writing a new ADR, not editing history.
