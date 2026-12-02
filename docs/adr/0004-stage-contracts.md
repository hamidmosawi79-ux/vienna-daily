# 0004. Stage contracts: versioned pydantic models, validated at both ends of a boundary

- Status: Accepted (checkpoint B, 2026-12-02, with the lead's amendments)
- Date: 2026-12-02

## Context

Stages hand data to each other through files and database rows: ingest -> `clips.db` rows,
content -> the fact JSON and `content.db`, and later scenes -> shots, edit -> render jobs, and
publish. Today these are dataclasses with hand-written checks. The fact JSON
(`2026-12-02_daily_fact.json`) has no `schema_version`. A field renamed in one stage breaks
the next stage only at run time, often far from the cause. pydantic 2 is in
`requirements.lock` already, but only as a dependency of google-genai.

## Decision

- **One model per boundary.** Each model lives in `vienna_daily/contracts/` (`fact.py`,
  `clip.py`, and later `shot.py`, `render_job.py`, `publish_job.py`). Each is a pydantic v2
  model with `extra="forbid"` and `frozen=True`. pydantic becomes a direct, pinned dependency.
- **Models are frozen (immutable).** A changed record is a new object (`model_copy(update=...)`),
  never a mutation. A test checks that every contract model is frozen and forbids extra
  fields.
- **`schema_version` on every record that leaves a stage as a file**, as
  `schema_version: Literal[N]`. Each contract has its own number, starting at 1.
  - Database rows carry no per-row version. The database version is `PRAGMA user_version`
    (ADR 0003), and the store class turns rows into the contract model.
- **Where validation happens: at both ends of every boundary, and nowhere else.**
  - The producer builds the model before writing, so an invalid record is never written.
  - The consumer validates when reading (`Model.model_validate_json` / from a row).
  - Inside a stage, code works with the validated model and does not re-check.
- **Old versions are upgraded in memory on read, never rewritten in place.**
  - This follows the pattern of `core/config_schema.py`: one function per step, v0 -> v1,
    v1 -> v2. A file without `schema_version` is version 0.
  - A version newer than the code is refused ("update the code").
  - Approved facts on disk are never rewritten to upgrade them. A file is rewritten only when
    a human decision changes it (review sets the status), and it is then written in the
    current version.
- **Fail fast with a clear error.** `ContractError` names the file or row, the field and the
  problem, and the stage stops before doing any work.
- **Contract tests per boundary** (`tests/test_contracts.py`, fixtures in `tests/contracts/fixtures/`):
  - The producer's output validates.
  - The consumer accepts a fixture file of every supported version
    (`fact_file_v0.json`, `fact_file_v1.json`).
  - An unknown field, a wrong type and a newer version are each refused.
- **Schema snapshots.** The JSON Schema of every contract model is generated
  (`model_json_schema()`) and committed as `docs/contracts/<name>.v<N>.schema.json`.
  - A test regenerates each schema and compares it with the snapshot of the model's current
    `schema_version`.
  - If a model changes but its `schema_version` does not, the test fails. CI fails with it.
  - A deliberate change bumps `schema_version`, adds the new snapshot and keeps the old one.
  - `python -m vienna_daily.devtools.contract_schemas --write` writes a missing snapshot. It
    never overwrites an existing one.
  - Sample files of old versions (`tests/contracts/fixtures/fact_file_v0.json`, ...) are permanent
    fixtures. They are never edited or deleted, so every supported old version stays readable.
- **Approval is bound to the content.** Approving a fact stores the SHA-256 of its canonical
  serialization.
  - The canonical serialization is the content fields of the `Fact` model as compact JSON:
    keys sorted, UTF-8, no whitespace. The status, approval and audit fields are not part of
    it.
  - The hash is stored as `approved_sha256` in `content.db`. Adding that column is a
    migration of precious data: `0002`, applied only by `migrate_db --apply` (ADR 0006).
  - Every reader of an approved fact recomputes the hash: `FactStore.approved()` now, and the
    render stage later. A mismatch means the fact changed after approval. The approval is
    then invalid and the reader refuses with `ContractError`, naming the date and both hashes
    (`ApprovalError`, a `ContractError` and a `StoreError`). The same refusal applies when
    the database row and the fact file disagree, or the file is not marked approved.
  - Only human review records a decision: `FactStore.add()` stores new drafts only.
  - Re-approving (implemented in item 1b): `daily_fact --approve/--reject` accepts an
    approved fact whose approval is no longer valid, says why, and asks y/N again. Approving
    binds a new hash to the file under review; rejecting frees the date. A valid approval
    stays protected. This also repairs a crash between the database update and the file
    write (the row is approved, the file is not: invalid until reviewed again).
  - Tests:
    - changing any content field after approval makes `approved()` refuse;
    - render refuses such a fact;
    - changing the status or audit fields alone does not invalidate the approval.

## Example

```python
# vienna_daily/contracts/fact.py
class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    date: datetime.date
    topic: str = Field(min_length=1)
    english: str = Field(min_length=1)
    persian: str = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    status: Literal["draft", "approved", "rejected", "published"]
    ...


fact = read_fact(path)  # upgrades v0 -> v1 in memory, then Fact.model_validate(...)
```

The existing `2026-12-02_daily_fact.json` has no `schema_version`. It is read as version 0
and upgraded in memory to `Fact` v1; the file itself stays unchanged. A file with
`"schema_version": 2` is refused as `ContractError: ... is schema version 2, this code
knows up to 1 (update the code)`.

## Consequences

- A mismatch between stages becomes an immediate, named error at the boundary, not a wrong
  video later.
- Every change to a contract needs:
  - a version bump;
  - an upgrade function;
  - a fixture for the old version;
  - a CHANGELOG line.
- The models replace the hand-written dataclass checks and get no second layer of checks
  inside stages.
- A schema change cannot slip through unnoticed: CI compares every model with its committed
  snapshot.
- An approved fact cannot be edited quietly, by hand or by code. Re-approving is the only way
  to make a changed fact usable again.
- pydantic is pinned in `pyproject.toml` and `requirements.lock`. Dependabot proposes
  updates; they merge only on green CI (item 8).
