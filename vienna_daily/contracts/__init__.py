"""Stage contracts: the versioned models data must match when it crosses a stage boundary
(docs/adr/0004). Every model in CONTRACTS has a committed JSON Schema snapshot in
docs/contracts/ (devtools/contract_schemas)."""

from vienna_daily.contracts.base import Contract, ContractError, validate
from vienna_daily.contracts.clip import ClipRecord, MediaInfo
from vienna_daily.contracts.fact import (
    FactFile,
    FactVerification,
    SourceRef,
    StoredFact,
    read_fact_file,
    write_fact_file,
)

# Every contract model; nested ones too, so a change to them also needs a version bump.
CONTRACTS: tuple[type[Contract], ...] = (
    ClipRecord,
    FactFile,
    FactVerification,
    MediaInfo,
    SourceRef,
    StoredFact,
)

__all__ = [
    "CONTRACTS",
    "ClipRecord",
    "Contract",
    "ContractError",
    "FactFile",
    "FactVerification",
    "MediaInfo",
    "SourceRef",
    "StoredFact",
    "read_fact_file",
    "validate",
    "write_fact_file",
]
