"""Common base of every stage contract (docs/adr/0004).

A contract is a frozen pydantic model with extra fields forbidden. Its ClassVars name it and
give its version: CONTRACT is the name ("fact_file") and VERSION the current schema version,
used for the committed JSON Schema snapshot docs/contracts/<CONTRACT>.v<VERSION>.schema.json.

File contracts (records written to disk) also carry the version in the data, as the field
`schema_version`; older versions are upgraded in memory by UPGRADES (one function per step),
newer ones are refused. Database row contracts carry no version in the data: the database's
version is PRAGMA user_version (docs/adr/0003, 0006).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import PydanticSerializationError, to_json


class ContractError(Exception):
    """Data does not match its contract; the message names where, which field and why."""


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    CONTRACT: ClassVar[str]
    VERSION: ClassVar[int]
    # Steps from version n to n+1 (index n), only for file contracts with `schema_version`.
    UPGRADES: ClassVar[tuple[Callable[[dict[str, Any]], dict[str, Any]], ...]] = ()


def describe_errors(error: ValidationError) -> str:
    parts = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "(record)"
        parts.append(f"field '{location}': {item['msg']}")
    return "; ".join(parts)


def validate[C: Contract](model: type[C], data: Any, where: str) -> C:
    """`data` as a `model`, upgraded first if it is an older file version. Every value
    that crosses a boundary goes through here (not through the model's constructor)."""
    if "schema_version" in model.model_fields:
        if not isinstance(data, Mapping):
            raise ContractError(f"{where}: expected an object, got {type(data).__name__}")
        data = dict(data)
        version = data.get("schema_version", 0)  # no key: written before contracts existed
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise ContractError(f"{where}: schema_version must be a whole number, got {version!r}")
        if version > model.VERSION:
            raise ContractError(
                f"{where}: {model.CONTRACT} is schema version {version}, this code knows up to "
                f"{model.VERSION} (update the code)"
            )
        for step in model.UPGRADES[version:]:
            data = step(data)
    # Strict, in JSON mode: a wrong type is refused, never converted ("yes" is not true,
    # "10" is not 10), while JSON arrays still fill tuple fields.
    try:
        payload = to_json(data)
    except PydanticSerializationError as exc:
        raise ContractError(f"{where}: not representable as JSON ({exc})") from exc
    try:
        return model.model_validate_json(payload, strict=True)
    except ValidationError as exc:
        raise ContractError(
            f"{where}: not a valid {model.CONTRACT} v{model.VERSION}: {describe_errors(exc)}"
        ) from exc
