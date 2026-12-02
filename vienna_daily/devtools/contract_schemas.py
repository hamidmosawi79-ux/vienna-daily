"""Check (default) or write the JSON Schema snapshots of the stage contracts (docs/adr/0004).

    .venv\\Scripts\\python.exe -m vienna_daily.devtools.contract_schemas           # check
    .venv\\Scripts\\python.exe -m vienna_daily.devtools.contract_schemas --write   # add missing

Every model in vienna_daily.contracts.CONTRACTS has a snapshot
docs/contracts/<CONTRACT>.v<VERSION>.schema.json. The check fails if a snapshot is missing or
differs from the model: a model that changes needs a new VERSION (and schema_version) and a
new snapshot; the old snapshots stay. --write adds missing snapshots only; it never
overwrites one (a changed model with an unchanged VERSION stays an error).
Descriptions are left out: rewording a docstring is not a contract change.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from vienna_daily.contracts import CONTRACTS, Contract

SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "docs" / "contracts"


def _without_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_without_descriptions(item) for item in node]
    return node


def snapshot_name(model: type[Contract], version: int | None = None) -> str:
    return f"{model.CONTRACT}.v{model.VERSION if version is None else version}.schema.json"


def schema_text(model: type[Contract]) -> str:
    schema = _without_descriptions(model.model_json_schema())
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def problems(models: Iterable[type[Contract]], folder: Path) -> list[str]:
    """What is wrong with the snapshots in `folder` (empty: all good)."""
    found = []
    for model in models:
        for version in range(1, model.VERSION):  # older snapshots are kept for good
            if not (folder / snapshot_name(model, version)).is_file():
                found.append(f"{snapshot_name(model, version)}: old snapshot missing (keep it)")
        path = folder / snapshot_name(model)
        if not path.is_file():
            found.append(f"{path.name}: missing (run contract_schemas --write)")
        elif path.read_text(encoding="utf-8") != schema_text(model):
            found.append(
                f"{path.name}: {model.__name__} changed but its VERSION is still "
                f"{model.VERSION}. Bump VERSION (and schema_version, with an upgrade step), "
                "then run contract_schemas --write. (If only pydantic was updated, the schema "
                "output itself may have changed: regenerate the snapshots in that update PR, "
                "without a version bump.)"
            )
    return found


def write_missing(models: Iterable[type[Contract]], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for model in models:
        path = folder / snapshot_name(model)
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(schema_text(model))
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.devtools.contract_schemas",
        description="Check (default) or add the JSON Schema snapshots of the stage contracts.",
    )
    parser.add_argument("--write", action="store_true", help="add missing snapshots")
    args = parser.parse_args(argv)
    if args.write:
        for path in write_missing(CONTRACTS, SNAPSHOT_DIR):
            print(f"wrote {path}")
    found = problems(CONTRACTS, SNAPSHOT_DIR)
    for problem in found:
        print(f"error: {problem}", file=sys.stderr)
    if not found:
        print(f"{len(CONTRACTS)} contract snapshots match the models.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
