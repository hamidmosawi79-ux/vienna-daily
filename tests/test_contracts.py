"""Stage 5.5 item 1: stage contracts (docs/adr/0004)."""

import json
import runpy
import sqlite3
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from vienna_daily.content.store import FactStore, StoreError
from vienna_daily.contracts import (
    CONTRACTS,
    ClipRecord,
    Contract,
    ContractError,
    FactFile,
    StoredFact,
    read_fact_file,
    validate,
    write_fact_file,
)
from vienna_daily.devtools import contract_schemas
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.index import ClipIndex

FIXTURES = Path(__file__).parent / "contracts" / "fixtures"


def fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


# ------------------------------------------------------------------ every contract model


@pytest.mark.parametrize("model", CONTRACTS, ids=lambda m: m.CONTRACT)
def test_every_contract_is_frozen_and_strict(model: type[Contract]) -> None:
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("extra") == "forbid"
    assert isinstance(model.CONTRACT, str) and model.VERSION >= 1


@pytest.mark.parametrize("model", CONTRACTS, ids=lambda m: m.CONTRACT)
def test_file_contracts_carry_their_version(model: type[Contract]) -> None:
    field = model.model_fields.get("schema_version")
    if field is None:
        return  # a row/nested contract: no version in the data
    assert field.default == model.VERSION
    assert len(model.UPGRADES) == model.VERSION  # one step per older version (0 -> 1, ...)


def test_a_frozen_contract_cannot_change() -> None:
    fact = validate(FactFile, fixture("fact_file_v1.json"), "fixture")
    with pytest.raises(ValidationError, match="frozen"):
        fact.english = "changed"  # the point: assignment must fail


def test_snapshots_match_the_models() -> None:
    """CI fails here if a contract changes without a version bump and a new snapshot."""
    assert contract_schemas.problems(CONTRACTS, contract_schemas.SNAPSHOT_DIR) == []


# ---------------------------------------------------------------------- snapshot tool


class _Toy(Contract):
    CONTRACT: ClassVar[str] = "toy"
    VERSION: ClassVar[int] = 2

    a: int


def test_a_changed_model_without_a_bump_is_reported(tmp_path: Path) -> None:
    (tmp_path / "toy.v1.schema.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "toy.v2.schema.json").write_text('{"changed": true}\n', encoding="utf-8")
    [problem] = contract_schemas.problems([_Toy], tmp_path)
    assert "changed but its VERSION is still 2" in problem


def test_missing_snapshots_are_reported_and_written_without_overwriting(tmp_path: Path) -> None:
    found = contract_schemas.problems([_Toy], tmp_path)
    assert found == [
        "toy.v1.schema.json: old snapshot missing (keep it)",
        "toy.v2.schema.json: missing (run contract_schemas --write)",
    ]
    assert contract_schemas.write_missing([_Toy], tmp_path) == [tmp_path / "toy.v2.schema.json"]
    (tmp_path / "toy.v2.schema.json").write_text("{}\n", encoding="utf-8")
    assert contract_schemas.write_missing([_Toy], tmp_path) == []  # never overwrites
    assert (tmp_path / "toy.v2.schema.json").read_text(encoding="utf-8") == "{}\n"


def test_descriptions_are_not_part_of_the_snapshot() -> None:
    class Described(Contract):
        """A docstring is a description."""

        CONTRACT: ClassVar[str] = "described"
        VERSION: ClassVar[int] = 1
        a: list[int]

    assert "description" not in contract_schemas.schema_text(Described)


def test_the_tool_checks_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for old in contract_schemas.SNAPSHOT_DIR.glob("*.v*.schema.json"):  # kept older versions
        model = next((m for m in CONTRACTS if old.name.startswith(f"{m.CONTRACT}.v")), None)
        if model is not None and old.name != contract_schemas.snapshot_name(model):
            (tmp_path / old.name).write_bytes(old.read_bytes())
    monkeypatch.setattr(contract_schemas, "SNAPSHOT_DIR", tmp_path)
    assert contract_schemas.main([]) == 1
    assert "missing" in capsys.readouterr().err
    assert contract_schemas.main(["--write"]) == 0
    assert f"{len(CONTRACTS)} contract snapshots match" in capsys.readouterr().out


def test_the_tool_runs_as_a_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["contract_schemas"])
    monkeypatch.delitem(sys.modules, "vienna_daily.devtools.contract_schemas", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("vienna_daily.devtools.contract_schemas", run_name="__main__")
    assert exit_info.value.code == 0


# ------------------------------------------------------------------------- fact files


@pytest.mark.parametrize("name", ["fact_file_v0.json", "fact_file_v1.json"])
def test_every_supported_version_is_read(name: str) -> None:
    fact = read_fact_file(FIXTURES / name)
    assert (fact.schema_version, fact.status, fact.sources[0].url) == (
        1,
        "approved",
        "https://www.wien.gv.at/sample",
    )


def test_an_old_file_is_upgraded_in_memory_only(tmp_path: Path) -> None:
    path = tmp_path / "fact.json"
    path.write_bytes((FIXTURES / "fact_file_v0.json").read_bytes())
    before = path.read_bytes()
    assert read_fact_file(path).schema_version == 1
    assert path.read_bytes() == before


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    fact = read_fact_file(FIXTURES / "fact_file_v0.json")
    write_fact_file(tmp_path / "out" / "fact.json", fact)
    assert read_fact_file(tmp_path / "out" / "fact.json") == fact
    assert json.loads((tmp_path / "out" / "fact.json").read_text(encoding="utf-8")) == fixture(
        "fact_file_v1.json"
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_version": 2}, "is schema version 2, this code knows up to 1"),
        ({"schema_version": "1"}, "schema_version must be a whole number"),
        ({"schema_version": True}, "schema_version must be a whole number"),
        ({"schema_version": -1}, "schema_version must be a whole number"),
        ({"surprise": 1}, "field 'surprise': Extra inputs are not permitted"),
        ({"english": ""}, "field 'english'"),
        ({"status": "published-ish"}, "field 'status'"),
        ({"date": "30.11.2026"}, "field 'date'"),
        ({"sources": []}, "field 'sources'"),
        ({"token_usage": {"total": "many"}}, "field 'token_usage.total'"),
    ],
)
def test_invalid_fact_files_are_refused(change: dict[str, Any], message: str) -> None:
    data = {**fixture("fact_file_v1.json"), **change}
    with pytest.raises(ContractError, match=message):
        validate(FactFile, data, "sample.json")


def test_a_fact_file_must_be_an_object_and_readable(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="expected an object, got list"):
        validate(FactFile, [], "sample.json")
    with pytest.raises(ContractError, match="cannot read the fact file"):
        read_fact_file(tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ContractError, match="cannot read the fact file"):
        read_fact_file(tmp_path / "bad.json")


# ---------------------------------------------------------------------- database rows


def test_an_invalid_fact_row_is_a_store_error(tmp_path: Path) -> None:
    db = tmp_path / "content.db"
    with FactStore(db, 0.6):
        pass
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
        " VALUES ('2026-12-01', 't', 'E.', 'P', '[]', 'approvd', 'now')"
    )
    conn.commit()
    conn.close()
    with FactStore(db, 0.6) as store, pytest.raises(StoreError, match="field 'status'"):
        store.get("2026-12-01")


def test_a_fact_row_with_broken_json_is_a_store_error(tmp_path: Path) -> None:
    db = tmp_path / "content.db"
    with FactStore(db, 0.6):
        pass
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO facts (date, topic, english, persian, sources, status, created_at)"
        " VALUES ('2026-12-01', 't', 'E.', 'P', '[broken', 'draft', 'now')"
    )
    conn.commit()
    conn.close()
    with FactStore(db, 0.6) as store, pytest.raises(StoreError):
        store.get("2026-12-01")


def test_an_invalid_clip_row_is_an_ingest_error(tmp_path: Path) -> None:
    db = tmp_path / "clips.db"
    with ClipIndex(db):
        pass
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO clips (path, name, size, mtime_ns, fingerprint, status, indexed_at)"
        " VALUES ('p', 'a.mp4', -1, 2, 'fp', 'ok', 'now')"
    )
    conn.commit()
    conn.close()
    with ClipIndex(db) as index, pytest.raises(IngestError, match=r"clips\.db row a\.mp4"):
        index.get("p")


def test_row_contracts_have_no_version_field() -> None:
    assert "schema_version" not in StoredFact.model_fields
    assert "schema_version" not in ClipRecord.model_fields


# ------------------------------------------------------- review fixes (PR #9 findings)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sources": [{"title": "t", "url": "u", "resolved": "yes"}]}, "sources.0.resolved"),
        ({"token_usage": {"total": "10"}}, "token_usage.total"),
        ({"token_usage": {"total": 5.0}}, "token_usage.total"),
        ({"date": "2026-02-31"}, "field 'date'"),
        ({"english": 7}, "field 'english'"),
    ],
)
def test_wrong_types_are_refused_not_converted(change: dict[str, Any], message: str) -> None:
    """Finding 4: strict validation; no silent conversion of what a file or row says."""
    data = {**fixture("fact_file_v1.json"), **change}
    with pytest.raises(ContractError, match=message):
        validate(FactFile, data, "sample.json")


def test_an_explicit_version_0_is_upgraded() -> None:
    """Finding 3: the upgrade sets schema_version 1 even if the file says 0."""
    data = {**fixture("fact_file_v0.json"), "schema_version": 0}
    assert validate(FactFile, data, "sample.json").schema_version == 1


def test_values_that_are_not_json_are_refused() -> None:
    with pytest.raises(ContractError, match="not representable as JSON"):
        validate(FactFile, {**fixture("fact_file_v1.json"), "models": {"a": object()}}, "x")


def test_a_failed_write_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 1: the file is replaced in one step; a failure leaves the old one intact and
    no temporary file behind."""
    fact = read_fact_file(FIXTURES / "fact_file_v1.json")
    path = tmp_path / "fact.json"
    write_fact_file(path, fact)
    before = path.read_bytes()

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    changed = fact.model_copy(update={"english": "Changed."})
    with pytest.raises(OSError, match="disk full"):
        write_fact_file(path, changed)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fact.json"]
