"""render.inputs (7a): only an approved plan, an approved fact and unchanged, reachable
sources start a render."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_approval import DAY as FACT_DAY
from test_approval import content, edit_file, store  # noqa: F401  (fixtures)
from test_scenes_plan import CLIPS, DAY, META, PROFILES, SETTINGS, fake_measures

from vienna_daily.content.store import FactStore
from vienna_daily.contracts import ShotPlan
from vienna_daily.contracts.fact import fact_file_path
from vienna_daily.ingest.index import fingerprint
from vienna_daily.render.inputs import (
    RenderInputError,
    approved_fact,
    approved_plan,
    check_sources,
    plan_ref,
)
from vienna_daily.scenes import plan as plan_module
from vienna_daily.scenes.plan import build_plan, write_plan

AT = "2026-12-07T09:00:00+01:00"


def footage(root: Path) -> list[Any]:
    """The test clips as real (tiny) files under `root`, with matching fingerprints."""
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for record in CLIPS:
        path = root / record.name
        path.write_bytes(record.name.encode() * 100)
        size = path.stat().st_size
        changes = {"path": str(path), "size": size, "fingerprint": fingerprint(path, size)}
        records.append(record.model_copy(update=changes))
    return records


def a_plan(root: Path) -> ShotPlan:
    return build_plan(DAY, footage(root), fake_measures, SETTINGS, PROFILES, {}, META)


def test_only_an_approved_plan_is_rendered(tmp_path: Path) -> None:
    folder = tmp_path / "shot_plans"
    plan = a_plan(tmp_path / "used")
    first, second = folder / "shot-plan-2026-12-10-01.json", folder / "shot-plan-2026-12-10-02.json"
    write_plan(first, plan)
    with pytest.raises(RenderInputError, match="is not decided: only an APPROVED"):
        approved_plan(folder, first.name)
    plan_module.decide(first, "rejected", 30, AT)
    with pytest.raises(RenderInputError, match="is rejected"):
        approved_plan(folder, str(first))
    write_plan(second, plan)
    plan_module.decide(second, "approved", 30, AT)
    item = approved_plan(folder, str(second))  # a path is reduced to its name
    assert item.path == second
    ref = plan_ref(item)
    assert (ref.role, ref.sha256, ref.size) == ("shot_plan", item.sha256, second.stat().st_size)
    with pytest.raises(RenderInputError, match=r"no shot plan shot-plan-2026-12-10-09\.json"):
        approved_plan(folder, "shot-plan-2026-12-10-09.json")
    (folder / "shot-plan-2026-12-11-01.json").write_text("{", encoding="utf-8")
    with pytest.raises(RenderInputError, match=r"shot-plan-2026-12-11-01\.json"):
        approved_plan(folder, second.name)  # a broken plan file is reported, not skipped


def test_sources_must_be_reachable_present_and_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "used"
    plan = a_plan(root)
    unused = plan.clips[0].model_copy(update={"path": str(root / "not-used.MP4")})
    refs = check_sources(plan.model_copy(update={"clips": (*plan.clips, unused)}), root)
    used = {shot.clip for shot in plan.shots}
    assert set(refs) == used
    for path, ref in refs.items():
        assert (ref.role, ref.path, ref.size) == ("source", path, Path(path).stat().st_size)
        assert ref.fingerprint is not None and ref.sha256 is None  # sources are never hashed whole
    with pytest.raises(RenderInputError, match="not reachable: connect the drive"):
        check_sources(plan, tmp_path / "unplugged")
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    with pytest.raises(RenderInputError, match="is not in the footage folder"):
        check_sources(plan, elsewhere)
    first = plan.shots[0].clip
    sneaky = str(root / ".." / "other" / Path(first).name)  # textually inside, really not
    (elsewhere / Path(first).name).write_bytes(Path(first).read_bytes())
    moved = plan.model_copy(update={
        "clips": tuple(c.model_copy(update={"path": sneaky}) if c.path == first else c
                       for c in plan.clips),
        "shots": tuple(s.model_copy(update={"clip": sneaky}) if s.clip == first else s
                       for s in plan.shots),
    })  # fmt: skip
    with pytest.raises(RenderInputError, match="is not in the footage folder"):
        check_sources(moved, root)
    one = Path(sorted(used)[0])
    one.write_bytes(b"changed" * 100)
    with pytest.raises(RenderInputError, match="changed since the plan was made"):
        check_sources(plan, root)
    one.unlink()
    with pytest.raises(RenderInputError, match="is missing from"):
        check_sources(plan, root)


def test_only_an_intact_approved_fact_is_rendered(
    store: FactStore,  # noqa: F811
    content: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    plan = a_plan(tmp_path / "used").model_copy(update={"date": FACT_DAY})
    fact = approved_fact(plan, store, content)
    path = fact_file_path(content, FACT_DAY)
    assert fact.spec.english and fact.file.path == str(path) and fact.file.role == "fact"
    assert fact.file.sha256 is not None and len(fact.file.sha256) == 64
    with pytest.raises(RenderInputError, match="no APPROVED Daily Fact for 2026-12-01"):
        approved_fact(plan.model_copy(update={"date": "2026-12-01"}), store, content)
    edit_file(content, english="Changed after the approval.")
    with pytest.raises(RenderInputError, match="cannot be used"):
        approved_fact(plan, store, content)


def test_a_render_manifest_validates_and_upgrades(tmp_path: Path) -> None:
    from vienna_daily.contracts import FileRef, RenderManifest, validate

    profile = PROFILES["vertical_9x16"]
    sha = "a" * 64
    data: dict[str, Any] = {
        "date": "2026-12-07",
        "created_at": AT,
        "code": "f" * 40,
        "config_sha256": sha,
        "versions": {"ffmpeg": "8.0"},
        "profile": profile.model_dump(mode="json"),
        "encoder": "h264_qsv",
        "plan": FileRef(role="shot_plan", path="p.json", size=1, sha256=sha).model_dump(),
        "fact": FileRef(role="fact", path="f.json", size=1, sha256=sha).model_dump(),
        "sources": [
            FileRef(role="source", path="E:/used/a.MP4", size=1, fingerprint=sha).model_dump()
        ],
        "shots": [{"id": "s001", "clip": "E:/used/a.MP4", "start": 0, "end": 6}],
        "output": FileRef(role="video", path="v.mp4", size=1, sha256=sha).model_dump(),
        "qa": [{"name": "duration", "ok": True}],
    }
    manifest = validate(RenderManifest, data, "m")
    assert manifest.schema_version == 1 and manifest.profile == profile
    assert manifest.models == {} and manifest.qa[0].detail == ""


def test_a_fact_changed_during_the_check_is_refused(
    store: FactStore,  # noqa: F811
    content: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = a_plan(tmp_path / "used").model_copy(update={"date": FACT_DAY})
    real = store.approved

    def approved_then_changed(day: str, folder: Path) -> Any:
        found = real(day, folder)
        path = fact_file_path(folder, day)
        path.write_bytes(path.read_bytes() + b" ")
        return found

    monkeypatch.setattr(store, "approved", approved_then_changed)
    with pytest.raises(RenderInputError, match="changed during the check"):
        approved_fact(plan, store, content)


def test_a_rendered_shot_needs_a_span() -> None:
    from vienna_daily.contracts import RenderedShot

    with pytest.raises(ValueError, match="must be after start"):
        RenderedShot(id="s001", clip="a", start=6, end=6)


def test_a_superseded_plan_is_not_rendered(tmp_path: Path) -> None:
    folder = tmp_path / "shot_plans"
    plan = a_plan(tmp_path / "used")
    first, second = folder / "shot-plan-2026-12-10-01.json", folder / "shot-plan-2026-12-10-02.json"
    write_plan(first, plan)
    plan_module.decide(first, "approved", 30, AT)
    old = approved_plan(folder, first.name)
    write_plan(second, plan)
    plan_module.write_supersede(old, second, AT, "person penalty")
    assert approved_plan(folder, first.name).path == first  # pending: still rendered
    plan_module.decide(second, "approved", 30, AT)
    with pytest.raises(RenderInputError, match=r"superseded by shot-plan-2026-12-10-02.json"):
        approved_plan(folder, first.name)
    assert approved_plan(folder, second.name).path == second
