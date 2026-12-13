from __future__ import annotations

from pathlib import Path

import pytest
from pytest import MonkeyPatch

from vienna_daily.render import cli
from vienna_daily.render.privacy_masks import MaskStore


def write_configs(root: Path) -> None:
    (root / "config").mkdir()
    for name in cli.CONFIG_FILES:
        (root / "config" / name).write_text(name, encoding="utf-8")


def test_config_sha256_is_stable_and_names_inputs(tmp_path: Path) -> None:
    write_configs(tmp_path)
    first = cli.config_sha256(tmp_path)
    second = cli.config_sha256(tmp_path)
    assert len(first) == 64
    assert first == second
    (tmp_path / "config" / "privacy.yaml").write_text("changed", encoding="utf-8")
    assert cli.config_sha256(tmp_path) != first


def test_config_sha256_refuses_a_missing_config_file(tmp_path: Path) -> None:
    write_configs(tmp_path)
    (tmp_path / "config" / "scenes.yaml").unlink()
    with pytest.raises(cli.FinalRenderError, match=r"scenes\.yaml"):
        cli.config_sha256(tmp_path)


def test_set_aside_keeps_the_failed_files_and_frees_the_clip_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = tmp_path / "youtube" / "daily_fact_2026-12-07"
    clip.mkdir(parents=True)
    (clip / "long_16x9.mp4").write_bytes(b"silent")
    missing = tmp_path / "tiktok" / "daily_fact_2026-12-07"  # cannot be moved: reported
    moved = cli.set_aside({clip, missing}, "20261213-210000")
    target = tmp_path / "youtube" / "daily_fact_2026-12-07.failed-20261213-210000"
    assert moved == [target]
    assert not clip.exists() and (target / "long_16x9.mp4").read_bytes() == b"silent"
    err = capsys.readouterr().err
    assert f"failed output kept in {target}" in err
    assert f"cannot set aside {missing}" in err and "delete it before a re-render" in err


class _Recorder:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def add_input(self, ref: object) -> None:
        pass

    def __enter__(self) -> _Recorder:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_a_failed_mux_or_qa_sets_the_outputs_aside(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    from types import SimpleNamespace

    write_configs(tmp_path)
    clip = tmp_path / "out" / "youtube" / "daily_fact_2026-12-07"
    clip.mkdir(parents=True)
    video = clip / "long_16x9.mp4"
    video.write_bytes(b"silent")
    chain = SimpleNamespace(platform_videos={"youtube": {"long_16x9": video}})

    def fail(*args: object) -> None:
        raise cli.FinalRenderError("QA failed")

    monkeypatch.setattr(cli, "RunRecorder", _Recorder)
    monkeypatch.setattr(cli, "load_video_settings", lambda: None)
    monkeypatch.setattr(cli, "stream", lambda tools: None)
    monkeypatch.setattr(MaskStore, "for_plan", lambda *args: None)
    monkeypatch.setattr(cli, "render_videos", lambda *args, **kwargs: chain)
    monkeypatch.setattr(cli, "_finish_outputs", fail)
    item = SimpleNamespace(plan=None, path=tmp_path / "plan.json", sha256="0" * 64)
    paths = SimpleNamespace(work_dir=tmp_path / "work", output_dir=tmp_path / "out")
    fact = SimpleNamespace(file=None, spec=None)
    with pytest.raises(cli.FinalRenderError, match="QA failed"):
        cli._final_render(tmp_path, paths, None, None, {}, item, None, fact, {}, None)  # type: ignore[arg-type]  # stubs stand in for the real objects
    assert not clip.exists()
    (kept,) = (tmp_path / "out" / "youtube").iterdir()
    assert kept.name.startswith("daily_fact_2026-12-07.failed-")
    assert (kept / "long_16x9.mp4").read_bytes() == b"silent"


def test_a_missing_config_file_stops_before_rendering(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    from types import SimpleNamespace

    write_configs(tmp_path)
    (tmp_path / "config" / "brand.yaml").unlink()
    rendered: list[object] = []
    monkeypatch.setattr(cli, "RunRecorder", _Recorder)
    monkeypatch.setattr(cli, "load_video_settings", lambda: None)
    monkeypatch.setattr(cli, "render_videos", lambda *a, **k: rendered.append(a))
    item = SimpleNamespace(plan=None, path=tmp_path / "plan.json", sha256="0" * 64)
    paths = SimpleNamespace(work_dir=tmp_path / "work", output_dir=tmp_path / "out")
    fact = SimpleNamespace(file=None, spec=None)
    with pytest.raises(cli.FinalRenderError, match=r"brand\.yaml"):
        cli._final_render(tmp_path, paths, None, None, {}, item, None, fact, {}, None)  # type: ignore[arg-type]  # stubs stand in for the real objects
    assert rendered == []


def test_final_cli_refuses_missing_plan_before_render(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--plan", "missing.json", "--privacy-proof-reviewed"]) == 1


def test_final_cli_requires_explicit_privacy_proof_review() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--plan", "missing.json"])
    assert exc.value.code == 2


def test_final_cli_accepts_only_supported_platform_names() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--plan",
                "missing.json",
                "--privacy-proof-reviewed",
                "--platform",
                "invalid",
            ]
        )
    assert exc.value.code == 2


def test_mux_audio_rejects_an_empty_profile(tmp_path: Path) -> None:
    from vienna_daily.render.audio import AudioError, mux_audio
    from vienna_daily.scenes.analysis import Tools

    tools = Tools("ffmpeg", "ffprobe")
    try:
        mux_audio(tools, tmp_path / "video.mp4", (), tmp_path / "out.mp4")
    except AudioError:
        return
    raise AssertionError("empty profile must be refused")
