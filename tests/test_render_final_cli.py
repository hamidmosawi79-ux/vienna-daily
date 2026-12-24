from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pytest import MonkeyPatch

from vienna_daily.contracts.render_manifest import QaCheck
from vienna_daily.render import cli
from vienna_daily.render.privacy_masks import MaskStore
from vienna_daily.render.privacy_settings import PrivacyConfigError, load_privacy_settings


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
    last: _Recorder | None = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.outputs: list[object] = []
        self.details: dict[str, object] = {}
        _Recorder.last = self

    def add_input(self, ref: object) -> None:
        pass

    def add_output(self, ref: object) -> None:
        self.outputs.append(ref)

    def detail(self, name: str, value: object) -> None:
        self.details[name] = value

    def __enter__(self) -> _Recorder:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def run_finish(tmp_path: Path, monkeypatch: MonkeyPatch, finish: object) -> tuple[Path, Path]:
    """_final_render with stubs around `finish` (the stand-in for _finish_outputs)."""
    from types import SimpleNamespace

    write_configs(tmp_path)
    clip = tmp_path / "out" / "youtube" / "daily_fact_2026-12-07"
    clip.mkdir(parents=True)
    video = clip / "long_16x9.mp4"
    video.write_bytes(b"silent")
    chain = SimpleNamespace(platform_videos={"youtube": {"long_16x9": video}})
    monkeypatch.setattr(cli, "RunRecorder", _Recorder)
    monkeypatch.setattr(cli, "load_video_settings", lambda: None)
    monkeypatch.setattr(cli, "stream", lambda tools: None)
    monkeypatch.setattr(MaskStore, "for_plan", lambda *args: None)
    monkeypatch.setattr(cli, "render_videos", lambda *args, **kwargs: chain)
    monkeypatch.setattr(cli, "_finish_outputs", finish)
    item = SimpleNamespace(plan=None, path=tmp_path / "plan.json", sha256="0" * 64)
    paths = SimpleNamespace(work_dir=tmp_path / "work", output_dir=tmp_path / "out")
    fact = SimpleNamespace(file=None, spec=None)
    cli._final_render(tmp_path, paths, None, None, {}, item, None, fact, {}, None)  # type: ignore[arg-type]  # stubs stand in for the real objects
    return clip, video


@pytest.mark.parametrize(
    "error", [cli.FinalRenderError("QA failed"), KeyboardInterrupt()], ids=["qa", "ctrl-c"]
)
def test_a_failed_or_stopped_finish_sets_the_outputs_aside(
    tmp_path: Path, monkeypatch: MonkeyPatch, error: BaseException
) -> None:
    def fail(*args: object) -> None:
        raise error

    with pytest.raises(type(error)):
        run_finish(tmp_path, monkeypatch, fail)
    clip = tmp_path / "out" / "youtube" / "daily_fact_2026-12-07"
    assert not clip.exists()
    (kept,) = (tmp_path / "out" / "youtube").iterdir()
    assert kept.name.startswith("daily_fact_2026-12-07.failed-")
    assert (kept / "long_16x9.mp4").read_bytes() == b"silent"
    recorder = _Recorder.last
    assert recorder is not None
    assert recorder.outputs == []  # the run record never names the moved (now empty) path
    assert recorder.details == {"privacy_blur": True, "set_aside": [str(kept)]}


def test_a_finished_run_records_its_outputs(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    clip, _video = run_finish(tmp_path, monkeypatch, lambda *args: ["ref-a", "ref-b"])
    assert clip.is_dir()
    recorder = _Recorder.last
    assert recorder is not None
    assert recorder.outputs == ["ref-a", "ref-b"]
    assert recorder.details == {"privacy_blur": True}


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


def blur(monkeypatch: MonkeyPatch, on: bool) -> None:
    settings = load_privacy_settings().model_copy(update={"enabled": on})
    monkeypatch.setattr(cli, "load_privacy_settings", lambda: settings)


def test_with_the_blur_off_no_proof_review_is_asked_for(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blur(monkeypatch, False)
    assert cli.main(["--plan", "missing.json", "--privacy-proof-reviewed"]) == 1
    assert "has no effect" in capsys.readouterr().out
    assert cli.main(["--plan", "missing.json"]) == 1  # goes on to the plan, which is missing
    shown = capsys.readouterr()
    assert "privacy blur is OFF" in shown.out and "missing.json" in shown.err


def test_an_unreadable_privacy_file_stops_the_render(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> None:
        raise PrivacyConfigError("bad file")

    monkeypatch.setattr(cli, "load_privacy_settings", broken)
    assert cli.main(["--plan", "missing.json"]) == 1
    assert "bad file" in capsys.readouterr().err


@pytest.mark.parametrize("on", [True, False])
def test_masks_are_used_only_while_the_blur_is_on(
    tmp_path: Path, monkeypatch: MonkeyPatch, on: bool
) -> None:
    write_configs(tmp_path)
    seen: dict[str, Any] = {}

    def render(*args: Any, **kwargs: Any) -> Any:
        seen["masks"], seen["platforms"] = args[3], kwargs["platforms"]
        return SimpleNamespace(platform_videos={})

    monkeypatch.setattr(cli, "RunRecorder", _Recorder)
    monkeypatch.setattr(cli, "load_video_settings", lambda: None)
    monkeypatch.setattr(cli, "render_videos", render)
    monkeypatch.setattr(MaskStore, "for_plan", lambda *a: "masks")
    monkeypatch.setattr(cli, "_finish_outputs", lambda *a: seen.update(blur=a[-1]) or [])
    item = SimpleNamespace(plan=None, path=tmp_path / "plan.json", sha256="0" * 64)
    paths = SimpleNamespace(work_dir=tmp_path / "work", output_dir=tmp_path / "out")
    fact = SimpleNamespace(file=None, spec=None)
    privacy = SimpleNamespace(enabled=on)
    two = ("instagram", "tiktok")
    cli._final_render(tmp_path, paths, cast(Any, None), privacy, {}, item, None, fact, {}, two)
    assert _Recorder.last is not None and _Recorder.last.details == {"privacy_blur": on}
    assert seen == {"masks": "masks" if on else None, "platforms": two, "blur": on}


def test_final_cli_requires_explicit_privacy_proof_review(monkeypatch: MonkeyPatch) -> None:
    blur(monkeypatch, True)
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


def test_a_failed_qa_names_the_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "long_16x9.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(cli, "mux_audio", lambda _t, _v, _s, temp: temp.write_bytes(b"muxed"))
    monkeypatch.setattr(
        cli,
        "qa_output",
        lambda *_a, **_k: (
            QaCheck(name="profile", ok=True, detail="fine"),
            QaCheck(name="audio", ok=False, detail="lengths differ by 0.180 s"),
        ),
    )
    written: list[Path] = []
    monkeypatch.setattr(cli, "write_render_manifest", lambda path, **_k: written.append(path))
    monkeypatch.setattr(cli, "code_version", lambda _root: "test")
    shot = SimpleNamespace(id="s001", clip="a.mp4", start=0.0, end=6.0, audio_lufs=None)
    plan = SimpleNamespace(
        date="2026-12-07", shots=[shot], profiles={"long_16x9": SimpleNamespace(shots=["s001"])}
    )
    chain = SimpleNamespace(
        platform_videos={"youtube": {"long_16x9": video}},
        videos={"long_16x9": SimpleNamespace(encoder="libx264")},
        shots=(),
    )
    with pytest.raises(cli.FinalRenderError) as error:
        cli._finish_outputs(
            tmp_path,
            cast(Any, None),
            {"long_16x9": None},
            plan,
            chain,
            SimpleNamespace(fade_seconds=0.5),
            "0" * 64,
            None,
            SimpleNamespace(file=None),
            {},
        )
    assert str(error.value).endswith("long_16x9.mp4: audio (lengths differ by 0.180 s)")
    assert written == [video.with_suffix(".json")]  # the manifest is there for inspection
