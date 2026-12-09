from __future__ import annotations

from pathlib import Path

import pytest
from pytest import MonkeyPatch

from vienna_daily.render import cli


def test_config_sha256_is_stable_and_names_inputs(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "render.yaml").write_text("render", encoding="utf-8")
    (tmp_path / "config" / "brand.yaml").write_text("brand", encoding="utf-8")
    first = cli.config_sha256(tmp_path)
    second = cli.config_sha256(tmp_path)
    assert len(first) == 64
    assert first == second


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
