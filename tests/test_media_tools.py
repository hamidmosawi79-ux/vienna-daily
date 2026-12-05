"""core.media_tools: the one adapter that finds ffmpeg/ffprobe and reads their versions."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest
from ingest_fakes import completed

from vienna_daily.core.media_tools import ToolError, find_tool, tool_version

WHICH = "vienna_daily.core.media_tools.shutil.which"


def test_find_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WHICH, lambda name: f"C:/bin/{name}.exe")
    assert find_tool("ffmpeg") == "C:/bin/ffmpeg.exe"
    monkeypatch.setattr(WHICH, lambda name: None)
    with pytest.raises(ToolError, match="ffprobe not found on PATH"):
        find_tool("ffprobe")


def test_tool_version_reads_the_first_line() -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        assert kwargs["timeout"] > 0 and kwargs["check"] is False
        return completed(stdout=b"ffmpeg version 9.1-full_build Copyright (c) 2000-2026\nmore\n")

    assert tool_version("ffmpeg", run, path="C:/ffmpeg.exe") == "9.1-full_build"
    assert calls == [["C:/ffmpeg.exe", "-version"]]


@pytest.mark.parametrize(
    "result",
    [
        completed(returncode=1, stdout=b"ffmpeg version 9.1"),
        completed(stdout=b""),
        completed(stdout=b"something else\n"),
    ],
)
def test_tool_version_without_a_version_is_an_error(
    result: subprocess.CompletedProcess[bytes],
) -> None:
    with pytest.raises(ToolError, match="gave no version"):
        tool_version("ffmpeg", lambda *a, **k: result, path="ffmpeg")


def test_tool_version_timeout_and_start_failure() -> None:
    def slow(*_: Any, **__: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired("ffmpeg", 15)

    def broken(*_: Any, **__: Any) -> subprocess.CompletedProcess[bytes]:
        raise OSError("access denied")

    with pytest.raises(ToolError, match="timed out"):
        tool_version("ffmpeg", slow, path="ffmpeg")
    with pytest.raises(ToolError, match="could not be started: access denied"):
        tool_version("ffmpeg", broken, path="ffmpeg")


def test_tool_version_finds_the_tool_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WHICH, lambda name: None)
    with pytest.raises(ToolError, match="not found on PATH"):
        tool_version("ffprobe", lambda *a, **k: completed())
