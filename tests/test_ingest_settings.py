"""Tests for vienna_daily.ingest.settings (config/ingest.yaml loader)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.settings import (
    DEFAULT_INGEST,
    load_ingest_settings,
    parse_ingest_settings,
)


def _raw() -> dict[str, Any]:
    data = yaml.safe_load(DEFAULT_INGEST.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_project_ingest_settings() -> None:
    settings = load_ingest_settings()
    assert settings.source == Path(r"D:\DShorts_Core\assets\dji_raw")
    assert settings.sources == (settings.source,)  # the one folder, for safety checks
    assert settings.extensions == (".mov", ".mp4")
    assert settings.probe_timeout == 60.0
    proxy = settings.proxy
    assert (proxy.height, proxy.crf, proxy.preset, proxy.audio_bitrate) == (
        540,
        28,
        "veryfast",
        "96k",
    )
    assert proxy.stall_minutes == 10.0


_DELETE = object()


def _with(dotted: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(_raw())
    node = data
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    if value is _DELETE:
        del node[last]
    else:
        node[last] = value
    return data


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("source", "", "must be a folder path"),
        ("source", ["D:/a", "D:/b"], "must be a folder path"),
        ("source", "relative/folder", "absolute path"),
        ("sources", ["D:/a"], "'sources' is no longer used: set one folder as 'source'"),
        ("extensions", ["mp4"], "like"),
        ("extensions", [], "like"),
        ("probe_timeout_seconds", 0, "positive number"),
        ("probe_timeout_seconds", True, "positive number"),
        ("proxy", "small", "must be a mapping"),
        ("proxy.height", 541, "must be even"),
        ("proxy.height", 0, "integer from 2"),
        ("proxy.crf", 52, "integer from 0 to 51"),
        ("proxy.preset", "turbo", "must be one of"),
        ("proxy.audio_bitrate", "96", "look like '96k'"),
        ("proxy.audio_bitrate", 96, "look like '96k'"),
        ("proxy.stall_minutes", 0, r"in config/ingest\.yaml must be at least 1 minute, got 0"),
        ("proxy.stall_minutes", 0.5, "must be at least 1 minute, got 0.5"),
        ("proxy.stall_minutes", -3, "must be at least 1 minute"),
        ("proxy.stall_minutes", 241, "must be at most 240 minutes"),
        ("proxy.stall_minutes", True, "must be a number of minutes"),
        ("proxy.stall_minutes", "10", "must be a number of minutes"),
        ("proxy.max_fps", 0, "must be a number from 1 to 240"),
        ("proxy.max_fps", True, "must be a number from 1 to 240"),
        ("proxy.hwaccel", "vaapi", "must be one of auto, none, d3d11va"),
        ("proxy.hwaccel", False, "must be one of"),
        ("proxy.stall_minutes", _DELETE, "Missing required ingest setting 'proxy.stall_minutes'"),
        ("source", _DELETE, "Missing required ingest setting 'source'"),
        ("proxy.crf", _DELETE, "Missing required ingest setting 'proxy.crf'"),
    ],
)
def test_invalid_ingest_settings(dotted: str, value: Any, message: str) -> None:
    with pytest.raises(IngestConfigError, match=message):
        parse_ingest_settings(_with(dotted, value))


def test_extensions_are_lower_cased_and_deduplicated() -> None:
    settings = parse_ingest_settings(_with("extensions", [".MP4", ".mp4", ".Mov"]))
    assert settings.extensions == (".mov", ".mp4")


def test_ingest_file_errors(tmp_path: Path) -> None:
    with pytest.raises(IngestConfigError, match="not found"):
        load_ingest_settings(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("source: [unclosed\n", encoding="utf-8")
    with pytest.raises(IngestConfigError, match="Invalid YAML"):
        load_ingest_settings(bad)
    bad.write_text("- a list\n", encoding="utf-8")
    with pytest.raises(IngestConfigError, match="mapping at the top level"):
        load_ingest_settings(bad)


def test_a_version_1_file_gets_the_default_stall_time(caplog: pytest.LogCaptureFixture) -> None:
    """Stage 5.6: config_version 1 had no stall_minutes (a fixed wall-clock timeout)."""
    data = _with("config_version", 1)
    del data["proxy"]["stall_minutes"]
    assert parse_ingest_settings(data).proxy.stall_minutes == 10.0
    assert "config_version 1; read as version 3" in caplog.text
    data["proxy"]["stall_minutes"] = 3  # a v1 file that already names it keeps its value
    assert parse_ingest_settings(data).proxy.stall_minutes == 3.0


def test_a_fractional_stall_time_is_allowed() -> None:
    assert parse_ingest_settings(_with("proxy.stall_minutes", 2.5)).proxy.stall_minutes == 2.5


def test_a_version_0_file_migrates_through_to_version_2() -> None:
    data = _with("config_version", 0)
    del data["config_version"]  # version 0: written before config_version existed
    del data["proxy"]["stall_minutes"]
    assert parse_ingest_settings(data).proxy.stall_minutes == 10.0


def test_the_project_proxy_speed_settings() -> None:
    proxy = load_ingest_settings().proxy
    assert (proxy.max_fps, proxy.hwaccel) == (30.0, "auto")


def test_a_version_2_file_gets_the_speed_defaults() -> None:
    data = _with("config_version", 2)
    del data["proxy"]["max_fps"], data["proxy"]["hwaccel"]
    proxy = parse_ingest_settings(data).proxy
    assert (proxy.max_fps, proxy.hwaccel) == (30.0, "auto")
    data["proxy"]["hwaccel"] = "none"  # a value the file already has is kept
    assert parse_ingest_settings(data).proxy.hwaccel == "none"
