"""Load and validate config/ingest.yaml into typed, read-only objects."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import (
    DEFAULT_HWACCEL,
    DEFAULT_MAX_FPS,
    DEFAULT_STALL_MINUTES,
    check_keys,
    read_yaml,
    upgrade,
)
from vienna_daily.ingest.errors import IngestConfigError

DEFAULT_INGEST = PROJECT_ROOT / "config" / "ingest.yaml"
X264_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
)
TOP_KEYS = ("source", "extensions", "probe_timeout_seconds", "proxy")
PROXY_KEYS = ("height", "crf", "preset", "audio_bitrate", "stall_minutes", "max_fps", "hwaccel")
# "auto": the fastest working one of these (or the CPU), measured once per run; "none": CPU.
HWACCELS = ("d3d11va", "qsv", "cuda", "d3d12va")
HWACCEL_CHOICES = ("auto", "none", *HWACCELS)
_BITRATE = re.compile(r"^[1-9][0-9]*k$")


@dataclass(frozen=True)
class ProxySettings:
    height: int  # px, even
    crf: int  # 0-51
    preset: str  # libx264 preset
    audio_bitrate: str  # e.g. "96k"
    stall_minutes: float = DEFAULT_STALL_MINUTES  # stop ffmpeg after this long with no progress
    max_fps: float = DEFAULT_MAX_FPS  # faster sources are reduced to this frame rate
    hwaccel: str = DEFAULT_HWACCEL  # one of HWACCEL_CHOICES


@dataclass(frozen=True)
class IngestSettings:
    source: Path  # the one read-only source folder (absolute)
    extensions: tuple[str, ...]  # lower case, with the leading dot
    probe_timeout: float  # seconds
    proxy: ProxySettings

    @property
    def sources(self) -> tuple[Path, ...]:
        """The read-only folders for the safety checks: exactly one, `source`."""
        return (self.source,)


def _get(node: Mapping[str, Any], key: str, where: str = "") -> Any:
    if key not in node or node[key] is None:
        raise IngestConfigError(f"Missing required ingest setting '{where}{key}'")
    return node[key]


def _int(node: Mapping[str, Any], key: str, where: str, low: int, high: int) -> int:
    value = _get(node, key, where)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise IngestConfigError(
            f"Ingest setting '{where}{key}' must be an integer from {low} to {high}, got {value!r}"
        )
    return value


def parse_ingest_settings(data: Mapping[str, Any]) -> IngestSettings:
    data = upgrade("ingest", data, IngestConfigError)
    if "sources" in data:
        raise IngestConfigError(
            "Ingest setting 'sources' is no longer used: set one folder as 'source' "
            "in config/ingest.yaml"
        )
    check_keys(data, TOP_KEYS, "", IngestConfigError, "ingest")
    entry = _get(data, "source")
    if not isinstance(entry, str) or not entry.strip():
        raise IngestConfigError(f"Ingest setting 'source' must be a folder path, got {entry!r}")
    folder = Path(entry.strip())
    if not folder.is_absolute():
        raise IngestConfigError(f"Ingest setting 'source' must be an absolute path: {entry!r}")

    extensions = _get(data, "extensions")
    if (
        not isinstance(extensions, list)
        or not extensions
        or not all(isinstance(e, str) and re.fullmatch(r"\.[A-Za-z0-9]+", e) for e in extensions)
    ):
        raise IngestConfigError(
            "Ingest setting 'extensions' must be a non-empty list like ['.mp4', '.mov']"
        )

    timeout = _get(data, "probe_timeout_seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        raise IngestConfigError(
            f"Ingest setting 'probe_timeout_seconds' must be a positive number, got {timeout!r}"
        )

    node = _get(data, "proxy")
    if not isinstance(node, Mapping):
        raise IngestConfigError("Ingest setting 'proxy' must be a mapping")
    check_keys(node, PROXY_KEYS, "proxy.", IngestConfigError, "ingest")
    height = _int(node, "height", "proxy.", 2, 4320)
    if height % 2:
        raise IngestConfigError(f"Ingest setting 'proxy.height' must be even, got {height}")
    preset = _get(node, "preset", "proxy.")
    if preset not in X264_PRESETS:
        raise IngestConfigError(
            f"Ingest setting 'proxy.preset' must be one of {', '.join(X264_PRESETS)}, "
            f"got {preset!r}"
        )
    bitrate = _get(node, "audio_bitrate", "proxy.")
    if not isinstance(bitrate, str) or not _BITRATE.match(bitrate):
        raise IngestConfigError(
            f"Ingest setting 'proxy.audio_bitrate' must look like '96k', got {bitrate!r}"
        )
    return IngestSettings(
        source=folder,
        extensions=tuple(sorted({e.lower() for e in extensions})),
        probe_timeout=float(timeout),
        proxy=ProxySettings(
            height=height,
            crf=_int(node, "crf", "proxy.", 0, 51),
            preset=preset,
            audio_bitrate=bitrate,
            stall_minutes=_stall_minutes(node),
            max_fps=_max_fps(node),
            hwaccel=_hwaccel(node),
        ),
    )


def _stall_minutes(node: Mapping[str, Any]) -> float:
    """proxy.stall_minutes: at least 1 (the +faststart rewrite after the last frame prints no
    progress for a few seconds), at most 240."""
    value = _get(node, "stall_minutes", "proxy.")
    where = "Ingest setting 'proxy.stall_minutes' in config/ingest.yaml"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise IngestConfigError(f"{where} must be a number of minutes, got {value!r}")
    if value < 1:
        raise IngestConfigError(f"{where} must be at least 1 minute, got {value!r}")
    if value > 240:
        raise IngestConfigError(f"{where} must be at most 240 minutes, got {value!r}")
    return float(value)


def _max_fps(node: Mapping[str, Any]) -> float:
    value = _get(node, "max_fps", "proxy.")
    if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= 240:
        raise IngestConfigError(
            "Ingest setting 'proxy.max_fps' in config/ingest.yaml must be a number from 1 to "
            f"240, got {value!r}"
        )
    return float(value)


def _hwaccel(node: Mapping[str, Any]) -> str:
    value = _get(node, "hwaccel", "proxy.")
    if value not in HWACCEL_CHOICES:
        raise IngestConfigError(
            "Ingest setting 'proxy.hwaccel' in config/ingest.yaml must be one of "
            f"{', '.join(HWACCEL_CHOICES)}, got {value!r}"
        )
    return str(value)


def load_ingest_settings(path: Path | str | None = None) -> IngestSettings:
    """Read and validate ingest.yaml."""
    path = Path(path) if path else DEFAULT_INGEST
    return parse_ingest_settings(read_yaml(path, "Ingest settings", IngestConfigError))
