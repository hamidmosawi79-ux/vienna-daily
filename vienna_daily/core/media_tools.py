"""The one place that finds and identifies the external media tools (ffmpeg, ffprobe).

Every stage gets a tool's path from find_tool() and runs it through a `Runner`
(subprocess.run-compatible), so tests pass a fake runner and never start a real process.
The doctor CLI reads each tool's version through tool_version().
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable

TOOLS = ("ffmpeg", "ffprobe")
VERSION_TIMEOUT = 15.0  # seconds for `<tool> -version`

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]  # subprocess.run-compatible

_VERSION = re.compile(r"^\S+ version (\S+)")


class ToolError(Exception):
    """A media tool is missing, failed, or reported something unreadable."""


def find_tool(name: str) -> str:
    """Full path of `name` (e.g. ffmpeg) on PATH. ToolError if it is not there."""
    path = shutil.which(name)
    if path is None:
        raise ToolError(f"{name} not found on PATH")
    return path


def tool_version(name: str, run: Runner = subprocess.run, path: str | None = None) -> str:
    """The version `<name> -version` reports on its first line, e.g. '9.1-full_build-...'."""
    command = [path or find_tool(name), "-version"]
    try:
        result = run(command, capture_output=True, timeout=VERSION_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise ToolError(f"{name} -version timed out after {VERSION_TIMEOUT:.0f} s") from None
    except OSError as exc:
        raise ToolError(f"{name} could not be started: {exc}") from None
    first = result.stdout.decode("utf-8", errors="replace").strip().splitlines()
    match = _VERSION.match(first[0]) if first else None
    if result.returncode != 0 or match is None:
        raise ToolError(f"{name} -version gave no version (exit code {result.returncode})")
    return match.group(1)
