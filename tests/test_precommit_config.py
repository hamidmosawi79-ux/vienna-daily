"""The pre-commit config: every hook that runs Python runs the project's .venv as `python -m`,
because Smart App Control blocks the unsigned .exe launchers in pre-commit's hook envs."""

import importlib.util
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG = Path(__file__).resolve().parents[1] / ".pre-commit-config.yaml"
VENV_MODULE = "./.venv/Scripts/python.exe -m "
# The pre-commit-hooks checks this project uses (formerly from the upstream repo, v6.0.0).
PRE_COMMIT_HOOKS_IDS = {
    "check-yaml",
    "end-of-file-fixer",
    "trailing-whitespace",
    "check-added-large-files",
    "detect-private-key",
    "check-merge-conflict",
}


def load_repos() -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["repos"]
    return repos


def local_hooks() -> list[dict[str, Any]]:
    return [hook for repo in load_repos() if repo["repo"] == "local" for hook in repo["hooks"]]


def test_pre_commit_hooks_is_not_used_as_a_remote_repo() -> None:
    assert all("pre-commit/pre-commit-hooks" not in repo["repo"] for repo in load_repos())


def test_the_pre_commit_hooks_checks_run_locally() -> None:
    hooks = {hook["id"]: hook for hook in local_hooks()}
    assert set(hooks) >= PRE_COMMIT_HOOKS_IDS
    for hook_id in PRE_COMMIT_HOOKS_IDS:
        assert hooks[hook_id]["entry"].startswith(VENV_MODULE + "pre_commit_hooks.")
        assert hooks[hook_id]["language"] == "system"


def test_every_local_python_module_hook_exists() -> None:
    entries = [hook["entry"] for hook in local_hooks() if hook["entry"].startswith(VENV_MODULE)]
    assert entries
    for entry in entries:
        module = entry.removeprefix(VENV_MODULE).split()[0]
        assert importlib.util.find_spec(module) is not None, module


def test_large_files_keeps_its_limit_and_named_exceptions() -> None:
    """Only the LUT and the two Stage 7b privacy models (lead decision) may be larger."""
    hook = next(hook for hook in local_hooks() if hook["id"] == "check-added-large-files")
    assert hook["args"] == ["--maxkb=500"]
    allowed = [
        "assets/luts/cinematic_grade_w0200.cube",
        "assets/models/license_plate_detection_lpd_yunet_2023mar.onnx",
        "assets/models/object_detection_yolox_2022nov.onnx",
    ]
    pattern = re.compile(hook["exclude"])
    assert all(pattern.search(path) for path in allowed)
    for other in (
        "assets/models/other.onnx",
        "assets/luts/other.cube",
        "x/" + allowed[1],
        allowed[2] + ".bak",
        "assets/models/face_detection_yunet_2023mar.onnx",
    ):
        assert not pattern.search(other), other
