"""Publish one approved output: python -m vienna_daily.publish --plan PLAN [--confirm PUBLISH].

PLAN is a Stage 8 `publish_plan_<profile>.json` (python -m vienna_daily.review). The command
runs core.publish() (vienna_daily/publish/core.py) for that one platform/profile output:

- by default (dry_run true or the real_publish flag off) it is a dry run: it prints what it
  would upload; no credential is read, no publisher is built and nothing is sent;
- a real publish also needs the plan's own approved decision (review --approve) and, as the
  lead's per-video confirmation, `--confirm PUBLISH` on this command. Without it the command
  stops before anything is read or sent.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from vienna_daily.contracts import ContractError, RenderManifest, validate
from vienna_daily.contracts.publish import PublishPlan
from vienna_daily.core.config import ConfigError, load_config
from vienna_daily.core.flags import FlagError, load_flags
from vienna_daily.edit.profiles import RenderProfileError, load_render_profiles
from vienna_daily.plugins.registry import PluginError, load_plugins
from vienna_daily.publish.core import is_real, publish
from vienna_daily.publish.log import PublishError

CONFIRM_WORD = "PUBLISH"


class PublishCliError(Exception):
    """The command cannot run as asked."""


def _plan(value: str, project_root: Path) -> tuple[Path, PublishPlan]:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    if not path.is_file() or not path.name.startswith("publish_plan_"):
        raise PublishCliError(f"not a publish plan file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PublishCliError(f"cannot read {path}: {exc}") from exc
    return path, validate(PublishPlan, data, str(path))


def _blur_line(plan: PublishPlan) -> str:
    """What the render manifest says about the privacy blur, shown before anything is sent."""
    try:
        path = Path(plan.render_manifest.path)
        manifest = validate(RenderManifest, json.loads(path.read_bytes()), str(path))
    except (OSError, ValueError, ContractError):
        return "Privacy blur: unknown (the render manifest cannot be read)"
    if manifest.privacy_blur:
        return "Privacy blur: on"
    return "Privacy blur: OFF: faces and number plates are visible"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.publish",
        description="Publish one approved Stage 8 output (a dry run unless both switches "
        "are on and --confirm PUBLISH is given).",
    )
    parser.add_argument("--plan", required=True, help="a publish_plan_<profile>.json file")
    parser.add_argument("--confirm", default="", help=f"type {CONFIRM_WORD} for a real upload")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        settings_only = load_config(include_secrets=False)
        flags = load_flags()
        real = is_real(settings_only, flags)
        if real and args.confirm != CONFIRM_WORD:
            raise PublishCliError(
                f"this would be a REAL upload; repeat the command with --confirm {CONFIRM_WORD} "
                "after checking the plan and its approved decision"
            )
        if not real and args.confirm:
            raise PublishCliError(
                "--confirm is only for a real publish; dry_run is true or real_publish is off"
            )
        config = load_config() if real else settings_only  # secrets only for a real upload
        path, plan = _plan(args.plan, config.project_root)
        print(_blur_line(plan))
        result = publish(plan.job, config, flags, load_plugins(), load_render_profiles())
    except (
        ConfigError,
        ContractError,
        FlagError,
        OSError,
        PluginError,
        PublishCliError,
        PublishError,
        RenderProfileError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"{plan.job.platform}/{plan.job.profile} ({path.name}): {result.status}")
    if result.status == "dry_run":
        print("Dry run: nothing was uploaded.")
    elif result.url or result.remote_id:
        print(f"Remote: {result.url or result.remote_id}")
    return 0
