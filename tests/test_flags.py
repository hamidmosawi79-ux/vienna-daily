"""vienna_daily.core.flags: one place in config, every flag off unless set to true."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.core.flags import (
    DEFAULT_FLAGS,
    FLAGS,
    FlagError,
    Flags,
    load_flags,
    parse_flags,
)


def test_every_known_flag_is_off_by_default() -> None:
    assert Flags().on() == ()
    assert parse_flags({"config_version": 1}).on() == ()  # a flag left out is off
    assert parse_flags({"config_version": 1, "flags": None}).on() == ()
    for name in FLAGS:
        assert not Flags().is_on(name)


def test_the_committed_flags_yaml_lists_every_flag_switched_off() -> None:
    data = yaml.safe_load(DEFAULT_FLAGS.read_text(encoding="utf-8"))
    assert data["flags"] == dict.fromkeys(FLAGS, False)
    assert load_flags().on() == ()


def test_real_publish_is_a_flag() -> None:
    assert "real_publish" in FLAGS and "dry_run" in FLAGS["real_publish"]


def test_a_flag_can_be_switched_on(tmp_path: Path) -> None:
    path = tmp_path / "flags.yaml"
    path.write_text("config_version: 1\nflags:\n  real_publish: true\n", encoding="utf-8")
    flags = load_flags(path)
    assert flags.is_on("real_publish") and flags.on() == ("real_publish",)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"flags": {"real_publish": "yes"}}, "must be true or false, got 'yes'"),
        ({"flags": {"real_publish": 1}}, "must be true or false, got 1"),
        ({"flags": {"realpublish": True}}, "'flags.realpublish'"),
        ({"flags": ["real_publish"]}, "'flags' must map"),
        ({"real_publish": True}, "'real_publish'"),
        ({"config_version": 2}, "config_version 2"),
    ],
)
def test_flags_yaml_is_strict(data: dict[str, Any], message: str) -> None:
    with pytest.raises(FlagError, match=message):
        parse_flags({"config_version": 1, **data})


def test_code_may_only_ask_for_a_known_flag() -> None:
    with pytest.raises(FlagError, match="Unknown feature flag 'real_publsh'"):
        Flags().is_on("real_publsh")
