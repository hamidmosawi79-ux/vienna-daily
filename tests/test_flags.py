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
        ({"flags": {"realpublish": True}}, "unknown feature flag 'realpublish'"),
        ({"flags": False}, "'flags' must map flag names to true or false, got False"),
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


@pytest.mark.parametrize("word", ["yes", "on", "ON", "True", "TRUE", "y", "1"])
def test_only_the_word_true_switches_a_flag_on(tmp_path: Path, word: str) -> None:
    """YAML 1.1 reads yes / on / True as booleans; in flags.yaml they are refused."""
    path = tmp_path / "flags.yaml"
    path.write_text(f"config_version: 1\nflags:\n  real_publish: {word}\n", encoding="utf-8")
    with pytest.raises(FlagError, match="must be true or false"):
        load_flags(path)


def test_a_flag_given_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "flags.yaml"
    path.write_text(
        "config_version: 1\nflags:\n  real_publish: false\n  real_publish: true\n",
        encoding="utf-8",
    )
    with pytest.raises(FlagError, match="key 'real_publish' is given twice"):
        load_flags(path)


@pytest.mark.parametrize("text", ["flags:\n", "flags:\n  real_publish: false\n"])
def test_empty_or_false_flags_are_off(tmp_path: Path, text: str) -> None:
    path = tmp_path / "flags.yaml"
    path.write_text("config_version: 1\n" + text, encoding="utf-8")
    assert load_flags(path).on() == ()
