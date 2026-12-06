"""Every config file is read with StrictLoader: only `true` / `false` are booleans, and a key
given twice is refused (core/config_schema.py). `dry_run: off` must never mean real publishing."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from vienna_daily.content.settings import (
    DEFAULT_CONTENT,
    DEFAULT_TOPICS,
    ContentConfigError,
    load_content_settings,
    load_topics,
)
from vienna_daily.core.config import DEFAULT_SETTINGS, PROJECT_ROOT, ConfigError, load_config
from vienna_daily.core.config_schema import StrictLoader, read_yaml
from vienna_daily.core.flags import DEFAULT_FLAGS, FlagError, load_flags
from vienna_daily.edit.profiles import DEFAULT_RENDER, RenderProfileError, load_render_profiles
from vienna_daily.ingest.errors import IngestConfigError
from vienna_daily.ingest.settings import DEFAULT_INGEST, load_ingest_settings
from vienna_daily.overlay.brand import DEFAULT_BRAND, BrandError, load_brand
from vienna_daily.plugins.registry import DEFAULT_PLUGINS, PluginError, load_plugins

CONFIG_DIR = PROJECT_ROOT / "config"

LOADERS: list[tuple[Path, Callable[[Path], object], type[Exception]]] = [
    (DEFAULT_SETTINGS, load_config, ConfigError),
    (DEFAULT_INGEST, load_ingest_settings, IngestConfigError),
    (DEFAULT_CONTENT, load_content_settings, ContentConfigError),
    (DEFAULT_TOPICS, load_topics, ContentConfigError),
    (DEFAULT_PLUGINS, load_plugins, PluginError),
    (DEFAULT_RENDER, load_render_profiles, RenderProfileError),
    (DEFAULT_BRAND, lambda path: load_brand(path, PROJECT_ROOT), BrandError),
    (DEFAULT_FLAGS, load_flags, FlagError),
]


def strict(text: str) -> Any:
    return yaml.load(text, Loader=StrictLoader)  # a SafeLoader


def write_settings(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "settings.yaml"
    paths = "  data_dir: data\n  work_dir: w\n  store_dir: s\n  output_dir: o\n"
    path.write_text(
        f"config_version: 1\npaths:\n{paths}timezone: Europe/Vienna\n{body}", encoding="utf-8"
    )
    return path


# --- dry_run: the reason for this loader --------------------------------------------------


@pytest.mark.parametrize("word", ["off", "no", "Off", "NO", "n", "False", "on", "yes", "True"])
def test_dry_run_must_be_the_word_true_or_false(tmp_path: Path, word: str) -> None:
    path = write_settings(tmp_path, f"dry_run: {word}\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, tmp_path / "no.env")
    message = str(caught.value)
    assert str(path) in message and "'dry_run'" in message
    assert f"must be true or false, got {word!r}" in message


def test_dry_run_given_twice_is_refused(tmp_path: Path) -> None:
    path = write_settings(tmp_path, "dry_run: true\ndry_run: false\n")
    with pytest.raises(ConfigError, match="key 'dry_run' is given twice") as caught:
        load_config(path, tmp_path / "no.env")
    assert str(path) in str(caught.value)


@pytest.mark.parametrize(("word", "expected"), [("true", True), ("false", False)])
def test_dry_run_true_and_false_still_work(tmp_path: Path, word: str, expected: bool) -> None:
    path = write_settings(tmp_path, f"dry_run: {word}\n")
    assert load_config(path, tmp_path / "no.env").dry_run is expected


def test_a_quoted_off_is_text_and_dry_run_refuses_it(tmp_path: Path) -> None:
    path = write_settings(tmp_path, "dry_run: 'off'\n")
    with pytest.raises(ConfigError, match="'dry_run' must be true or false, got 'off'"):
        load_config(path, tmp_path / "no.env")


# --- the real config files ----------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_every_real_config_file_reads_exactly_as_before(path: Path) -> None:
    """The committed files contain no yes / on / duplicate keys: the strict read equals the
    old SafeLoader read, value for value and type for type."""
    text = path.read_text(encoding="utf-8")
    old = yaml.safe_load(text)
    new = strict(text)
    assert new == old
    assert repr(new) == repr(old)  # same types too (True stays True, not 'True')


@pytest.mark.parametrize(
    ("path", "load", "error"), LOADERS, ids=[entry[0].name for entry in LOADERS]
)
def test_every_loader_reads_the_real_file_and_is_strict(
    tmp_path: Path, path: Path, load: Callable[[Path], object], error: type[Exception]
) -> None:
    load(path)  # the real file still loads
    copy = tmp_path / path.name
    copy.write_text(path.read_text(encoding="utf-8") + "\nconfig_version: 1\n", encoding="utf-8")
    with pytest.raises(error, match="key 'config_version' is given twice"):
        load(copy)
    copy.write_text(path.read_text(encoding="utf-8") + "\nextra: on\n", encoding="utf-8")
    with pytest.raises(error, match="key 'extra' must be true or false, got 'on'"):
        load(copy)


# --- the loader itself --------------------------------------------------------------------


@pytest.mark.parametrize(
    "word",
    [
        "y",
        "Y",
        "yes",
        "Yes",
        "YES",
        "n",
        "N",
        "no",
        "No",
        "NO",
        "True",
        "TRUE",
        "False",
        "FALSE",
        "on",
        "On",
        "ON",
        "off",
        "Off",
        "OFF",
    ],
)
def test_every_yaml11_boolean_word_is_refused(word: str) -> None:
    with pytest.raises(yaml.YAMLError, match=f"key 'a' must be true or false, got '{word}'"):
        strict(f"a: {word}\n")
    with pytest.raises(yaml.YAMLError, match=f"a list item must be true or false, got '{word}'"):
        strict(f"a:\n  - x\n  - {word}\n")
    with pytest.raises(yaml.YAMLError, match="key 'b' must be true or false"):
        strict(f"a:\n  - b: {word}\n")


def test_true_false_numbers_and_text_still_read() -> None:
    assert strict("a: true\nb: false\nc: 1\nd: 0.5\ne: hello\nf: null\n") == {
        "a": True,
        "b": False,
        "c": 1,
        "d": 0.5,
        "e": "hello",
        "f": None,
    }
    assert strict("a: 'off'\nb: \"yes\"\nc: [true, 'no']\nd: yes please\n") == {
        "a": "off",
        "b": "yes",
        "c": [True, "no"],
        "d": "yes please",
    }


def test_a_key_given_twice_is_refused_at_any_depth() -> None:
    with pytest.raises(yaml.YAMLError, match="key 'a' is given twice"):
        strict("a: 1\na: 2\n")
    with pytest.raises(yaml.YAMLError, match="key 'b' is given twice"):
        strict("a:\n  b: 1\n  b: 1\n")
    assert strict("a:\n  b: 1\nc:\n  b: 1\n") == {"a": {"b": 1}, "c": {"b": 1}}


def test_read_yaml_names_the_file_and_the_line(tmp_path: Path) -> None:
    path = tmp_path / "thing.yaml"
    path.write_text("a: 1\nb: off\n", encoding="utf-8")
    with pytest.raises(ValueError, match="key 'b' must be true or false") as caught:
        read_yaml(path, "Thing", ValueError)
    assert str(path) in str(caught.value) and "line 2" in str(caught.value)


@pytest.mark.parametrize("value", ["!!bool off", "!!bool yes", "!!bool 0", "!!bool True"])
def test_an_explicit_bool_tag_still_allows_only_true_or_false(value: str) -> None:
    with pytest.raises(yaml.YAMLError, match="is not a boolean"):
        strict(f"dry_run: {value}\n")
    assert strict("a: !!bool true\nb: !!bool false\n") == {"a": True, "b": False}


def test_dry_run_with_a_bool_tag_is_refused_naming_the_file(tmp_path: Path) -> None:
    path = write_settings(tmp_path, "dry_run: !!bool off\n")
    with pytest.raises(ConfigError, match="'off' is not a boolean") as caught:
        load_config(path, tmp_path / "no.env")
    assert str(path) in str(caught.value)


@pytest.mark.parametrize("text", ["? [a]\n: 1\n", "? {a: 1}\n: 2\n"])
def test_a_list_or_mapping_key_is_a_clear_error(tmp_path: Path, text: str) -> None:
    path = tmp_path / "thing.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be a list or mapping") as caught:
        read_yaml(path, "Thing", ValueError)
    assert str(path) in str(caught.value)


def test_merge_keys_are_refused() -> None:
    with pytest.raises(yaml.YAMLError, match=r"merge keys \(<<\) are not allowed"):
        strict("base: &b {k: 1}\nc:\n  <<: *b\n  k: 2\n")


def test_bool_words_as_keys_stay_text_or_bool() -> None:
    """A key is never refused by the value check; unknown keys are caught by check_keys."""
    assert strict("off: 1\ntrue: 2\n") == {"off": 1, True: 2}
