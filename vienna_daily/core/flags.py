"""Feature flags: config/flags.yaml, the one place that switches capabilities on.

Every new capability is behind a flag, and every flag is OFF unless flags.yaml says `true`.
A flag exists only if it is listed in FLAGS below (name -> what it switches on); flags.yaml
may not name any other, and a value must be exactly `true` or `false` (not yes / on / 1),
each flag given once. A known flag missing from flags.yaml is off. `doctor` lists the flags
that are on.

    flags = load_flags()
    if flags.is_on("real_publish"): ...

Adding a flag: an entry in FLAGS, a line `name: false` in config/flags.yaml, and the code
asks flags.is_on("name") (docs/EXTENDING.md, "Feature flags").
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from vienna_daily.core.config import PROJECT_ROOT
from vienna_daily.core.config_schema import check_keys, read_yaml, upgrade

DEFAULT_FLAGS = PROJECT_ROOT / "config" / "flags.yaml"

FLAGS: Mapping[str, str] = MappingProxyType(
    {
        "real_publish": (
            "publish for real through the publisher plugins (also needs dry_run: false in "
            "settings.yaml)"
        ),
    }
)


class FlagError(Exception):
    """flags.yaml is invalid, or code asked for a flag that does not exist."""


_BOOL = "tag:yaml.org,2002:bool"


class StrictFlagLoader(yaml.SafeLoader):
    """A SafeLoader for flags.yaml: only `true` / `false` are booleans (YAML 1.1 also reads
    yes / no / on / off as booleans, so `real_publish: on` would publish), and a key given
    twice is an error (else a second line further down would silently win)."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"key {key!r} is given twice", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


StrictFlagLoader.yaml_implicit_resolvers = {
    first: [(tag, regex) for tag, regex in resolvers if tag != _BOOL]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
StrictFlagLoader.add_implicit_resolver(_BOOL, re.compile(r"^(?:true|false)$"), list("tf"))


def _all_off() -> Mapping[str, bool]:
    return MappingProxyType(dict.fromkeys(FLAGS, False))


@dataclass(frozen=True)
class Flags:
    values: Mapping[str, bool] = field(default_factory=_all_off)

    def is_on(self, name: str) -> bool:
        if name not in FLAGS:
            raise FlagError(f"Unknown feature flag {name!r} (known: {', '.join(sorted(FLAGS))})")
        return self.values.get(name, False) is True

    def on(self) -> tuple[str, ...]:
        return tuple(sorted(name for name in FLAGS if self.is_on(name)))


def parse_flags(data: Mapping[str, Any], where: str = "flags.yaml") -> Flags:
    data = upgrade("flags", data, FlagError, where)
    check_keys(data, ("flags",), "", FlagError, where)
    raw = data.get("flags")
    if raw is None:  # no flags section (or an empty one): every flag off
        raw = {}
    if not isinstance(raw, Mapping):
        raise FlagError(f"{where}: 'flags' must map flag names to true or false, got {raw!r}")
    unknown = sorted(str(name) for name in raw if name not in FLAGS)
    if unknown:
        raise FlagError(
            f"{where}: unknown feature flag {', '.join(map(repr, unknown))} "
            f"(known: {', '.join(sorted(FLAGS))})"
        )
    values = dict.fromkeys(FLAGS, False)
    for name, value in raw.items():
        if not isinstance(value, bool):
            raise FlagError(f"{where}: flag '{name}' must be true or false, got {value!r}")
        values[name] = value
    return Flags(MappingProxyType(values))


def load_flags(path: Path | str | None = None) -> Flags:
    path = Path(path) if path else DEFAULT_FLAGS
    return parse_flags(read_yaml(path, "Flags", FlagError, StrictFlagLoader), path.name)
