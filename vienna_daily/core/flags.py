"""Feature flags: config/flags.yaml, the one place that switches capabilities on.

Every new capability is behind a flag, and every flag is OFF unless flags.yaml says `true`.
A flag exists only if it is listed in FLAGS below (name -> what it switches on); flags.yaml
may not name any other, and a value must be exactly `true` or `false` (not yes / on / 1),
each flag given once (read_yaml's StrictLoader). A known flag missing from flags.yaml is off.
`doctor` lists the flags that are on.

    flags = load_flags()
    if flags.is_on("real_publish"): ...

Adding a flag: an entry in FLAGS, a line `name: false` in config/flags.yaml, and the code
asks flags.is_on("name") (docs/EXTENDING.md, "Feature flags").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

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
    return parse_flags(read_yaml(path, "Flags", FlagError), path.name)
