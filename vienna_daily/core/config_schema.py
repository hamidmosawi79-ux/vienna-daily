"""Versions, allowed keys and migrations for every config file (config/*.yaml).

Every file is read with StrictLoader: the only booleans are `true` and `false` (yes / no /
on / off / True and the like are refused, naming the file and key, because YAML 1.1 reads them
as booleans and `dry_run: off` would mean real publishing), and a key given twice is refused.

Every file carries `config_version`. A file without it is version 0 (written before Stage 5.5).
Older versions are migrated in memory, step by step, with a warning that names the file; a
version newer than this code knows is an error. Unknown keys are an error everywhere, so a
typo never silently falls back to a default.

To change a file's layout: bump its `current` version below, add a migration from the old
version, update config/<file>.yaml, and add a test that migrates the old layout.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Hashable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any

import yaml

VERSION_KEY = "config_version"
DEFAULT_STALL_MINUTES = 10  # ingest proxy.stall_minutes: the default, also for v1 files
DEFAULT_MAX_FPS = 30  # ingest proxy.max_fps: the default, also for v1/v2 files
DEFAULT_HWACCEL = "auto"  # ingest proxy.hwaccel: the default, also for v1/v2 files
log = logging.getLogger("vienna_daily.core.config_schema")

Migration = Callable[[dict[str, Any]], dict[str, Any]]

_BOOL_TAG = "tag:yaml.org,2002:bool"
# Every plain word YAML 1.1 reads as a boolean (the SafeLoader's own pattern, plus y / n).
_YAML11_BOOL = re.compile(
    r"^(?:y|Y|yes|Yes|YES|n|N|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$"
)
_MERGE_TAG = "tag:yaml.org,2002:merge"
_STRICT_BOOL = re.compile(r"^(?:true|false)$")


class StrictLoader(yaml.SafeLoader):
    """A SafeLoader for every config file. Only the plain words `true` and `false` are
    booleans; any other YAML 1.1 boolean word (yes / no / on / off / y / n / True / FALSE ...)
    written unquoted is an error that names the key, so `dry_run: off` can never be read as
    false. Quoted, it is text ('off'). A key given twice in one mapping is an error (else a
    second line further down would silently win). An explicit `!!bool` tag still allows only
    true / false, and merge keys (<<) are refused."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Hashable] = set()
        for key_node, value_node in node.value:
            if key_node.tag == _MERGE_TAG:  # `<<: *anchor` could silently override a key
                raise yaml.constructor.ConstructorError(
                    None,
                    None,
                    "merge keys (<<) are not allowed in config files",
                    key_node.start_mark,
                )
            key = self.construct_object(key_node, deep=deep)
            try:
                hash(key)
            except TypeError:
                raise yaml.constructor.ConstructorError(
                    None, None, f"key {key!r} cannot be a list or mapping", key_node.start_mark
                ) from None
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"key {key!r} is given twice", key_node.start_mark
                )
            seen.add(key)
            _refuse_loose_bool(value_node, f"key {key!r}")
        return super().construct_mapping(node, deep=deep)

    def construct_yaml_bool(self, node: yaml.ScalarNode) -> bool:
        """Only `true` / `false`, also with an explicit tag: `!!bool off` is refused."""
        value = self.construct_scalar(node)
        if value not in ("true", "false"):
            raise yaml.constructor.ConstructorError(
                None, None, f"{value!r} is not a boolean (write true or false)", node.start_mark
            )
        return value == "true"

    def construct_sequence(self, node: yaml.SequenceNode, deep: bool = False) -> list[Any]:
        for item in node.value:
            _refuse_loose_bool(item, "a list item")
        return super().construct_sequence(node, deep=deep)


def _refuse_loose_bool(node: yaml.Node, what: str) -> None:
    if (
        isinstance(node, yaml.ScalarNode)
        and node.style is None  # plain, not quoted
        and node.tag != _BOOL_TAG
        and _YAML11_BOOL.match(node.value)
    ):
        raise yaml.constructor.ConstructorError(
            None,
            None,
            f"{what} must be true or false, got {node.value!r} (only the words true and false "
            f"are booleans; quote it if text is meant)",
            node.start_mark,
        )


StrictLoader.add_constructor(_BOOL_TAG, StrictLoader.construct_yaml_bool)
StrictLoader.yaml_implicit_resolvers = {
    first: [(tag, regex) for tag, regex in resolvers if tag != _BOOL_TAG]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
StrictLoader.add_implicit_resolver(_BOOL_TAG, _STRICT_BOOL, list("tf"))


def _unchanged(data: dict[str, Any]) -> dict[str, Any]:
    return data


def _settings_0_to_1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 1: paths.raw_dir removed (never used); work_dir, store_dir and output_dir set
    explicitly. Precious data (content.db, content/) lives in store_dir, not work_dir."""
    paths = data.get("paths")
    if not isinstance(paths, Mapping):
        return data  # the parser reports the problem
    paths = dict(paths)
    paths.pop("raw_dir", None)
    data_dir = paths.get("data_dir")
    if isinstance(data_dir, str) and data_dir:
        for key, name in (("work_dir", "work"), ("store_dir", "store"), ("output_dir", "output")):
            paths.setdefault(key, str(PurePath(data_dir) / name))
    return {**data, "paths": paths}


def _ingest_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 (Stage 5.6): proxy.stall_minutes replaces the fixed wall-clock timeout.
    Version 1 files get the default."""
    proxy = data.get("proxy")
    if not isinstance(proxy, Mapping):
        return data  # the parser reports the problem
    return {**data, "proxy": {"stall_minutes": DEFAULT_STALL_MINUTES, **proxy}}


def _ingest_2_to_3(data: dict[str, Any]) -> dict[str, Any]:
    """Version 3 (proxy performance): proxy.max_fps (proxies at most 30 fps) and
    proxy.hwaccel (hardware decode, auto-detected, CPU fallback). Version 2 files get the
    defaults."""
    proxy = data.get("proxy")
    if not isinstance(proxy, Mapping):
        return data  # the parser reports the problem
    defaults = {"max_fps": DEFAULT_MAX_FPS, "hwaccel": DEFAULT_HWACCEL}
    return {**data, "proxy": {**defaults, **proxy}}


def _render_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 (Stage 7): fps is a fraction ("30/1" for a version-1 30) and every profile
    has a safe zone; version-1 files get 5 % of the height (top, bottom) and of the width
    (left, right), rounded to whole pixels."""
    profiles = data.get("profiles")
    if not isinstance(profiles, Mapping):
        return data  # the parser reports the problem
    upgraded: dict[str, Any] = {}
    for name, profile in profiles.items():
        if not isinstance(profile, Mapping):
            upgraded[name] = profile  # the parser reports the problem
            continue
        profile = dict(profile)
        fps = profile.get("fps")
        if isinstance(fps, int) and not isinstance(fps, bool):
            profile["fps"] = f"{fps}/1"
        width, height = profile.get("width"), profile.get("height")
        if "safe_zone" not in profile and isinstance(width, int) and isinstance(height, int):
            v, h = round(height * 0.05), round(width * 0.05)
            profile["safe_zone"] = {"top": v, "bottom": v, "left": h, "right": h}
        upgraded[name] = profile
    return {**data, "profiles": upgraded}


def _render_2_to_3(data: dict[str, Any]) -> dict[str, Any]:
    """Version 3 adds the platform folders that receive every configured render profile."""
    output = data.get("output")
    if not isinstance(output, Mapping):
        if "output" in data:
            return data  # the parser reports a bad output section
        output = {}
    return {
        **data,
        "output": {"platforms": ["youtube", "instagram", "tiktok", "facebook"], **output},
    }


def _content_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2: the Gemini API version is a setting (`api_version`), no longer hard-coded.
    Version 1 always used v1beta."""
    return {**data, "api_version": data.get("api_version", "v1beta")}


def _privacy_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 (Stage 7b follow-up, lead 2026-12-08): the head fallback
    (`fallback.head_min_cover`, 0.5) and proof flags by head size and per person
    (`proof.min_head_px` 18 replaces `proof.min_person_px`; `track_iou` 0.3, `track_gap` 4)."""
    fallback, proof = data.get("fallback"), data.get("proof")
    if not isinstance(fallback, Mapping) or not isinstance(proof, Mapping):
        return data  # the parser reports the problem
    proof = {k: v for k, v in proof.items() if k != "min_person_px"}
    return {
        **data,
        "fallback": {"head_min_cover": 0.5, **fallback},
        "proof": {"min_head_px": 18, "track_iou": 0.3, "track_gap": 4, **proof},
    }


def _at_most(value: float, limit: object) -> float:
    """`value`, but never above a numeric `limit` (an old threshold below the default)."""
    if isinstance(limit, bool) or not isinstance(limit, int | float):
        return value  # the parser reports a bad threshold
    return min(value, float(limit))


def _privacy_2_to_3(data: dict[str, Any]) -> dict[str, Any]:
    """Version 3 (lead 2026-12-08): the proof flags NEAR MISSES (faces and people found below
    the threshold, from `detection.face_flag_min` / `person_flag_min`, 0.20) instead of heads
    by size; `proof.min_head_px` is gone."""
    detection, proof = data.get("detection"), data.get("proof")
    if not isinstance(detection, Mapping) or not isinstance(proof, Mapping):
        return data  # the parser reports the problem
    return {
        **data,
        "detection": {
            "face_flag_min": _at_most(0.2, detection.get("face_min_confidence")),
            "person_flag_min": _at_most(0.2, detection.get("object_min_confidence")),
            **detection,
        },
        "proof": {k: v for k, v in proof.items() if k != "min_head_px"},
    }


def _privacy_3_to_4(data: dict[str, Any]) -> dict[str, Any]:
    """Version 4 (lead 2026-12-15): weak faces and plates of an impossible size are not
    pixelated (`plausible`), and a found plate has its own, smaller margin."""
    blur = data.get("blur")
    if not isinstance(blur, Mapping):
        return data  # the parser reports the problem
    plausible = {"face_big_px": 60, "face_big_confidence": 0.6, "close_up_share": 0.4,
                 "plate_max_share": 0.5,
                 "vehicle_margin": 0.1}  # fmt: skip
    return {
        **data,
        "plausible": data.get("plausible", plausible),
        "blur": {"plate_dilate": 0.2, "plate_min_pad_px": 6, "zone_dilate": 0.05, **blur},
    }


def _privacy_4_to_5(data: dict[str, Any]) -> dict[str, Any]:
    """Version 5 (lead 2026-12-15): only what is identifiable at output size is pixelated. The
    sizes (`need`) and scores (`accept`) are new rules, so the shipped values replace the old
    sections; `plausible` and the fallbacks' own size rules are gone."""
    detection, fallback, blur = (data.get(k) for k in ("detection", "fallback", "blur"))
    if not (
        isinstance(detection, Mapping)
        and isinstance(fallback, Mapping)
        and isinstance(blur, Mapping)
    ):
        return data  # the parser reports the problem
    gone = ("margin", "person_face_ratio", "head_min_cover")
    check = data.get("check")
    gate = {}
    if isinstance(check, Mapping):
        old = check.get("min_recall_face")
        stricter = old if isinstance(old, float) and old > 0.95 else 0.95
        gate = {"check": {**check, "min_recall_face": stricter}}
    accept = {"face_on_person": 0.35, "close_up_share": 0.4, "face_alone": 0.75, "person": 0.5,
              "plate": 0.35, "plate_min_aspect": 2.2, "plate_max_aspect": 6.0,
              "plate_inside": 0.7, "plate_max_share": 0.3, "flag_band": 0.05}  # fmt: skip
    return {
        **{k: v for k, v in data.items() if k != "plausible"},
        **gate,
        "need": {"face_min_px": 24, "person_min_px": 145, "plate_min_px": 40,
                 "vehicle_min_px": 100},
        "accept": data.get("accept", accept),
        "fallback": {"bust_head": 0.6, "same_vehicle_iou": 0.6,
                     **{k: v for k, v in fallback.items() if k not in gone},
                     "plate_zone": [0.0, 0.33, 1.0, 0.9]},
        "blur": {"head_dilate": 0.25, **{k: v for k, v in blur.items() if k != "zone_dilate"}},
    }  # fmt: skip


def _privacy_5_to_6(data: dict[str, Any]) -> dict[str, Any]:
    """Version 6 (lead 2026-12-18): fewer plate zones. The shipped `need.vehicle_min_px` 100
    becomes 140 and `fallback.plate_keep_confidence` 0.6 becomes 0.45. Values a user changed
    are kept."""
    need, fallback = data.get("need"), data.get("fallback")
    if not (isinstance(need, Mapping) and isinstance(fallback, Mapping)):
        return data  # the parser reports the problem
    shipped = {("need", "vehicle_min_px"): (100, 140),
               ("fallback", "plate_keep_confidence"): (0.6, 0.45)}  # fmt: skip
    new = {"need": dict(need), "fallback": dict(fallback)}
    for (section, key), (old, value) in shipped.items():
        if new[section].get(key) == old:
            new[section][key] = value
    return {**data, **new}


def _privacy_6_to_7(data: dict[str, Any]) -> dict[str, Any]:
    """Version 7 (lead 2026-12-24): the blur has a switch. An older file always blurred."""
    return {"enabled": True, **data}


def _brand_1_to_2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 (lead 2026-12-25): the two-line captions of the videos. Older files get the
    shipped style."""
    captions = {"wide_size": 44, "tall_size": 40, "english": "#FFFFFF", "persian": "#FFD700",
                "box_alpha": 150, "footer_size": 24, "footer_gap": 16,
                "footer_outline": 2}  # fmt: skip
    return {"captions": captions, **data}


@dataclass(frozen=True)
class Schema:
    file: str  # e.g. "settings.yaml"
    current: int
    # migrations[n] turns a version-n mapping into a version-(n + 1) mapping.
    migrations: Mapping[int, Migration] = field(default_factory=dict)


SCHEMAS: Mapping[str, Schema] = {
    "settings": Schema("settings.yaml", 1, {0: _settings_0_to_1}),
    "ingest": Schema("ingest.yaml", 3, {0: _unchanged, 1: _ingest_1_to_2, 2: _ingest_2_to_3}),
    "content": Schema("content.yaml", 2, {0: _unchanged, 1: _content_1_to_2}),
    "topics": Schema("topics.yaml", 1, {0: _unchanged}),
    "brand": Schema("brand.yaml", 2, {0: _unchanged, 1: _brand_1_to_2}),
    "plugins": Schema("plugins.yaml", 1, {0: _unchanged}),
    "render": Schema("render.yaml", 3, {0: _unchanged, 1: _render_1_to_2, 2: _render_2_to_3}),
    "flags": Schema("flags.yaml", 1, {0: _unchanged}),
    "scenes": Schema("scenes.yaml", 1, {0: _unchanged}),
    "privacy": Schema(
        "privacy.yaml",
        7,
        {
            0: _unchanged,
            1: _privacy_1_to_2,
            2: _privacy_2_to_3,
            3: _privacy_3_to_4,
            4: _privacy_4_to_5,
            5: _privacy_5_to_6,
            6: _privacy_6_to_7,
        },
    ),
}


def upgrade(
    kind: str, data: Mapping[str, Any], error: type[Exception], where: str = ""
) -> dict[str, Any]:
    """Check `config_version`, migrate older versions to the current one, and return the
    mapping WITHOUT the version key (parsers never see it)."""
    schema = SCHEMAS[kind]
    name = where or schema.file
    result = dict(data)
    version = result.pop(VERSION_KEY, 0)
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise error(f"'{VERSION_KEY}' in {name} must be a whole number >= 0, got {version!r}")
    if version > schema.current:
        raise error(
            f"{name} is config_version {version}, but this code reads up to version "
            f"{schema.current} (update the code, or use an older config)"
        )
    if version < schema.current:
        log.warning(
            "%s is config_version %d; read as version %d (update the file to stop this warning)",
            name,
            version,
            schema.current,
        )
    while version < schema.current:
        result = schema.migrations[version](result)
        version += 1
    return result


def check_keys(
    node: Mapping[str, Any],
    allowed: Collection[str],
    where: str,
    error: type[Exception],
    what: str,
) -> None:
    """Fail on any key not in `allowed` (`where` is the dotted prefix, e.g. 'proxy.')."""
    unknown = sorted(str(key) for key in node if key not in allowed)
    if unknown:
        names = ", ".join(f"'{where}{key}'" for key in unknown)
        raise error(f"Unknown {what} setting {names} (allowed here: {', '.join(sorted(allowed))})")


def read_yaml(path: Path, what: str, error: type[Exception]) -> Mapping[str, Any]:
    """Read a YAML config file (a mapping at the top level) with StrictLoader. `what` names
    the file in errors, e.g. "Ingest settings"; every error names the path. The parser then
    calls upgrade() on the result."""
    if not path.is_file():
        raise error(f"{what} file not found: {path}")
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)  # a SafeLoader
    except yaml.YAMLError as exc:
        raise error(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise error(f"{path} must contain a mapping at the top level")
    return data
