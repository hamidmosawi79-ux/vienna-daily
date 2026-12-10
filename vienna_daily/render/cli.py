"""python -m vienna_daily.render --plan PLAN [--dry-run]

The render of one date (Stage 7, first cut): one video-only MP4 per output profile of one
APPROVED shot plan, in <output_dir>/video/daily_fact_<date>_<profile>.mp4.

Refused before any work (render/inputs.py):

- a plan that is not APPROVED (a draft, a rejected plan, a superseded one);
- a Daily Fact of the plan's date that is not APPROVED and unchanged since its approval;
- a source clip that is not in the footage folder (config/ingest.yaml) or that changed since
  the plan was made.

The frames then go through exactly what the lead saw on the proof sheet (render/proof.py):
its masks, the pixelation, the crop and the scale of each profile, one H.264 segment per
shot and profile, and a dip to black between sections (render/chain.py). A missing proof, or
one made with other models, privacy settings or ffmpeg, is refused here, before the heavy
work: it is never guessed.

The sound (render/audio.py, Stage 7d) is every shot's own audio in the profile's order,
dipped to silence where the picture dips to black and normalised to `audio.target_lufs`
(EBU R128); the Daily Fact's text (render/text.py) is blended on the frames inside the
profile's own safe zone, for the window its `text:` gives. Still missing (Stage 7e-7f): the QA
gate (edit/profiles.verify_output) and the render manifest (contracts/render_manifest.py).
Nothing is published here (Stage 8).

--dry-run: every check (the inputs AND the proof's masks) and no video, so it answers "can
this date be rendered now?".

The heavy part runs under the shared heavy-job lock (core/job_lock). Without --plan the name
is asked for (the menu runs the command with no arguments: "6 Later stages" -> Render).
Exit codes: 0 done; 1 refused or failed (the message says why).

    .venv\\Scripts\\python.exe -m vienna_daily.render.proof --plan shot-plan-2026-12-07-02.json
    .venv\\Scripts\\python.exe -m vienna_daily.render --plan shot-plan-2026-12-07-02.json --dry-run
    .venv\\Scripts\\python.exe -m vienna_daily.render --plan shot-plan-2026-12-07-02.json
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from vienna_daily.content.settings import ContentConfigError, ContentSettings, load_content_settings
from vienna_daily.content.store import FactStore, StoreError
from vienna_daily.contracts.scenes import ShotPlan
from vienna_daily.core import ConfigError, Paths, build_paths, load_config, setup_logging
from vienna_daily.core.config import Config
from vienna_daily.core.job_lock import JobLock, JobLockError, lock_dir
from vienna_daily.core.media_tools import ToolError
from vienna_daily.core.run_manifest import code_version
from vienna_daily.core.safe_files import sha256
from vienna_daily.edit.profiles import RenderProfile, RenderProfileError, load_render_profiles
from vienna_daily.ingest.errors import IngestError
from vienna_daily.ingest.settings import load_ingest_settings
from vienna_daily.overlay import BrandError, OverlayError, load_brand
from vienna_daily.render.audio import (
    AudioError,
    SoundSettings,
    build as build_sound,
    load_sound_settings,
    mux as mux_sound,
    shots_of,
)
from vienna_daily.render.chain import (
    ChainError,
    VideoSettings,
    load_video_settings,
    render_videos,
)
from vienna_daily.render.detectors import DetectorError
from vienna_daily.render.inputs import (
    ApprovedFact,
    RenderInputError,
    approved_fact,
    approved_plan,
    check_sources,
)
from vienna_daily.render.privacy_masks import MaskError, MaskStore
from vienna_daily.render.privacy_settings import (
    PrivacyConfigError,
    PrivacySettings,
    load_privacy_settings,
)
from vienna_daily.render.proof import OUTPUT_FPS, ProofError, stream
from vienna_daily.render.text import TextError, TextLayer, layer as text_layer
from vienna_daily.scenes.analysis import AnalysisError, Tools
from vienna_daily.scenes.plan import PlanError, StoredPlan

log = logging.getLogger(__name__)

SEGMENTS = "render"  # <work_dir>/render/<plan stem>: the segments (rebuildable)
VIDEO = "video"  # <output_dir>/video: the videos of every date


def video_folder(paths: Paths) -> Path:
    return paths.output_dir / VIDEO


def video_file(paths: Paths, plan: ShotPlan, profile: str) -> Path:
    """`daily_fact_<date>_<profile>.mp4` in the output folder (docs/PLAN.md, Stage 7)."""
    return video_folder(paths) / f"daily_fact_{plan.date}_{profile}.mp4"


def place_video(source: Path, target: Path) -> str:
    """Copy a rendered video to its output path (a half copy never appears there) and return
    the copy's SHA-256. A re-render replaces the previous output of that profile."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(source, temporary)
        digest = sha256(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def check_profiles(plan: ShotPlan, profiles: Mapping[str, RenderProfile]) -> None:
    """Refuse a plan that uses a profile config/render.yaml does not have (as the chain does)."""
    missing = sorted(set(plan.profiles) - set(profiles))
    if missing:
        raise ChainError(f"the plan uses profiles not in render.yaml: {', '.join(missing)}")


def check_masks(plan: ShotPlan, masks: MaskStore, s: PrivacySettings) -> int:
    """Every shot's proof masks, checked by the same rule as the render (render/chain.py):
    a missing proof, another frame grid or a count that does not fit is refused here, before
    the heavy work. Returns how many shots were checked."""
    every = s.detection.every_nth_frame
    for shot in plan.shots:
        total = round((shot.end - shot.start) * OUTPUT_FPS)
        masks.load(shot, every, total)
    return len(plan.shots)


def approved_daily_fact(item: StoredPlan, paths: Paths, settings: ContentSettings) -> ApprovedFact:
    """The approved fact of the plan's date (render/inputs.py). content.db is precious and is
    never created just to look for a fact: a missing one is a plain error."""
    db_path = paths.store_dir / "content.db"
    if not db_path.is_file():
        raise RenderInputError(
            f"no Daily Fact store at {db_path}: make the fact of {item.plan.date} and approve "
            "it first (menu: Daily fact, or python -m vienna_daily.content.daily_fact --date "
            f"{item.plan.date})"
        )
    with FactStore(db_path, settings.repeat_similarity_threshold) as store:
        return approved_fact(item.plan, store, paths.store_dir / "content")


def profile_seconds(plan: ShotPlan, name: str) -> float:
    """The seconds profile `name` holds (its text window is counted over all of them)."""
    return sum(shot.end - shot.start for shot in shots_of(plan, name))


def render(
    item: StoredPlan,
    config: Config,
    paths: Paths,
    profiles: Mapping[str, RenderProfile],
    privacy: PrivacySettings,
    video: VideoSettings,
    tools: Tools,
    masks: MaskStore,
    texts: Mapping[str, TextLayer],
    sound_settings: SoundSettings,
) -> Mapping[str, Path]:
    """The video chain and the sound of `item` under the shared heavy-job lock (core/job_lock);
    returns the finished (picture and sound) file of each profile, in <work_dir>/render/<plan
    stem> (rebuildable work data)."""
    work = paths.work_dir / SEGMENTS / item.path.stem
    with JobLock(lock_dir(config.project_root, paths.work_dir), f"render {item.path.name}"):
        result = render_videos(
            item.plan, profiles, stream(tools), masks, privacy, video, tools, work, texts=texts
        )
        finals: dict[str, Path] = {}
        for name in sorted(result.videos):
            sound = build_sound(item.plan, profiles[name], video, sound_settings, tools, work)
            final = work / f"{name}-final.mp4"
            mux_sound(result.videos[name].path, sound, final, profiles[name], tools)
            finals[name] = final
        return finals


def ask_plan() -> str:
    """The plan file name, asked when --plan is not given (the menu runs the command with no
    arguments). "" when there is no terminal to ask on or the answer is empty."""
    try:
        return input("Shot plan file name in data/store/shot_plans: ").strip()
    except EOFError:  # no terminal (a pipe, a job): the caller reports it
        return ""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vienna_daily.render",
        description="Render the approved shot plan of one date into one video per output "
        "profile (video only for now; nothing is published).",
    )
    parser.add_argument("--plan", help="an APPROVED shot plan file name (asked for when left out)")
    parser.add_argument(
        "--dry-run", action="store_true", help="check the inputs and the proof, write no video"
    )
    args = parser.parse_args(argv)
    try:
        plan_name = args.plan or ask_plan()
        if not plan_name:
            raise RenderInputError("no shot plan was given: nothing was rendered")
        config = load_config()
        paths = build_paths(config)
        setup_logging(paths.log_file)
        profiles = load_render_profiles()
        privacy = load_privacy_settings()
        video = load_video_settings()
        content = load_content_settings()
        item = approved_plan(paths.store_dir / "shot_plans", plan_name)
        check_profiles(item.plan, profiles)
        check_sources(item.plan, Path(load_ingest_settings().source))
        fact = approved_daily_fact(item, paths, content)
        tools = Tools.find()
        masks = MaskStore.for_plan(paths.work_dir, item.path, item.sha256, privacy, tools)
        checked = check_masks(item.plan, masks, privacy)
        brand = load_brand()
        sound_settings = load_sound_settings()
        texts: dict[str, TextLayer] = {
            name: text_layer(fact.spec, brand, profile, profile_seconds(item.plan, name))
            for name, profile in profiles.items()
            if name in item.plan.profiles
        }
        code = code_version(config.project_root)
        print(f"Code: {code}")
        print(
            f"Plan {item.path.name}: {len(item.plan.shots)} shots, "
            f"{', '.join(sorted(item.plan.profiles))}"
        )
        print(f"Daily Fact for {item.plan.date}: approved ({Path(fact.file.path).name})")
        print(f"Proof masks: {checked} shots checked in {masks.folder}")
        for name in sorted(texts):
            shown = texts[name]
            print(f"Text {name}: frames {shown.first}..{shown.last - 1} (inside its safe zone)")
        if args.dry_run:
            for name in sorted(item.plan.profiles):
                print(f"Would write {video_file(paths, item.plan, name)}")
            print("Dry run: no video written.")
            return 0
        log.info("render %s started, code %s", item.path.name, code)
        finals = render(
            item, config, paths, profiles, privacy, video, tools, masks, texts, sound_settings
        )
        work = paths.work_dir / SEGMENTS / item.path.stem
        for name in sorted(finals):
            target = video_file(paths, item.plan, name)
            digest = place_video(finals[name], target)
            size = target.stat().st_size / (1024 * 1024)
            print(
                f"{target}: sound {sound_settings.target_lufs:g} LUFS, {size:.1f} MiB, "
                f"SHA-256 {digest}"
            )
        print(f"Segments: {work}")
        print(
            "Review the videos before anything is published; the QA gate and the render "
            "manifest follow in Stage 7e-7f."
        )
        log.info("render %s finished", item.path.name)
        return 0
    except (
        ConfigError,
        RenderInputError,
        RenderProfileError,
        PrivacyConfigError,
        ContentConfigError,
        IngestError,
        PlanError,
        ChainError,
        MaskError,
        ProofError,
        AudioError,
        TextError,
        BrandError,
        OverlayError,
        AnalysisError,
        DetectorError,
        ToolError,
        StoreError,
        JobLockError,
        OSError,
    ) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
