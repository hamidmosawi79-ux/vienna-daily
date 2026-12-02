# Extending Vienna Daily

How to add things without breaking what exists. Each section says what works **today** and
what changes when the Stage 5.5 foundation items land. Read `docs/adr/` first for the
decisions behind these rules, and follow `CONTRIBUTING.md` (one pull request per change).

General rules for every extension:

- New behaviour sits behind a feature flag in config, default **off** (Stage 5.5 item 6).
- Settings live in `config/*.yaml`; secrets only in `.env`. No hard-coded model names,
  API versions, sizes or paths in code.
- Every new module has tests; unit tests never touch the network or real footage.
- Nothing is published unless `dry_run: false` **and** a person approves that output.

## Add a fact topic

Today: add a line under a category in `config/topics.yaml`. The pick is deterministic: the
category for a date is `date.toordinal() % <number of categories>`, and the topic within it
rotates by `len(topics)` of that category. So reordering, adding a topic or adding a category
all change which topic future dates get (past facts are stored and do not change). Do it in
its own pull request and say so.

## Add a fact source (a different way to produce a Daily Fact)

Today: the only source is the Gemini flow in `vienna_daily/content/` (research with search
grounding, writing, grounded verification). Model names are in `config/content.yaml`.

After Stage 5.5 item 2 (plugin registry): a fact source is a module implementing the
fact-source Protocol and listed in config; adding one needs no edit to existing modules. Its
output must pass the fact contract (item 1), and a fact still needs a person's approval
(`FactStore.approved`) before anything renders it.

## Add an output profile (a new video size or length)

Planned for Stage 7. Profiles are defined in `config/render.yaml` (`youtube_long`
1920×1080 about 3 min; `vertical` 1080×1920 45–60 s). A new profile, for example a 4:5 feed
format, is a config entry: size, target duration, safe zone, loudness target. Rules that
apply to every profile: never upscale; text only inside the profile's safe zone (tested);
faces and plates blurred; one end-to-end smoke test per profile in CI.

## Add a publishing platform

Planned for Stage 8, as a publisher plugin (item 2). Official platform APIs only, never a
username and password login. The publisher must do nothing with `dry_run: true` (tested:
no network call), and needs a separate approval per output and per platform.

## Data folders

`data/work` currently mixes two kinds of data:

- **Rebuildable** (safe to delete, can be made again from the source footage): `clips.db`,
  `proxies/`.
- **Precious** (cannot be rebuilt): `content.db` and `content/` (approved facts and their
  audit trail).

Until Stage 5.5 item 3 separates them, never move, replace or delete `data/work` as a whole:
work file by file, and back up precious files first. Clip history is never deleted
automatically: clips that leave the source are marked `missing`; only `--prune` deletes rows.
