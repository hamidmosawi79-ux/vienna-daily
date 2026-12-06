# 0005. Plugins: data first; code plugins as typed Protocols registered in config

- Status: Accepted (checkpoint B, 2026-12-02, with the lead's amendments)
- Date: 2026-12-02

## Context

Four parts will vary over time:
- render profiles (16:9, 9:16, later 4:5);
- publishers (YouTube, Instagram, TikTok);
- fact sources;
- overlay templates.

Adding one should not mean editing the pipeline. Most variation in render profiles is
numbers, not behaviour: size, crop, safe zones, bitrate. Code for each profile would repeat
the same steps. Today only `GenerateFn` (the Gemini call) is a Protocol, and there is no
registry. Two other approaches were rejected:
- Discovery by scanning folders or by package entry points: what runs would depend on what
  happens to be installed, and nothing reviewable says so.
- Arbitrary import paths in config: any module could be loaded.

## Decision

- **Render profiles are data.**
  - Profiles are defined in `config/render.yaml`, which is versioned and strict.
  - Each profile is validated by a `RenderProfile` model (frozen, ADR 0004).
  - One generic built-in renderer executes every profile.
  - A code plugin is used only where a profile needs behaviour the generic renderer does not
    have. It is named in the profile (`renderer: <plugin name>`) and is otherwise registered
    like any plugin.
- **Code plugins: one Protocol per kind** in `vienna_daily/plugins/protocols.py`: `Renderer`
  (custom render behaviour only), `Publisher`, `FactSource`, `OverlayTemplate`.
  - Each plugin has `name`, `interface_version`, and `settings_model` (a pydantic model of its
    own settings).
  - Its methods take and return contract models only (ADR 0004).
- **Interface versions.** Each kind has one current interface version in core, e.g.
  `PUBLISHER_INTERFACE = 1`.
  - Each plugin declares the version it supports in `interface_version`.
  - At start-up a mismatch is refused, e.g. `plugin 'youtube' (publishers) supports interface
    1, this code needs 2: update the plugin`.
  - A breaking Protocol change bumps the version, and every plugin is updated in the same PR.
- **Registration via config only.**
  - `config/plugins.yaml` (versioned, strict) lists, per kind, each plugin's name, its
    `module:attribute`, `enabled`, and its settings.
  - Only modules under `vienna_daily.plugins.` may be named. There is no auto-discovery.
  - New plugins default to `enabled: false` (item 6, feature flags).
- **`load_plugins(path=config/plugins.yaml) -> Registry` runs once at start-up and fails
  fast.** For every enabled entry it checks:
  - the module imports;
  - the object has every Protocol member;
  - the interface version matches;
  - the settings validate.

  The pipeline asks the registry by kind and name (`registry.publisher("youtube")`) and never
  imports a plugin module itself.
- **Shared conformance tests per kind** (`tests/plugins/test_conformance_<kind>.py`):
  - They are parametrized automatically over every plugin registered in
    `config/plugins.yaml`, plus the test dummy.
  - A new plugin is tested without writing new conformance tests.
  - A dummy plugin under `tests/` registers through a test `plugins.yaml` with no change to
    core code.
- **Publisher contract: publishing is idempotent** (as built in item 2b,
  `vienna_daily/publish/`).
  - Core, not the plugin, records every attempt in `data/store/publish.db` (its own numbered
    migrations, `auto_migrate=False`, created only by the first real publish), because it
    cannot be rebuilt.
  - The duplicate key is (SHA-256 of the output file, platform, render profile). A key
    recorded as succeeded is never published again; core reports the existing upload id.
    A `started` (aborted) or `failed` attempt may run again; `attempts` counts them. If the
    plugin returned but the receipt is invalid or the file changed, the key is
    `needs_review` and never retried automatically (the upload may exist).
  - Dry runs are never recorded and never open publish.db.
  - Tests: a second publish of the same output to the same platform and profile does not
    call the plugin; another profile, platform or file does.
- **Core rules stay in core, not in plugins:**
  - Publishing is off unless BOTH `dry_run: false` (settings.yaml) and the feature flag
    `real_publish` is on (config/flags.yaml, item 6). Otherwise core never builds or calls
    a publisher (amended in item 2b: stricter than passing `dry_run` to the plugin, which a
    plugin could ignore).
  - Credentials: a publisher declares the names it needs (`credential_names`); core reads
    them from `.env` or the Windows Credential Manager (keyring) only for a real publish,
    and removes their values from everything it logs, stores or raises. A plugin setting
    that looks like a credential is refused at load.
  - Official platform APIs only.

## Example

```yaml
# config/render.yaml: a new format is a few lines of data, no code
config_version: 1
profiles:
  shorts_9x16:
    width: 1080
    height: 1920
    fps: 30
    crop: per_shot_window      # from Stage 6
    safe_zone: {top: 0.12, bottom: 0.20}
    video_bitrate: 12M
```

```yaml
# config/plugins.yaml: a code plugin
config_version: 1
publishers:
  youtube:
    module: vienna_daily.plugins.publish.youtube:YouTubePublisher
    enabled: false
    settings: {privacy: private, category_id: 19}
```

```python
# vienna_daily/plugins/publish/youtube.py
class YouTubePublisher:  # satisfies Publisher, structurally
    name = "youtube"
    interface_version = 1
    settings_model = YouTubeSettings

    credential_names = ("YOUTUBE_REFRESH_TOKEN",)

    def publish(self, job: PublishJob, video: Path, credentials: Credentials) -> PublishReceipt: ...
```

- Adding a 4:5 feed format is one new profile in `render.yaml`.
- Adding TikTok is a new module plus one `plugins.yaml` entry.

In both cases no existing module changes. The conformance tests pick the new item up
automatically.

## Consequences

- What runs is exactly what `render.yaml` and `plugins.yaml` list, so it is reviewable and
  recorded in each run manifest (item 7).
- Most new formats need no code and no code review, only a validated config change.
- A plugin built for another interface version is refused at start-up, never half-run.
- The same video cannot be uploaded twice to one platform, even if a run is repeated after a
  crash.
- Plugins cannot bypass `dry_run`, credentials handling, contract validation or the publish
  log, because those stay in core.
