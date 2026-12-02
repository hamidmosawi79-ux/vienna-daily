# 0005. Plugins: typed Protocols, registered explicitly in config/plugins.yaml

- Status: Proposed (checkpoint B, 2026-12-02), waiting for the lead's approval
- Date: 2026-12-02

## Context

Four parts will vary over time:
- render profiles (16:9, 9:16, later 4:5);
- publishers (YouTube, Instagram, TikTok);
- fact sources;
- overlay templates.

Adding one should not mean editing the pipeline. Today only `GenerateFn` (the Gemini call)
is a Protocol, and there is no registry. Two other approaches were rejected:
- Discovery by scanning folders or by package entry points: what runs would depend on what
  happens to be installed, and nothing reviewable says so.
- Arbitrary import paths in config: any module could be loaded.

## Decision

- **One Protocol per plugin kind** in `vienna_daily/plugins/protocols.py`: `RenderProfile`,
  `Publisher`, `FactSource`, `OverlayTemplate`. Each has:
  - `name`;
  - `plugin_api: int`, the version of its Protocol;
  - `settings_model`, a pydantic model of the plugin's own settings;
  - the kind's methods, which take and return contract models only (ADR 0004).
- **Registration via config only.** `config/plugins.yaml` follows the same rules as every
  config file: it is versioned and strict. It lists, per kind, each plugin's name, its
  `module:attribute`, `enabled`, and its settings. Only modules under `vienna_daily.plugins.`
  may be named. There is no auto-discovery.
- **`load_plugins(config) -> Registry` runs once at start-up and fails fast.** It checks
  every enabled entry and stops with a clear error naming the entry if any check fails:
  - the module imports;
  - the object has every Protocol member;
  - `plugin_api` matches;
  - the settings validate against `settings_model`.

  The pipeline asks the registry by kind and name (`registry.publisher("youtube")`) and never
  imports a plugin module itself.
- **New plugins default to `enabled: false`** (item 6, feature flags).
- **Core rules stay in core, not in plugins:**
  - The core passes `dry_run` to every publisher, and a plugin cannot turn it off.
  - Credentials come from `.env` through core.
  - Official platform APIs only.
- **Tests:**
  - A dummy plugin under `tests/` registers through a test `plugins.yaml` with no change to
    core code.
  - One shared test per Protocol runs over every plugin in the real `config/plugins.yaml`.

## Example

```yaml
# config/plugins.yaml
config_version: 1
publishers:
  youtube:
    module: vienna_daily.plugins.publish.youtube:YouTubePublisher
    enabled: false
    settings: {privacy: private, category_id: 19}
```

```python
# vienna_daily/plugins/publish/youtube.py
class YouTubeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    privacy: Literal["private", "unlisted", "public"]
    category_id: int


class YouTubePublisher:  # satisfies Publisher, structurally
    name = "youtube"
    plugin_api = 1
    settings_model = YouTubeSettings

    def __init__(self, settings: YouTubeSettings, credentials: Credentials) -> None: ...
    def publish(self, job: PublishJob, *, dry_run: bool) -> PublishResult: ...
```

Adding TikTok then means two changes, both reviewed in a PR: a new module
`plugins/publish/tiktok.py` and one new entry in `plugins.yaml`. No existing module changes.

## Consequences

- What runs is exactly what `plugins.yaml` lists, so it is reviewable and recorded in each
  run manifest (item 7).
- Changing a Protocol in a breaking way bumps `plugin_api`, and every plugin is updated in the
  same PR. Old plugins are refused, not half-supported.
- Plugins cannot bypass `dry_run`, credentials handling or contract validation, because those
  stay in core.
- There is a little more structure than direct imports (a registry and one config file). We
  accept that in exchange for "new plugin = new module + config entry".
