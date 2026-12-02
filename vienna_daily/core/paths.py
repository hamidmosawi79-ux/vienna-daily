"""All project paths, derived from Config.

ensure() creates only OUTPUT folders (data, work, store, output, logs). It never creates an
input folder: source footage is configured per stage (config/ingest.yaml) and must already
exist."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vienna_daily.core.config import Config


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    work_dir: Path  # rebuildable: clips.db, proxies
    store_dir: Path  # precious: content.db, content/ (approved facts)
    output_dir: Path
    logs_dir: Path
    log_file: Path

    def outputs(self) -> tuple[Path, ...]:
        return (self.data_dir, self.work_dir, self.store_dir, self.output_dir, self.logs_dir)

    def ensure(self) -> Paths:
        for folder in self.outputs():
            folder.mkdir(parents=True, exist_ok=True)
        return self


def build_paths(config: Config, create: bool = True) -> Paths:
    logs_dir = config.project_root / "logs"
    paths = Paths(
        project_root=config.project_root,
        data_dir=config.data_dir,
        work_dir=config.work_dir,
        store_dir=config.store_dir,
        output_dir=config.output_dir,
        logs_dir=logs_dir,
        log_file=logs_dir / "vienna_daily.log",
    )
    return paths.ensure() if create else paths
