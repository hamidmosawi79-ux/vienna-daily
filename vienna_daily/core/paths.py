"""All project paths, derived from Config. Data and log folders are created if missing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vienna_daily.core.config import Config


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    work_dir: Path
    output_dir: Path
    logs_dir: Path
    log_file: Path

    def ensure(self) -> "Paths":
        for folder in (self.data_dir, self.raw_dir, self.work_dir, self.output_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def build_paths(config: Config, create: bool = True) -> Paths:
    data_dir = config.data_dir
    logs_dir = config.project_root / "logs"
    paths = Paths(
        project_root=config.project_root,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        work_dir=data_dir / "work",
        output_dir=data_dir / "output",
        logs_dir=logs_dir,
        log_file=logs_dir / "vienna_daily.log",
    )
    return paths.ensure() if create else paths
