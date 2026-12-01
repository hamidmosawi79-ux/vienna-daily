"""Logging to the console and to logs/vienna_daily.log."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOGGER_NAME = "vienna_daily"
_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def setup_logging(log_file: Path | str, level: int = logging.INFO) -> logging.Logger:
    """Configure the 'vienna_daily' logger. Safe to call more than once (handlers are replaced)."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
