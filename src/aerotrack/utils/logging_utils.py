"""Logging configuration for AeroTrack.

Provides formatted console and file logging with customizable log levels.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
) -> None:
    """Initialize root AeroTrack logger with standard formatters and handlers.

    Args:
        level: Logging verbosity level ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file: Optional path to append log outputs.
    """
    env_level = os.getenv("AEROTRACK_LOG_LEVEL", level).upper()
    numeric_level = getattr(logging, env_level, logging.INFO)

    root_logger = logging.getLogger("aerotrack")
    root_logger.setLevel(numeric_level)

    # Avoid duplicate handlers if setup is called multiple times
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File Handler (if requested)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def get_logger(name: str | None = None) -> logging.Logger:
    """Retrieve an AeroTrack logger instance.

    Args:
        name: Sub-logger name. If None or empty, returns base 'aerotrack' logger.
    """
    if name:
        logger_name = f"aerotrack.{name}" if not name.startswith("aerotrack") else name
    else:
        logger_name = "aerotrack"

    logger = logging.getLogger(logger_name)
    if not logger.hasHandlers() and not logging.getLogger("aerotrack").hasHandlers():
        setup_logging()

    return logger
