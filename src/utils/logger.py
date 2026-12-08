from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from loguru import logger as _logger

_CONFIGURED = False


def configure_logging(
    log_dir: str = "logs",
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "10 days",
) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    _logger.remove()

    _logger.add(
        sys.stderr,
        level=level,
        colorize=not bool(os.getenv("VERCEL")),
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
            "- <level>{message}</level>"
        ),
    )

    if not os.getenv("VERCEL"):
        for target_dir in (Path(log_dir), Path(tempfile.gettempdir()) / "clauseplain_logs"):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                _logger.add(
                    str(target_dir / "platform.log"),
                    level=level,
                    rotation=rotation,
                    retention=retention,
                    backtrace=True,
                    diagnose=False,
                    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
                )
                break
            except OSError:
                continue

    _CONFIGURED = True


def get_logger(name: str):
    if not _CONFIGURED:
        configure_logging()
    return _logger.bind(module=name)
