"""
module5_logging.py
------------------
Module V logging configuration.

Reuses the shared formatting and rotation constants from Module IV to avoid
duplicating logging configuration, while routing Module V records to an
isolated ``module_5`` logger and ``logs/module_5/`` directory.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.utils.module4_logging import (
    BACKUP_COUNT,
    DATE_FORMAT,
    LOG_FORMAT,
    MAX_LOG_BYTES,
    PROJECT_ROOT,
)

LOG_DIR: Path = PROJECT_ROOT / "logs" / "module_5"
MODULE_5_LOGGER_NAME: str = "module_5"


def setup_module5_logging(console_level: int = logging.INFO) -> logging.Logger:
    """Configure the ``module_5`` root logger once and return it."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(MODULE_5_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    logger.propagate = False
    fmt = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(fmt)
    console_handler._pdm_module5 = True
    logger.addHandler(console_handler)

    for filename, level in (
        ("module_5.log", logging.DEBUG),
        ("execution.log", logging.INFO),
        ("error.log", logging.ERROR),
    ):
        handler = RotatingFileHandler(
            LOG_DIR / filename,
            maxBytes=MAX_LOG_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(fmt)
        handler._pdm_module5 = True
        logger.addHandler(handler)

    logger.info("Module V logging initialised — log dir: %s", LOG_DIR)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under ``module_5``."""
    short_name = name.split("src.")[-1] if "src." in name else name
    if not logging.getLogger(MODULE_5_LOGGER_NAME).handlers:
        setup_module5_logging()
    if short_name == MODULE_5_LOGGER_NAME or short_name.startswith(MODULE_5_LOGGER_NAME + "."):
        return logging.getLogger(short_name)
    return logging.getLogger(f"{MODULE_5_LOGGER_NAME}.{short_name}")


def log_exception(
    exc: BaseException,
    context: str = "",
    extra_details: dict[str, Any] | None = None,
) -> None:
    """Log an exception with traceback at ERROR level using the Module V logger."""
    logger = get_logger("utils.module5_logging")
    details_str = f" | Details: {extra_details}" if extra_details else ""
    ctx_str = f" [{context}]" if context else ""
    logger.error(
        "Exception caught%s: %s — %s%s",
        ctx_str,
        type(exc).__name__,
        exc,
        details_str,
        exc_info=True,
    )
