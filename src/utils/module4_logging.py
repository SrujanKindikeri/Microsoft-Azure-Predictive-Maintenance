"""
module4_logging.py
------------------
Module IV logging configuration.

Mirrors the Module II / III logging design with a separate ``module_4``
logger that writes to ``logs/module_4/`` — so the four log hierarchies
never overlap.

Log files written:
  logs/module_4/module_4.log   — all levels from Module IV
  logs/module_4/execution.log  — INFO and above (execution progress)
  logs/module_4/error.log      — ERROR and CRITICAL only
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LOG_DIR: Path = PROJECT_ROOT / "logs" / "module_4"

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

MODULE_4_LOGGER_NAME: str = "module_4"

MAX_LOG_BYTES: int = 5 * 1024 * 1024  # 5 MB per file
BACKUP_COUNT: int = 3  # keep 3 rotated backups


# ── Internal helpers (mirror Module II/III pattern) ────────────────────────────

def _ensure_log_dir() -> None:
    """Create the logs/module_4 directory if it does not exist."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _build_file_handler(
    filename: str,
    level: int,
    fmt: logging.Formatter,
) -> logging.Handler:
    """Return a configured RotatingFileHandler that writes to LOG_DIR/filename."""
    handler = RotatingFileHandler(
        LOG_DIR / filename,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(fmt)
    handler._pdm_module4 = True  # tag so tests can identify our handlers
    return handler


def _build_console_handler(
    level: int,
    fmt: logging.Formatter,
) -> logging.StreamHandler:
    """Return a configured StreamHandler writing to stdout."""
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(fmt)
    handler._pdm_module4 = True
    return handler


# ── Public logging API ──────────────────────────────────────────────────────────

def setup_module4_logging(console_level: int = logging.DEBUG) -> logging.Logger:
    """
    Configure the ``module_4`` root logger once and return it.

    Calling this function a second time is safe — handlers are not added
    twice because of the early-return guard.

    Parameters
    ----------
    console_level : int
        Minimum level emitted to the console (default DEBUG).

    Returns
    -------
    logging.Logger
        The configured ``module_4`` root logger.
    """
    _ensure_log_dir()

    logger = logging.getLogger(MODULE_4_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    logger.propagate = False

    fmt = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    logger.addHandler(_build_console_handler(console_level, fmt))
    logger.addHandler(_build_file_handler("module_4.log", logging.DEBUG, fmt))
    logger.addHandler(_build_file_handler("execution.log", logging.INFO, fmt))
    logger.addHandler(_build_file_handler("error.log", logging.ERROR, fmt))

    logger.info("Module IV logging initialised — log dir: %s", LOG_DIR)
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger of ``module_4``.

    Use this in every Module IV sub-module::

        from src.utils.module4_logging import get_logger
        logger = get_logger(__name__)

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        Child logger whose full name starts with ``module_4.``.
    """
    short_name = name.split("src.")[-1] if "src." in name else name

    if not logging.getLogger(MODULE_4_LOGGER_NAME).handlers:
        setup_module4_logging()

    if short_name == MODULE_4_LOGGER_NAME or short_name.startswith(MODULE_4_LOGGER_NAME + "."):
        return logging.getLogger(short_name)

    return logging.getLogger(f"{MODULE_4_LOGGER_NAME}.{short_name}")


def log_exception(
    exc: BaseException,
    context: str = "",
    extra_details: dict[str, Any] | None = None,
) -> None:
    """
    Log an exception with full traceback at ERROR level using the Module IV logger.

    Parameters
    ----------
    exc : BaseException
        The exception to log.
    context : str
        Optional human-readable context string.
    extra_details : dict | None
        Optional additional metadata.
    """
    logger = get_logger("utils.module4_logging")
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
