"""
logging_config.py
-----------------
Centralised logging configuration for Module II.

Design decisions:
- Every logger in Module II is a child of the named root "module_2",
  so all configuration is applied once at this root and inherited.
- Handlers are attached only to the "module_2" root logger.
  propagate=True is the Python default, so child loggers bubble
  messages up and the handlers on the root fire exactly once.
- A guard (if logger.handlers) prevents duplicate handlers on
  repeated imports or calls to get_logger().
- Module I loggers use a different named root ("module_1" or the
  root ""), so no cross-module handler bleed is possible.

Log files written:
  logs/module_2/module_2.log   — all levels from Module II
  logs/module_2/execution.log  — INFO and above (execution progress)
  logs/module_2/error.log      — ERROR and CRITICAL only
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────
LOG_DIR: Path = Path(__file__).resolve().parents[3] / "logs" / "module_2"

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

MODULE_2_LOGGER_NAME: str = "module_2"

# Rotating file handler limits — prevents unlimited log growth.
MAX_LOG_BYTES: int = 5 * 1024 * 1024  # 5 MB per file
BACKUP_COUNT: int = 3  # keep 3 rotated backups


# ── Internal helpers ───────────────────────────────────────────────────────────

def _ensure_log_dir() -> None:
    """Create the logs/module_2 directory if it does not exist."""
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
    handler._pdm_module2 = True  # tag so tests can identify our handlers
    return handler


def _build_console_handler(
    level: int,
    fmt: logging.Formatter,
) -> logging.StreamHandler:
    """Return a configured StreamHandler writing to stdout."""
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(fmt)
    handler._pdm_module2 = True  # tag so tests can identify our handlers
    return handler


# ── Public API ─────────────────────────────────────────────────────────────────

def setup_module2_logging(console_level: int = logging.DEBUG) -> logging.Logger:
    """
    Configure the 'module_2' root logger once and return it.

    Calling this function a second time is safe — handlers are not
    added twice because of the early-return guard.

    Parameters
    ----------
    console_level : int
        Minimum level emitted to the console (default: DEBUG so that
        all messages are visible during development).

    Returns
    -------
    logging.Logger
        The configured 'module_2' root logger.
    """
    _ensure_log_dir()

    logger = logging.getLogger(MODULE_2_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)  # lowest possible — handlers filter further

    # Guard: do not add handlers more than once
    if logger.handlers:
        return logger

    # Prevent messages from bubbling further to the root (stdlib) logger.
    # This stops duplicate output if some other part of the project sets
    # up a root-level handler.
    logger.propagate = False

    fmt = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 1. Console — configurable level
    logger.addHandler(_build_console_handler(console_level, fmt))

    # 2. module_2.log — all levels
    logger.addHandler(_build_file_handler("module_2.log", logging.DEBUG, fmt))

    # 3. execution.log — INFO and above (progress / execution flow)
    logger.addHandler(_build_file_handler("execution.log", logging.INFO, fmt))

    # 4. error.log — ERROR and CRITICAL only
    logger.addHandler(_build_file_handler("error.log", logging.ERROR, fmt))

    logger.info("Module II logging initialised — log dir: %s", LOG_DIR)
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger of 'module_2'.

    Use this in every Module II sub-module:

        from src.module_2.logger.logging_config import get_logger
        logger = get_logger(__name__)

    Messages from child loggers propagate to the 'module_2' root logger
    (and its handlers) exactly once.

    Parameters
    ----------
    name : str
        Typically __name__ of the calling module.

    Returns
    -------
    logging.Logger
        Child logger whose full name is 'module_2.<name>'.
    """
    # Strip the leading package path so names look clean in log output,
    # e.g.  "src.module_2.main" → "module_2.main"
    short_name = name.split("src.")[-1] if "src." in name else name

    # Make sure the root logger is set up before the child is used.
    if not logging.getLogger(MODULE_2_LOGGER_NAME).handlers:
        setup_module2_logging()

    # Avoid double-prefixing: if short_name already starts with "module_2",
    # use it as-is; otherwise prepend the root logger name.
    if short_name == MODULE_2_LOGGER_NAME or short_name.startswith(MODULE_2_LOGGER_NAME + "."):
        return logging.getLogger(short_name)

    return logging.getLogger(f"{MODULE_2_LOGGER_NAME}.{short_name}")
