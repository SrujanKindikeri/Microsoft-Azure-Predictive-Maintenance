"""
common.py
---------
Module III utilities and logging configuration.

This module provides:
1. A separate ``module_3`` logger that writes to ``logs/module_3/`` —
   mirroring the Module II design so the two log hierarchies never overlap.
2. Re-exports of key Module II utility functions (create_directories,
   validate_file_path, etc.) so Module III code can import from a single
   location.
3. Module III-specific helpers: ``save_dataframe``, ``load_dataframe``,
   and a Module III-aware ``log_exception``.

Log files written:
  logs/module_3/module_3.log   — all levels from Module III
  logs/module_3/execution.log  — INFO and above (execution progress)
  logs/module_3/error.log      — ERROR and CRITICAL only
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pandas as pd

# ── Re-use Module II exceptions ─────────────────────────────────────────────────
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    DataIngestionException,
    FileNotFoundCustomException,
    ConfigurationException,
    ValidationException,
)
from src.module_2.utils.common import (
    create_directories,
    file_exists,
    validate_file_path,
    read_file_safely,
    validate_input_data,
    handle_file_error,
)

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LOG_DIR: Path = PROJECT_ROOT / "logs" / "module_3"

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

MODULE_3_LOGGER_NAME: str = "module_3"

MAX_LOG_BYTES: int = 5 * 1024 * 1024  # 5 MB per file
BACKUP_COUNT: int = 3  # keep 3 rotated backups


# ── Internal helpers (mirror Module II pattern) ────────────────────────────────

def _ensure_log_dir() -> None:
    """Create the logs/module_3 directory if it does not exist."""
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
    handler._pdm_module3 = True  # tag so tests can identify our handlers
    return handler


def _build_console_handler(
    level: int,
    fmt: logging.Formatter,
) -> logging.StreamHandler:
    """Return a configured StreamHandler writing to stdout."""
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(fmt)
    handler._pdm_module3 = True
    return handler


# ── Public logging API ──────────────────────────────────────────────────────────

def setup_module3_logging(console_level: int = logging.DEBUG) -> logging.Logger:
    """
    Configure the ``module_3`` root logger once and return it.

    Calling this function a second time is safe — handlers are not added
    twice because of the early-return guard.

    Parameters
    ----------
    console_level : int
        Minimum level emitted to the console (default DEBUG).

    Returns
    -------
    logging.Logger
        The configured ``module_3`` root logger.
    """
    _ensure_log_dir()

    logger = logging.getLogger(MODULE_3_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    logger.propagate = False

    fmt = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    logger.addHandler(_build_console_handler(console_level, fmt))
    logger.addHandler(_build_file_handler("module_3.log", logging.DEBUG, fmt))
    logger.addHandler(_build_file_handler("execution.log", logging.INFO, fmt))
    logger.addHandler(_build_file_handler("error.log", logging.ERROR, fmt))

    logger.info("Module III logging initialised — log dir: %s", LOG_DIR)
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger of ``module_3``.

    Use this in every Module III sub-module::

        from src.utils.common import get_logger
        logger = get_logger(__name__)

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        Child logger whose full name starts with ``module_3.``.
    """
    short_name = name.split("src.")[-1] if "src." in name else name

    if not logging.getLogger(MODULE_3_LOGGER_NAME).handlers:
        setup_module3_logging()

    if short_name == MODULE_3_LOGGER_NAME or short_name.startswith(MODULE_3_LOGGER_NAME + "."):
        return logging.getLogger(short_name)

    return logging.getLogger(f"{MODULE_3_LOGGER_NAME}.{short_name}")


def log_exception(
    exc: BaseException,
    context: str = "",
    extra_details: dict[str, Any] | None = None,
) -> None:
    """
    Log an exception with full traceback at ERROR level using the Module III logger.

    Parameters
    ----------
    exc : BaseException
        The exception to log.
    context : str
        Optional human-readable context string.
    extra_details : dict | None
        Optional additional metadata.
    """
    logger = get_logger("utils.common")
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


# ── Data I/O helpers ────────────────────────────────────────────────────────────

def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """
    Save a DataFrame to CSV, creating parent directories if needed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str or Path
        Destination CSV path.
    index : bool
        Whether to write the DataFrame index (default False).

    Returns
    -------
    Path
        Resolved path of the saved file.

    Raises
    ------
    ProjectException
        If saving fails.
    """
    resolved = Path(path).resolve()
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(resolved, index=index)
        logger = get_logger("utils.common")
        logger.info("Saved DataFrame (%s) to %s", df.shape, resolved)
        return resolved
    except Exception as exc:
        log_exception(exc, context="save_dataframe", extra_details={"path": str(resolved)})
        raise ProjectException(
            f"Failed to save DataFrame to {resolved}",
            cause=exc,
            details={"path": str(resolved), "shape": str(df.shape)},
        ) from exc


def load_dataframe(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """
    Load a CSV file into a DataFrame.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    **kwargs
        Additional arguments forwarded to ``pd.read_csv``.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundCustomException
        If the file does not exist.
    ProjectException
        If loading fails.
    """
    resolved = validate_file_path(path)
    try:
        df = pd.read_csv(resolved, **kwargs)
        logger = get_logger("utils.common")
        logger.info("Loaded DataFrame (%s) from %s", df.shape, resolved)
        return df
    except FileNotFoundCustomException:
        raise
    except Exception as exc:
        log_exception(exc, context="load_dataframe", extra_details={"path": str(resolved)})
        raise ProjectException(
            f"Failed to load DataFrame from {resolved}",
            cause=exc,
            details={"path": str(resolved)},
        ) from exc
