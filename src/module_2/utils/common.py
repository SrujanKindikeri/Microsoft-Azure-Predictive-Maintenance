"""
common.py
---------
Reusable utility functions for Module II.

All functions use structured try-except-finally blocks, log outcomes
via the module_2 logger hierarchy, and raise project-specific
exceptions rather than letting raw built-in errors propagate.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from src.module_2.exceptions.custom_exception import (
    FileNotFoundCustomException,
    ValidationException,
    ProjectException,
)
from src.module_2.logger.logging_config import get_logger

logger = get_logger(__name__)


# ── Directory helpers ──────────────────────────────────────────────────────────

def create_directories(paths: list[str | Path], verbose: bool = True) -> None:
    """
    Create one or more directories (and any missing parents) safely.

    Parameters
    ----------
    paths : list of str or Path
        Directory paths to create.
    verbose : bool
        Log an INFO message for each directory created (default True).

    Raises
    ------
    ProjectException
        If directory creation fails for any path.
    """
    for raw_path in paths:
        path = Path(raw_path)
        try:
            path.mkdir(parents=True, exist_ok=True)
            if verbose:
                logger.info("Directory ready: %s", path)
        except OSError as exc:
            logger.error("Failed to create directory '%s': %s", path, exc)
            raise ProjectException(
                f"Cannot create directory: {path}",
                cause=exc,
                details={"path": str(path)},
            ) from exc


# ── File-existence helpers ─────────────────────────────────────────────────────

def file_exists(path: str | Path) -> bool:
    """
    Return True if *path* exists and is a regular file.

    Does **not** raise; callers decide what to do with the boolean.
    Logs a DEBUG message either way.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    bool
    """
    result = Path(path).is_file()
    if result:
        logger.debug("File exists: %s", path)
    else:
        logger.debug("File not found: %s", path)
    return result


# ── Path validation ────────────────────────────────────────────────────────────

def validate_file_path(path: str | Path) -> Path:
    """
    Validate that *path* points to an existing, regular file.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    Path
        The resolved Path object.

    Raises
    ------
    ValidationException
        If *path* is None, empty, or not a string/Path.
    FileNotFoundCustomException
        If the resolved path does not exist or is not a regular file.
    """
    try:
        if path is None or str(path).strip() == "":
            raise ValidationException(
                "File path must not be None or empty.",
                details={"received": repr(path)},
            )

        resolved = Path(path).resolve()

        if not resolved.exists():
            raise FileNotFoundCustomException(
                f"Path does not exist: {resolved}",
                details={"path": str(resolved)},
            )

        if not resolved.is_file():
            raise FileNotFoundCustomException(
                f"Path exists but is not a regular file: {resolved}",
                details={"path": str(resolved)},
            )

        logger.debug("Path validated: %s", resolved)
        return resolved

    except (ValidationException, FileNotFoundCustomException):
        raise
    except Exception as exc:
        raise ProjectException(
            f"Unexpected error while validating path: {path}",
            cause=exc,
            details={"path": str(path)},
        ) from exc


# ── File reading ───────────────────────────────────────────────────────────────

def read_file_safely(path: str | Path, encoding: str = "utf-8") -> str:
    """
    Read a text file and return its contents as a string.

    Parameters
    ----------
    path : str or Path
        Path to the file.
    encoding : str
        File encoding (default 'utf-8').

    Returns
    -------
    str
        Full file contents.

    Raises
    ------
    FileNotFoundCustomException
        If the file does not exist.
    ProjectException
        If any other I/O or OS error occurs.
    """
    content: str = ""
    resolved: Path | None = None
    try:
        resolved = validate_file_path(path)
        logger.info("Reading file: %s", resolved)
        content = resolved.read_text(encoding=encoding)
        logger.info("Successfully read %d bytes from '%s'", len(content), resolved)
        return content

    except FileNotFoundCustomException:
        logger.error("File not found — cannot read: %s", path)
        raise

    except ValidationException:
        logger.error("Invalid path supplied to read_file_safely: %s", repr(path))
        raise

    except OSError as exc:
        logger.error("OS error reading file '%s': %s", path, exc)
        raise ProjectException(
            f"OS error while reading file: {path}",
            cause=exc,
            details={"path": str(path), "encoding": encoding},
        ) from exc

    finally:
        # Log cleanup note; no resources to release for plain file reads.
        if resolved is not None:
            logger.debug("read_file_safely completed for: %s", resolved)


# ── Input-data validation ──────────────────────────────────────────────────────

def validate_input_data(data: Any, expected_type: type, field_name: str = "input") -> None:
    """
    Assert that *data* is an instance of *expected_type* and not empty.

    Parameters
    ----------
    data : Any
        Value to validate.
    expected_type : type
        The Python type the value must be an instance of.
    field_name : str
        Descriptive name used in error messages.

    Raises
    ------
    ValidationException
        If the type check fails or the value is considered empty.
    """
    try:
        if not isinstance(data, expected_type):
            raise ValidationException(
                f"Field '{field_name}' must be of type {expected_type.__name__}, "
                f"got {type(data).__name__}.",
                details={
                    "field": field_name,
                    "expected_type": expected_type.__name__,
                    "actual_type": type(data).__name__,
                },
            )

        # "Emptiness" check for common containers and strings
        if hasattr(data, "__len__") and len(data) == 0:
            raise ValidationException(
                f"Field '{field_name}' must not be empty.",
                details={"field": field_name, "value": repr(data)},
            )

        logger.debug(
            "Validation passed — field '%s' is %s.", field_name, expected_type.__name__
        )

    except ValidationException:
        raise
    except Exception as exc:
        raise ProjectException(
            f"Unexpected error during validation of '{field_name}'",
            cause=exc,
        ) from exc


# ── Exception logging ──────────────────────────────────────────────────────────

def log_exception(
    exc: BaseException,
    context: str = "",
    extra_details: dict[str, Any] | None = None,
) -> None:
    """
    Log an exception with full traceback at ERROR level.

    Parameters
    ----------
    exc : BaseException
        The exception to log.
    context : str
        Optional human-readable context string (e.g. function name).
    extra_details : dict | None
        Optional additional metadata to include in the log message.
    """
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


# ── File error handling helper ─────────────────────────────────────────────────

def handle_file_error(path: str | Path, exc: Exception) -> None:
    """
    Centralised handler for file-related errors.

    Logs the error with context and re-raises a typed project exception
    so the caller always receives a ``ProjectException`` subclass.

    Parameters
    ----------
    path : str or Path
        The file path that triggered the error.
    exc : Exception
        The original exception.

    Raises
    ------
    FileNotFoundCustomException
        If *exc* is a ``FileNotFoundError``.
    ProjectException
        For all other file-related exceptions.
    """
    if isinstance(exc, FileNotFoundError):
        logger.error("Required file missing: %s", path)
        raise FileNotFoundCustomException(
            f"Required file not found: {path}",
            cause=exc,
            details={"path": str(path)},
        ) from exc

    logger.error("File error for '%s': %s", path, exc)
    raise ProjectException(
        f"File operation failed: {path}",
        cause=exc,
        details={"path": str(path), "error_type": type(exc).__name__},
    ) from exc
