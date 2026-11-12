"""
custom_exception.py
-------------------
Project-specific exception hierarchy for Module II.

All exceptions inherit from ProjectException so callers can catch
the entire family with a single `except ProjectException` clause,
or target individual sub-classes for fine-grained handling.

Each class:
  - Accepts a human-readable message.
  - Optionally wraps an original exception (cause) so the full
    traceback chain is preserved via the `__cause__` mechanism.
  - Exposes a `details` dict for structured metadata (file paths,
    config keys, bad values, etc.) that can be logged as JSON.
"""

from __future__ import annotations

import traceback
from typing import Any


# ── Base ───────────────────────────────────────────────────────────────────────

class ProjectException(Exception):
    """
    Root exception for the Microsoft Azure Predictive Maintenance project.

    Parameters
    ----------
    message : str
        Human-readable description of what went wrong.
    cause : BaseException | None
        The original exception that triggered this one.  When supplied,
        it is attached via ``raise ... from cause`` semantics and its
        traceback is included in ``traceback_str``.
    details : dict | None
        Arbitrary key/value metadata (file path, config key, etc.).
    """

    def __init__(
        self,
        message: str,
        cause: BaseException | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message: str = message
        self.cause: BaseException | None = cause
        self.details: dict[str, Any] = details or {}
        self.traceback_str: str = self._build_traceback(cause)

        # Build the full string representation shown by str(exc)
        full_msg = self._build_full_message()
        super().__init__(full_msg)

        # Link the cause so Python prints the "... the above exception ..."
        # chain automatically.
        if cause is not None:
            self.__cause__ = cause

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _build_traceback(cause: BaseException | None) -> str:
        if cause is None:
            return ""
        lines = traceback.format_exception(type(cause), cause, cause.__traceback__)
        return "".join(lines).strip()

    def _build_full_message(self) -> str:
        parts = [f"[{self.__class__.__name__}] {self.message}"]
        if self.details:
            parts.append(f"Details: {self.details}")
        if self.traceback_str:
            parts.append(f"Caused by:\n{self.traceback_str}")
        return "\n".join(parts)

    # ── Dunder ─────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"{self.__class__.__name__}("
            f"message={self.message!r}, "
            f"details={self.details!r})"
        )


# ── Sub-classes ────────────────────────────────────────────────────────────────

class DataIngestionException(ProjectException):
    """
    Raised when data cannot be loaded or parsed correctly.

    Typical triggers:
    - CSV / Parquet / Excel file is malformed.
    - Required columns are missing after load.
    - Data types cannot be coerced to expected schema.

    Example
    -------
    >>> try:
    ...     df = pd.read_csv("broken.csv")
    ... except Exception as exc:
    ...     raise DataIngestionException(
    ...         "Failed to read telemetry CSV",
    ...         cause=exc,
    ...         details={"file": "broken.csv"},
    ...     ) from exc
    """


class FileNotFoundCustomException(ProjectException):
    """
    Raised when an expected file or directory does not exist.

    Wraps the standard ``FileNotFoundError`` with project context so
    the caller can distinguish a missing *required* project asset from
    a legitimately optional file.

    Example
    -------
    >>> if not Path(path).exists():
    ...     raise FileNotFoundCustomException(
    ...         f"Dataset file not found: {path}",
    ...         details={"path": path, "expected_dir": "data/raw"},
    ...     )
    """


class ConfigurationException(ProjectException):
    """
    Raised when project configuration is invalid or incomplete.

    Typical triggers:
    - A required environment variable is absent.
    - A config value is outside an allowed range.
    - Incompatible settings are combined.

    Example
    -------
    >>> if config.get("threshold") is None:
    ...     raise ConfigurationException(
    ...         "Missing required config key 'threshold'",
    ...         details={"key": "threshold", "config_file": "config.yml"},
    ...     )
    """


class ValidationException(ProjectException):
    """
    Raised when input data or parameters fail validation checks.

    Typical triggers:
    - A required column is absent from a DataFrame.
    - A numeric value is outside an acceptable range.
    - A parameter type does not match what the function expects.
    - An empty dataset is passed to a function that requires rows.

    Example
    -------
    >>> if df.empty:
    ...     raise ValidationException(
    ...         "Input DataFrame must not be empty",
    ...         details={"shape": str(df.shape), "columns": list(df.columns)},
    ...     )
    """
