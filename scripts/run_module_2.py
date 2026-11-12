#!/usr/bin/env python
"""
run_module_2.py
---------------
Main executable for Module II — Logging, Exception Handling & Git Essentials.

Runs five controlled demonstrations:

    Test 1 — Logging levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    Test 2 — File handling (existing file + nonexistent file)
    Test 3 — Custom exceptions (ProjectException, DataIngestionException,
             ValidationException)
    Test 4 — Try-Except structures (success, invalid input, missing file,
             safe recovery)
    Test 5 — Final execution flow (start → run all → completion → exit code)

IMPORTANT: These are controlled demonstrations. The program must not crash
intentionally — every exception is caught, logged, and recovered from.

Usage:
    python scripts/run_module_2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.module_2.logger.logging_config import setup_module2_logging, get_logger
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
    read_file_safely,
    validate_file_path,
    validate_input_data,
    log_exception,
    handle_file_error,
)

# ── Initialise logging ─────────────────────────────────────────────────────────
setup_module2_logging(console_level=10)  # DEBUG to console for demo visibility
logger = get_logger(__name__)


# ── Test 1: Logging levels ─────────────────────────────────────────────────────

def test_logging_levels() -> None:
    """Generate one message at each logging level."""
    logger.info("=== Test 1: Logging Levels ===")
    logger.debug("DEBUG message — detailed diagnostic information.")
    logger.info("INFO message — normal execution information.")
    logger.warning("WARNING message — unexpected but recoverable situation.")
    logger.error("ERROR message — an operation has failed.")
    logger.critical("CRITICAL message — a serious failure has occurred.")
    logger.info("Test 1 complete.")


# ── Test 2: File handling ─────────────────────────────────────────────────────

def test_file_handling() -> None:
    """Read an existing file, then attempt to read a nonexistent one."""
    logger.info("=== Test 2: File Handling ===")

    # Use the project README as the existing test file.
    existing_file = PROJECT_ROOT / "README.md"

    try:
        if file_exists(existing_file):
            content = read_file_safely(existing_file)
            logger.info(
                "Successfully read existing file '%s' (%d bytes).",
                existing_file.name,
                len(content),
            )
        else:
            logger.warning("Expected file not found: %s", existing_file)
    except Exception as exc:
        log_exception(exc, context="test_file_handling (existing file)")

    # Attempt to read a nonexistent file — must NOT crash the program.
    missing_file = PROJECT_ROOT / "data" / "raw" / "does_not_exist.csv"
    try:
        logger.info("Attempting to read nonexistent file: %s", missing_file)
        read_file_safely(missing_file)
    except FileNotFoundCustomException as exc:
        logger.warning(
            "Caught expected FileNotFoundCustomException for missing file. "
            "Program continues."
        )
        log_exception(exc, context="test_file_handling (nonexistent file)")
    except Exception as exc:
        log_exception(exc, context="test_file_handling (unexpected)")

    logger.info("Test 2 complete.")


# ── Test 3: Custom exceptions ──────────────────────────────────────────────────

def test_custom_exceptions() -> None:
    """Raise, catch, and log each custom exception type."""
    logger.info("=== Test 3: Custom Exceptions ===")

    # ProjectException
    try:
        raise ProjectException(
            "Demonstration of ProjectException.",
            details={"component": "module_2", "demo": True},
        )
    except ProjectException as exc:
        log_exception(exc, context="test_custom_exceptions/ProjectException")

    # DataIngestionException
    try:
        try:
            _ = int("not_a_number")  # trigger a built-in error
        except Exception as inner:
            raise DataIngestionException(
                "Failed to ingest sample telemetry record.",
                cause=inner,
                details={"record_id": "demo-001", "field": "voltage"},
            ) from inner
    except DataIngestionException as exc:
        log_exception(exc, context="test_custom_exceptions/DataIngestionException")

    # ValidationException
    try:
        validate_input_data(data="", expected_type=str, field_name="demo_field")
    except ValidationException as exc:
        log_exception(exc, context="test_custom_exceptions/ValidationException")

    # ConfigurationException (raised then caught, never crashes)
    try:
        raise ConfigurationException(
            "Missing required config key 'model.threshold'.",
            details={"key": "model.threshold", "config_file": "config.yml"},
        )
    except ConfigurationException as exc:
        log_exception(exc, context="test_custom_exceptions/ConfigurationException")

    logger.info("Test 3 complete.")


# ── Test 4: Try-Except structures ──────────────────────────────────────────────

def test_try_except_structures() -> None:
    """Demonstrate successful execution, invalid input, missing file, recovery."""
    logger.info("=== Test 4: Try-Except Structures ===")

    # 4a — Successful execution
    try:
        result = 10 + 5
        logger.info("4a successful execution: 10 + 5 = %d", result)
    except Exception as exc:
        log_exception(exc, context="test_try_except/4a")

    # 4b — Invalid input
    try:
        value = "abc"
        number = int(value)
        logger.info("4b parsed number: %d", number)
    except ValueError as exc:
        logger.warning("4b caught invalid input — cannot convert '%s' to int.", value)
        log_exception(exc, context="test_try_except/4b")

    # 4c — Missing file handled gracefully
    try:
        validate_file_path(PROJECT_ROOT / "nonexistent_demo_file.txt")
    except FileNotFoundCustomException as exc:
        logger.warning("4c missing file handled gracefully — continuing.")
        log_exception(exc, context="test_try_except/4c")
    except Exception as exc:
        log_exception(exc, context="test_try_except/4c unexpected")

    # 4d — Safe error recovery using handle_file_error
    try:
        path = PROJECT_ROOT / "another_missing_file.txt"
        Path(path).read_text()
    except FileNotFoundError as exc:
        logger.info("4d recovering from FileNotFoundError via handle_file_error...")
        try:
            handle_file_error(path, exc)
        except FileNotFoundCustomException as rec_exc:
            logger.info("4d recovered — program continues after handling.")
            log_exception(rec_exc, context="test_try_except/4d recovery")

    logger.info("Test 4 complete.")


# ── Test 5: Final execution flow ──────────────────────────────────────────────

def run_all_demonstrations() -> bool:
    """Run all tests in order. Returns True if all completed without fatal error."""
    tests = [
        test_logging_levels,
        test_file_handling,
        test_custom_exceptions,
        test_try_except_structures,
    ]
    for test_func in tests:
        try:
            test_func()
        except Exception as exc:
            # A test should not raise (all are designed to catch internally),
            # but if one does we log and continue.
            log_exception(exc, context=f"run_all_demonstrations/{test_func.__name__}")
    return True


def main() -> int:
    """Entry point: log start, run demonstrations, log completion, return exit code."""
    logger.info("=" * 60)
    logger.info("MODULE II — Execution starting")
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Python: %s", sys.version.split()[0])
    logger.info("=" * 60)

    exit_code = 0
    try:
        success = run_all_demonstrations()
        if success:
            logger.info("All demonstrations completed successfully.")
            exit_code = 0
        else:
            logger.error("One or more demonstrations reported failure.")
            exit_code = 1
    except Exception as exc:
        logger.critical("Fatal error during Module II execution.", exc_info=True)
        log_exception(exc, context="main")
        exit_code = 2
    finally:
        logger.info("=" * 60)
        logger.info("MODULE II — Execution complete (exit_code=%d)", exit_code)
        logger.info("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
