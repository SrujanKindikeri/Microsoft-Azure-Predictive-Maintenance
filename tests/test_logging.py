"""
test_logging.py
---------------
Tests for the Module II logging configuration.

Covers:
- Logger initialization
- Correct log file creation
- Logging levels
- Error log filtering (ERROR + CRITICAL only in error.log)
- Duplicate handler prevention
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from src.module_2.logger.logging_config import (
    setup_module2_logging,
    get_logger,
    MODULE_2_LOGGER_NAME,
    LOG_DIR,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def configured_logger():
    """Return a configured module_2 logger once for the whole module."""
    logger = setup_module2_logging(console_level=logging.DEBUG)
    yield logger


# ── Logger initialization ──────────────────────────────────────────────────────

class TestLoggerInitialization:
    def test_setup_returns_logger(self, configured_logger):
        assert isinstance(configured_logger, logging.Logger)

    def test_logger_name_is_module_2(self, configured_logger):
        assert configured_logger.name == MODULE_2_LOGGER_NAME

    def test_logger_level_is_debug(self, configured_logger):
        # Root logger level is the lowest so handlers can filter further.
        assert configured_logger.level == logging.DEBUG

    def test_get_logger_returns_child(self):
        child = get_logger("tests.test_logging")
        assert child.name == f"{MODULE_2_LOGGER_NAME}.tests.test_logging"

    def test_propagate_is_false(self, configured_logger):
        # Prevents duplicate output if a root handler exists elsewhere.
        assert configured_logger.propagate is False


# ── Log file creation ──────────────────────────────────────────────────────────

class TestLogFileCreation:
    def test_log_dir_exists(self):
        assert LOG_DIR.exists(), f"Log directory missing: {LOG_DIR}"

    def test_module_2_log_created(self, configured_logger, tmp_path):
        # Write a message and confirm the file exists.
        child = get_logger("test_log_file_creation")
        child.info("trigger file creation")
        log_file = LOG_DIR / "module_2.log"
        assert log_file.exists(), f"Expected log file missing: {log_file}"

    def test_execution_log_created(self, configured_logger):
        log_file = LOG_DIR / "execution.log"
        assert log_file.exists(), f"Expected log file missing: {log_file}"

    def test_error_log_created(self, configured_logger):
        # Need an error-level message to guarantee the file has content.
        child = get_logger("test_error_log_creation")
        child.error("trigger error.log creation")
        log_file = LOG_DIR / "error.log"
        assert log_file.exists(), f"Expected log file missing: {log_file}"


# ── Logging levels ─────────────────────────────────────────────────────────────

class TestLoggingLevels:
    def test_all_levels_written_to_module_2_log(self, configured_logger):
        child = get_logger("test_levels")
        marker = "LEVEL_TEST_MARKER_XYZ"
        child.debug(f"{marker} debug")
        child.info(f"{marker} info")
        child.warning(f"{marker} warning")
        child.error(f"{marker} error")
        child.critical(f"{marker} critical")

        log_file = LOG_DIR / "module_2.log"
        content = log_file.read_text(encoding="utf-8")
        for level in ["debug", "info", "warning", "error", "critical"]:
            assert f"{marker} {level}" in content.lower() or f"{marker} {level}" in content

    def test_execution_log_excludes_debug(self, configured_logger):
        child = get_logger("test_exec_filter")
        marker = "EXEC_FILTER_DEBUG_XYZ"
        child.debug(f"{marker} should-not-appear")

        log_file = LOG_DIR / "execution.log"
        content = log_file.read_text(encoding="utf-8")
        assert marker not in content, "DEBUG messages must not appear in execution.log"

    def test_execution_log_includes_info_and_above(self, configured_logger):
        child = get_logger("test_exec_include")
        marker = "EXEC_INCLUDE_XYZ"
        child.info(f"{marker} info")
        child.warning(f"{marker} warning")
        child.error(f"{marker} error")

        log_file = LOG_DIR / "execution.log"
        content = log_file.read_text(encoding="utf-8")
        assert f"{marker} info" in content
        assert f"{marker} warning" in content
        assert f"{marker} error" in content


# ── Error log filtering ────────────────────────────────────────────────────────

class TestErrorLogFiltering:
    def test_error_log_excludes_info_and_warning(self, configured_logger):
        child = get_logger("test_errlog_filter")
        marker = "ERRLOG_FILTER_XYZ"
        child.info(f"{marker} info")
        child.warning(f"{marker} warning")
        child.error(f"{marker} error")
        child.critical(f"{marker} critical")

        log_file = LOG_DIR / "error.log"
        content = log_file.read_text(encoding="utf-8")
        assert f"{marker} info" not in content
        assert f"{marker} warning" not in content
        assert f"{marker} error" in content
        assert f"{marker} critical" in content

    def test_error_log_includes_error_and_critical(self, configured_logger):
        child = get_logger("test_errlog_include")
        marker = "ERRLOG_INCLUDE_XYZ"
        child.error(f"{marker} error")
        child.critical(f"{marker} critical")

        log_file = LOG_DIR / "error.log"
        content = log_file.read_text(encoding="utf-8")
        assert f"{marker} error" in content
        assert f"{marker} critical" in content


# ── Duplicate handler prevention ───────────────────────────────────────────────

class TestDuplicateHandlerPrevention:
    def test_setup_called_twice_does_not_duplicate_handlers(self):
        logger1 = setup_module2_logging()
        count1 = len(logger1.handlers)
        logger2 = setup_module2_logging()
        count2 = len(logger2.handlers)
        assert logger1 is logger2, "setup should return the same logger object"
        assert count1 == count2, "Handler count must not change on repeated setup"

    def test_no_duplicate_handler_types(self):
        """Verify exactly 3 file + 1 console handler were added by us.

        pytest's own logging plugin may inject StreamHandlers into the
        logger; we filter by the ``_pdm_module2`` tag to count only our
        handlers.
        """
        logger = setup_module2_logging()
        our_handlers = [h for h in logger.handlers if getattr(h, "_pdm_module2", False)]
        our_file = sum(1 for h in our_handlers if isinstance(h, logging.FileHandler))
        our_stream = sum(
            1 for h in our_handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        )
        # Expect exactly 3 file handlers + 1 stream handler from our config.
        assert our_file == 3, f"Expected 3 of our FileHandlers, got {our_file}"
        assert our_stream == 1, f"Expected 1 of our StreamHandlers, got {our_stream}"


# ── Log format ─────────────────────────────────────────────────────────────────

class TestLogFormat:
    def test_log_line_has_timestamp_and_level(self, configured_logger):
        child = get_logger("test_format")
        marker = "FORMAT_CHECK_XYZ"
        child.info(f"{marker} message")

        log_file = LOG_DIR / "module_2.log"
        content = log_file.read_text(encoding="utf-8")
        lines = [l for l in content.splitlines() if marker in l]
        assert lines, f"Marker {marker} not found in log"
        last = lines[-1]
        # Format: YYYY-MM-DD HH:MM:SS | LEVEL    | name | message
        assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", last), "Timestamp missing"
        assert "INFO" in last, "Level missing"
        assert "module_2" in last, "Logger name missing"
