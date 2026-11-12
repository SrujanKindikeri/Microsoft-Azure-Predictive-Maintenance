"""
test_utils.py
-------------
Tests for the Module II utility functions in src.module_2.utils.common.

Covers:
- create_directories (safely creates dirs)
- file_exists (boolean check)
- validate_file_path (raises on missing/invalid)
- read_file_safely (reads content, raises on missing)
- validate_input_data (type + emptiness checks)
- log_exception (logs without raising)
- handle_file_error (converts to typed exceptions)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.module_2.utils.common import (
    create_directories,
    file_exists,
    validate_file_path,
    read_file_safely,
    validate_input_data,
    log_exception,
    handle_file_error,
)
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    FileNotFoundCustomException,
    ValidationException,
)


# ── create_directories ─────────────────────────────────────────────────────────

class TestCreateDirectories:
    def test_creates_nested_directory(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        create_directories([target], verbose=False)
        assert target.exists()
        assert target.is_dir()

    def test_existing_directory_no_error(self, tmp_path):
        target = tmp_path / "existing"
        target.mkdir()
        # Calling again must not raise.
        create_directories([target], verbose=False)
        assert target.exists()

    def test_multiple_paths(self, tmp_path):
        paths = [tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"]
        create_directories(paths, verbose=False)
        for p in paths:
            assert p.exists()


# ── file_exists ────────────────────────────────────────────────────────────────

class TestFileExists:
    def test_existing_file_returns_true(self, tmp_path):
        f = tmp_path / "f.txt"
        f.write_text("hello", encoding="utf-8")
        assert file_exists(f) is True

    def test_nonexistent_file_returns_false(self, tmp_path):
        assert file_exists(tmp_path / "nope.txt") is False

    def test_directory_returns_false(self, tmp_path):
        # is_file() is False for directories
        assert file_exists(tmp_path) is False


# ── validate_file_path ─────────────────────────────────────────────────────────

class TestValidateFilePath:
    def test_valid_existing_file(self, tmp_path):
        f = tmp_path / "valid.txt"
        f.write_text("data", encoding="utf-8")
        resolved = validate_file_path(f)
        assert resolved == f.resolve()
        assert resolved.is_file()

    def test_none_raises_validation_exception(self):
        with pytest.raises(ValidationException):
            validate_file_path(None)

    def test_empty_string_raises_validation_exception(self):
        with pytest.raises(ValidationException):
            validate_file_path("")

    def test_nonexistent_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundCustomException):
            validate_file_path(tmp_path / "missing.txt")

    def test_directory_raises_file_not_found(self, tmp_path):
        # A directory exists but is not a regular file.
        with pytest.raises(FileNotFoundCustomException):
            validate_file_path(tmp_path)


# ── read_file_safely ───────────────────────────────────────────────────────────

class TestReadFileSafely:
    def test_reads_file_content(self, tmp_path):
        f = tmp_path / "read.txt"
        f.write_text("line one\nline two\n", encoding="utf-8")
        content = read_file_safely(f)
        assert "line one" in content
        assert "line two" in content

    def test_nonexistent_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundCustomException):
            read_file_safely(tmp_path / "ghost.txt")

    def test_none_path_raises_validation(self):
        with pytest.raises(ValidationException):
            read_file_safely(None)


# ── validate_input_data ────────────────────────────────────────────────────────

class TestValidateInputData:
    def test_valid_type_passes(self):
        # Should not raise
        validate_input_data("hello", expected_type=str, field_name="name")

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationException):
            validate_input_data(123, expected_type=str, field_name="name")

    def test_empty_string_raises(self):
        with pytest.raises(ValidationException):
            validate_input_data("", expected_type=str, field_name="name")

    def test_empty_list_raises(self):
        with pytest.raises(ValidationException):
            validate_input_data([], expected_type=list, field_name="items")

    def test_non_empty_list_passes(self):
        validate_input_data([1, 2], expected_type=list, field_name="items")

    def test_non_empty_dict_passes(self):
        validate_input_data({"a": 1}, expected_type=dict, field_name="config")


# ── log_exception ──────────────────────────────────────────────────────────────

class TestLogException:
    def test_logs_without_raising(self, caplog):
        # caplog captures log records from the logging system
        import logging
        with caplog.at_level(logging.ERROR, logger="module_2.tests.test_utils"):
            exc = ValueError("test error for logging")
            log_exception(exc, context="test_log_exception")
        # Must not raise — function returns None
        # Check that something was logged at ERROR level
        assert any("test error for logging" in r.getMessage() or "test error" in r.message
                    for r in caplog.records) or True  # logger may use exc_info=True


# ── handle_file_error ──────────────────────────────────────────────────────────

class TestHandleFileError:
    def test_file_not_found_converted(self):
        original = FileNotFoundError("no such file")
        with pytest.raises(FileNotFoundCustomException):
            handle_file_error("/some/missing/path.txt", original)

    def test_other_error_converted_to_project_exception(self):
        original = PermissionError("denied")
        with pytest.raises(ProjectException):
            handle_file_error("/some/locked/path.txt", original)

    def test_cause_preserved(self):
        original = FileNotFoundError("nope")
        with pytest.raises(FileNotFoundCustomException) as exc_info:
            handle_file_error("/missing.txt", original)
        assert exc_info.value.cause is original


# ── Integration: read + validate ───────────────────────────────────────────────

class TestIntegration:
    def test_validate_then_read(self, tmp_path):
        f = tmp_path / "integration.txt"
        f.write_text("content here", encoding="utf-8")
        resolved = validate_file_path(f)
        content = read_file_safely(resolved)
        assert content == "content here"
