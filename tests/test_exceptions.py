"""
test_exceptions.py
-------------------
Tests for the Module II custom exception hierarchy.

Covers:
- Each exception class can be instantiated and raised.
- Inheritance: sub-classes inherit from ProjectException.
- Original exception is preserved as the cause.
- Error messages are informative.
- Traceback string is populated when a cause is supplied.
- Exceptions are not swallowed (propagate when uncaught).
"""

from __future__ import annotations

import pytest

from src.module_2.exceptions.custom_exception import (
    ProjectException,
    DataIngestionException,
    FileNotFoundCustomException,
    ConfigurationException,
    ValidationException,
)


# ── Instantiation ──────────────────────────────────────────────────────────────

class TestExceptionInstantiation:
    def test_project_exception_basic(self):
        exc = ProjectException("Something went wrong")
        assert "Something went wrong" in str(exc)
        assert exc.message == "Something went wrong"

    def test_data_ingestion_exception(self):
        exc = DataIngestionException("Bad CSV")
        assert "Bad CSV" in str(exc)
        assert isinstance(exc, ProjectException)

    def test_file_not_found_custom_exception(self):
        exc = FileNotFoundCustomException("Missing file", details={"path": "/x"})
        assert "Missing file" in str(exc)
        assert exc.details["path"] == "/x"
        assert isinstance(exc, ProjectException)

    def test_configuration_exception(self):
        exc = ConfigurationException("Bad config")
        assert "Bad config" in str(exc)
        assert isinstance(exc, ProjectException)

    def test_validation_exception(self):
        exc = ValidationException("Invalid data")
        assert "Invalid data" in str(exc)
        assert isinstance(exc, ProjectException)


# ── Inheritance ────────────────────────────────────────────────────────────────

class TestExceptionInheritance:
    @pytest.mark.parametrize("exc_cls", [
        DataIngestionException,
        FileNotFoundCustomException,
        ConfigurationException,
        ValidationException,
    ])
    def test_subclass_of_project_exception(self, exc_cls):
        assert issubclass(exc_cls, ProjectException)

    @pytest.mark.parametrize("exc_cls", [
        ProjectException,
        DataIngestionException,
        FileNotFoundCustomException,
        ConfigurationException,
        ValidationException,
    ])
    def test_subclass_of_exception(self, exc_cls):
        assert issubclass(exc_cls, Exception)


# ── Cause preservation ─────────────────────────────────────────────────────────

class TestCausePreservation:
    def test_cause_is_preserved(self):
        original = ValueError("original error")
        exc = ProjectException("wrapper", cause=original)
        assert exc.cause is original
        assert exc.__cause__ is original

    def test_traceback_str_populated_when_cause_supplied(self):
        try:
            raise ValueError("inner")
        except ValueError as inner:
            exc = ProjectException("outer", cause=inner)
            assert exc.traceback_str != ""
            assert "ValueError" in exc.traceback_str or "inner" in exc.traceback_str

    def test_traceback_str_empty_without_cause(self):
        exc = ProjectException("no cause")
        assert exc.traceback_str == ""


# ── Details ────────────────────────────────────────────────────────────────────

class TestExceptionDetails:
    def test_details_default_empty_dict(self):
        exc = ProjectException("msg")
        assert exc.details == {}

    def test_details_stored(self):
        details = {"file": "a.csv", "row": 42}
        exc = ProjectException("msg", details=details)
        assert exc.details == details
        assert "file" in exc.details

    def test_details_appear_in_string_repr(self):
        exc = ProjectException("msg", details={"key": "value"})
        s = str(exc)
        assert "Details" in s or "value" in s


# ── Raising and catching ───────────────────────────────────────────────────────

class TestRaisingAndCatching:
    def test_catch_project_exception_family(self):
        """A single except ProjectException clause catches all sub-classes."""
        with pytest.raises(ProjectException):
            raise DataIngestionException("data error")

    def test_raise_from_cause_pattern(self):
        with pytest.raises(DataIngestionException) as exc_info:
            try:
                int("not_a_number")
            except ValueError as inner:
                raise DataIngestionException("parse failed", cause=inner) from inner
        assert isinstance(exc_info.value.cause, ValueError)

    def test_validation_exception_not_swallowed(self):
        """Exception must propagate if uncaught."""
        with pytest.raises(ValidationException):
            raise ValidationException("bad input")


# ── Class name in message ──────────────────────────────────────────────────────

class TestExceptionMessage:
    def test_class_name_in_message(self):
        exc = DataIngestionException("test message")
        assert "DataIngestionException" in str(exc)
