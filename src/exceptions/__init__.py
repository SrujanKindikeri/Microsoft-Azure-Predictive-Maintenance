"""Exceptions sub-package — re-exports Module II custom exceptions for convenience.

Module III reuses the Module II exception hierarchy rather than defining
a new one.  Import from here or from ``src.module_2.exceptions`` directly.
"""

from src.module_2.exceptions.custom_exception import (
    ProjectException,
    DataIngestionException,
    FileNotFoundCustomException,
    ConfigurationException,
    ValidationException,
)

__all__ = [
    "ProjectException",
    "DataIngestionException",
    "FileNotFoundCustomException",
    "ConfigurationException",
    "ValidationException",
]
