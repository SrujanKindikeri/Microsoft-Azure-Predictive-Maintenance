"""Utils sub-package — logging, exceptions, and shared utilities.

Module II:  ``module_2.logger`` / ``module_2.utils``  — base logging & utils.
Module III: ``common``  — Module III logging (``module_3`` logger) + data I/O.
Module IV:  ``module4_logging`` — Module IV logging (``module_4`` logger).
"""

from src.utils.common import (
    setup_module3_logging,
    get_logger,
    log_exception,
    save_dataframe,
    load_dataframe,
    PROJECT_ROOT,
    LOG_DIR,
    # Re-exports from Module II
    create_directories,
    file_exists,
    validate_file_path,
    read_file_safely,
    validate_input_data,
    handle_file_error,
)
from src.utils.module4_logging import (
    setup_module4_logging,
    get_logger as get_module4_logger,
    log_exception as log_module4_exception,
    LOG_DIR as MODULE_4_LOG_DIR,
)

__all__ = [
    # Module III
    "setup_module3_logging",
    "get_logger",
    "log_exception",
    "save_dataframe",
    "load_dataframe",
    "PROJECT_ROOT",
    "LOG_DIR",
    "create_directories",
    "file_exists",
    "validate_file_path",
    "read_file_safely",
    "validate_input_data",
    "handle_file_error",
    # Module IV
    "setup_module4_logging",
    "get_module4_logger",
    "log_module4_exception",
    "MODULE_4_LOG_DIR",
]
