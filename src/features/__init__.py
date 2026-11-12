"""Features sub-package — EDA and data transformation.

Module III:  ``exploratory_analysis`` — EDA utilities.
Module IV:   ``data_transformation``  — Pipeline and ColumnTransformer-based
              preprocessing (numerical + categorical pipelines).
"""

from src.features.exploratory_analysis import (
    get_column_types,
    missing_value_analysis,
    duplicate_analysis,
    numerical_summary,
    categorical_summary,
    correlation_matrix,
    outlier_analysis,
    target_distribution,
)
from src.features.data_transformation import (
    DataTransformation,
    load_preprocessor,
)

__all__ = [
    # Module III
    "get_column_types",
    "missing_value_analysis",
    "duplicate_analysis",
    "numerical_summary",
    "categorical_summary",
    "correlation_matrix",
    "outlier_analysis",
    "target_distribution",
    # Module IV
    "DataTransformation",
    "load_preprocessor",
]
