"""Data sub-package — dataset loading, feature engineering, and data ingestion.

Module III:  ``dataset_loader`` — raw data loading and modelling dataset building.
Module IV:   ``data_ingestion``  — ingestion, validation, and train-test splitting.
"""

from src.data.dataset_loader import (
    load_raw_data,
    get_dataset_info,
    build_modeling_dataset,
    separate_features_target,
    encode_categorical,
    DATA_RAW_DIR,
    REQUIRED_FILES,
)
from src.data.data_ingestion import (
    DataIngestion,
    DEFAULT_DATASET_PATH,
    DEFAULT_TARGET_COL,
)

__all__ = [
    # Module III
    "load_raw_data",
    "get_dataset_info",
    "build_modeling_dataset",
    "separate_features_target",
    "encode_categorical",
    "DATA_RAW_DIR",
    "REQUIRED_FILES",
    # Module IV
    "DataIngestion",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_TARGET_COL",
]
