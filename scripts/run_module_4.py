#!/usr/bin/env python
"""
run_module_4.py
---------------
Main executable for Module IV — Data Ingestion and Data Transformation
Using Pipeline.

Pipeline steps:
    1.  Set up Module IV logging.
    2.  Load the actual modelling dataset from data/processed/.
    3.  Validate dataset structure.
    4.  Separate input features X and target y.
    5.  Create train-test split (stratified, 20 % test, random_state=42).
    6.  Save train and test CSV files to data/interim/.
    7.  Identify numerical and categorical features automatically.
    8.  Build numerical pipeline (SimpleImputer median + StandardScaler).
    9.  Build categorical pipeline (SimpleImputer most_frequent + OneHotEncoder).
    10. Combine pipelines using ColumnTransformer.
    11. Fit on training data only.
    12. Transform training and testing data.
    13. Save transformed datasets (.npy) and preprocessor.pkl to artifacts/module_4/.
    14. Save feature metadata.
    15. Log successful completion.

Usage:
    python scripts/run_module_4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.module4_logging import setup_module4_logging, get_logger, log_exception
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    FileNotFoundCustomException,
    ValidationException,
    DataIngestionException,
)
from src.data.data_ingestion import DataIngestion
from src.features.data_transformation import DataTransformation

# ── Initialise logging ─────────────────────────────────────────────────────────
setup_module4_logging(console_level=20)  # INFO to console
logger = get_logger(__name__)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    """Entry point: orchestrate all Module IV steps."""
    logger.info("=" * 60)
    logger.info("MODULE IV — Data Ingestion and Data Transformation Using Pipeline")
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Python: %s", sys.version.split()[0])
    logger.info("=" * 60)

    exit_code = 0

    try:
        # ── Phase 1: Data Ingestion ──────────────────────────────────────────────
        logger.info(">>> Phase 1: Data Ingestion")

        ingestion = DataIngestion(
            dataset_path=PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv",
            target_col="target",
            id_cols=["machineID"],
            datetime_col="datetime",
            test_size=0.2,
            random_state=42,
            stratify=True,
        )

        ingestion_result = ingestion.ingest()

        X_train = ingestion_result["X_train"]
        X_test = ingestion_result["X_test"]
        y_train = ingestion_result["y_train"]
        y_test = ingestion_result["y_test"]
        feature_columns = ingestion_result["feature_columns"]

        logger.info("Ingestion complete — features: %d", len(feature_columns))
        logger.info("Feature columns: %s", feature_columns)

        # ── Phase 2: Data Transformation ─────────────────────────────────────────
        logger.info(">>> Phase 2: Data Transformation")

        transformer = DataTransformation(
            numerical_strategy="median",
            categorical_strategy="most_frequent",
            scale_numerical=True,
        )

        transform_result = transformer.transform_data(
            X_train, X_test, y_train, y_test,
        )

        # Log summary.
        logger.info("-" * 40)
        logger.info("Transformation Summary:")
        logger.info("  Numerical features:      %d", len(transform_result["numerical_cols"]))
        logger.info("  Categorical features:    %d", len(transform_result["categorical_cols"]))
        logger.info("  Transformed features:    %d", len(transform_result["transformed_feature_names"]))
        logger.info("  X_train_transformed:     %s", transform_result["X_train_transformed"].shape)
        logger.info("  X_test_transformed:      %s", transform_result["X_test_transformed"].shape)
        logger.info("  y_train:                 %s", transform_result["y_train"].shape)
        logger.info("  y_test:                  %s", transform_result["y_test"].shape)
        logger.info("-" * 40)

        saved_paths = transform_result["saved_paths"]
        logger.info("Saved artifacts:")
        for name, path in saved_paths.items():
            logger.info("  %s: %s", name, path)

        # ── Phase 3: Verification ─────────────────────────────────────────────────
        logger.info(">>> Phase 3: Verification")

        import joblib
        preprocessor = joblib.load(saved_paths["preprocessor"])
        logger.info("Preprocessor loaded successfully — type: %s", type(preprocessor).__name__)

        import numpy as np
        X_train_t = np.load(saved_paths["X_train_transformed"])
        X_test_t = np.load(saved_paths["X_test_transformed"])
        y_train_loaded = np.load(saved_paths["y_train"])
        y_test_loaded = np.load(saved_paths["y_test"])
        logger.info(
            "Verified — X_train_t: %s, X_test_t: %s, y_train: %s, y_test: %s",
            X_train_t.shape,
            X_test_t.shape,
            y_train_loaded.shape,
            y_test_loaded.shape,
        )

        logger.info("=" * 60)
        logger.info("MODULE IV — Execution completed successfully.")
        logger.info("=" * 60)

    except FileNotFoundCustomException as exc:
        logger.critical("Required file not found — cannot proceed.")
        log_exception(exc, context="main/FileNotFound")
        exit_code = 1

    except DataIngestionException as exc:
        logger.critical("Data ingestion error — cannot proceed.")
        log_exception(exc, context="main/DataIngestion")
        exit_code = 1

    except ValidationException as exc:
        logger.critical("Data validation error — cannot proceed.")
        log_exception(exc, context="main/Validation")
        exit_code = 1

    except ProjectException as exc:
        logger.critical("Project error during Module IV execution.")
        log_exception(exc, context="main/ProjectException")
        exit_code = 1

    except Exception as exc:
        logger.critical("Unexpected error during Module IV execution.")
        log_exception(exc, context="main/Unexpected")
        exit_code = 2

    finally:
        logger.info("=" * 60)
        logger.info("MODULE IV — Execution complete (exit_code=%d)", exit_code)
        logger.info("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
