#!/usr/bin/env python
"""
run_module_3.py
---------------
Main executable for Module III — Experiment Tracking & Pipeline Structuring.

Pipeline steps:
    1.  Set up Module III logging.
    2.  Validate that raw datasets exist.
    3.  Load raw datasets.
    4.  Perform basic data checks (shape, missing values, duplicates).
    5.  Build the modelling dataset (feature engineering + target).
    6.  Encode categorical variables.
    7.  Separate features and target.
    8.  Run baseline experiments (4 models, train-test split, evaluation).
    9.  Save experiment results to reports/module_3/.
    10. Log completion.

Usage:
    python scripts/run_module_3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.common import (
    setup_module3_logging,
    get_logger,
    log_exception,
    save_dataframe,
)
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    FileNotFoundCustomException,
    ValidationException,
)
from src.data.dataset_loader import (
    load_raw_data,
    get_dataset_info,
    build_modeling_dataset,
    separate_features_target,
    encode_categorical,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
)
from src.features.exploratory_analysis import (
    missing_value_analysis,
    duplicate_analysis,
    target_distribution,
)
from src.models.baseline_models import run_baseline_experiments

# ── Initialise logging ─────────────────────────────────────────────────────────
setup_module3_logging(console_level=20)  # INFO to console
logger = get_logger(__name__)


# ── Step 1: Validate dataset directory ──────────────────────────────────────────

def validate_dataset_directory() -> bool:
    """Check that the raw data directory exists and contains CSV files."""
    logger.info("=== Step 1: Validate dataset directory ===")
    if not DATA_RAW_DIR.is_dir():
        logger.error("Raw data directory not found: %s", DATA_RAW_DIR)
        return False

    csv_files = list(DATA_RAW_DIR.glob("*.csv"))
    if not csv_files:
        logger.error("No CSV files found in %s", DATA_RAW_DIR)
        return False

    logger.info("Found %d CSV files in %s:", len(csv_files), DATA_RAW_DIR)
    for f in sorted(csv_files):
        logger.info("  - %s", f.name)
    return True


# ── Step 2: Load and inspect datasets ────────────────────────────────────────────

def load_and_inspect_data() -> dict:
    """Load raw datasets and log basic inspection info."""
    logger.info("=== Step 2: Load and inspect datasets ===")

    dataframes = load_raw_data()
    info = get_dataset_info(dataframes)

    for key, meta in info.items():
        shape = meta["shape"]
        missing = meta["missing_values"]
        dups = meta["duplicates"]
        n_missing = sum(missing.values())
        logger.info(
            "%-12s — shape: %s, missing values: %d, duplicates: %d",
            key,
            shape,
            n_missing,
            dups,
        )

    return dataframes


# ── Step 3: Build modelling dataset ──────────────────────────────────────────────

def build_dataset(dataframes: dict):
    """Build the modelling dataset and save to data/processed/."""
    logger.info("=== Step 3: Build modelling dataset ===")

    modeling_df = build_modeling_dataset(dataframes, window_hours=24)
    logger.info("Modelling dataset shape: %s", modeling_df.shape)
    logger.info("Columns: %s", list(modeling_df.columns))

    # Quick EDA on the modelling dataset.
    missing = missing_value_analysis(modeling_df)
    n_missing_cols = int((missing["missing_count"] > 0).sum())
    logger.info("Missing values: %d columns have missing values.", n_missing_cols)

    dups = duplicate_analysis(modeling_df)
    logger.info("Duplicate rows: %d", dups["duplicate_count"])

    target_dist = target_distribution(modeling_df["target"])
    logger.info("Target distribution:\n%s", target_dist.to_string(index=False))

    # Save to data/processed/.
    processed_path = DATA_PROCESSED_DIR / "modeling_dataset.csv"
    save_dataframe(modeling_df, processed_path)
    logger.info("Saved modelling dataset to %s", processed_path)

    return modeling_df


# ── Step 4: Preprocess and run experiments ──────────────────────────────────────

def run_experiments(modeling_df):
    """Encode categoricals, split features/target, and run baseline experiments."""
    logger.info("=== Step 4: Preprocess and run experiments ===")

    # One-hot encode the model column.
    encoded = encode_categorical(modeling_df, columns=["model"])

    # Separate features and target.
    X, y = separate_features_target(
        encoded,
        target_col="target",
        id_cols=["machineID"],
        datetime_col="datetime",
    )
    logger.info("Features shape: %s, Target shape: %s", X.shape, y.shape)
    logger.info("Feature columns: %s", list(X.columns))

    # Run baseline experiments.
    # Use the full dataset (may take a few minutes for tree models on 800k+ rows).
    outcome = run_baseline_experiments(
        X=X,
        y=y,
        dataset_name="PdM_modelling_dataset",
        random_state=42,
        test_size=0.2,
        save_results=True,
    )

    logger.info("Best baseline model: %s", outcome["best_model"])
    logger.info("Comparison table:\n%s", outcome["comparison"].to_string(index=False))

    return outcome


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    """Entry point: orchestrate all Module III steps."""
    logger.info("=" * 60)
    logger.info("MODULE III — Experiment Tracking & Pipeline Structuring")
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Python: %s", sys.version.split()[0])
    logger.info("=" * 60)

    exit_code = 0

    try:
        # Step 1.
        if not validate_dataset_directory():
            logger.error("Dataset validation failed — aborting.")
            return 1

        # Step 2.
        dataframes = load_and_inspect_data()

        # Step 3.
        modeling_df = build_dataset(dataframes)

        # Step 4.
        run_experiments(modeling_df)

        logger.info("Module III execution completed successfully.")

    except FileNotFoundCustomException as exc:
        logger.critical("Required file not found — cannot proceed.")
        log_exception(exc, context="main/FileNotFound")
        exit_code = 1

    except ValidationException as exc:
        logger.critical("Data validation error — cannot proceed.")
        log_exception(exc, context="main/Validation")
        exit_code = 1

    except ProjectException as exc:
        logger.critical("Project error during Module III execution.")
        log_exception(exc, context="main/ProjectException")
        exit_code = 1

    except Exception as exc:
        logger.critical("Unexpected error during Module III execution.")
        log_exception(exc, context="main/Unexpected")
        exit_code = 2

    finally:
        logger.info("=" * 60)
        logger.info("MODULE III — Execution complete (exit_code=%d)", exit_code)
        logger.info("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
