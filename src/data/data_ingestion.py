"""
data_ingestion.py
-----------------
Data ingestion, validation, and train-test splitting for Module IV.

This module reads the **modelling dataset** produced by Module III
(``data/processed/modeling_dataset.csv``), validates its structure,
separates features from the target, and performs a stratified
train-test split — all using the Module II custom-exception hierarchy
and the Module IV logger.

The class is designed to be **reusable**:  it accepts a file path so it
can work with any CSV, but defaults to the project's modelling dataset.

Key design decisions
~~~~~~~~~~~~~~~~~~~~~
- **Stratification** is always used because the PdM target is heavily
  imbalanced (~2 % positive).  Stratifying preserves the class ratio
  in both splits and avoids the test set accidentally containing zero
  positives.
- **No data leakage**:  the split is performed *before* any transformation
  is applied (Module IV transformations live in
  ``src/features/data_transformation.py``).
- **Id / datetime columns** are excluded from the feature matrix ``X``
  (``machineID`` and ``datetime``) just as Module III does.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.module4_logging import get_logger, log_exception
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    DataIngestionException,
    FileNotFoundCustomException,
    ValidationException,
)

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
DATA_INTERIM_DIR: Path = PROJECT_ROOT / "data" / "interim"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts" / "module_4"

# Default modelling dataset path (produced by Module III).
DEFAULT_DATASET_PATH: Path = DATA_PROCESSED_DIR / "modeling_dataset.csv"

# Columns that are identifiers or timestamps — never used as model features.
DEFAULT_ID_COLS: list[str] = ["machineID"]
DEFAULT_DATETIME_COL: str = "datetime"

# The target column identified during Module III experimentation.
DEFAULT_TARGET_COL: str = "target"


class DataIngestion:
    """
    Load, validate, split, and persist the modelling dataset.

    Parameters
    ----------
    dataset_path : str | Path | None
        Path to the CSV file.  Defaults to
        ``data/processed/modeling_dataset.csv`` (the Module III output).
    target_col : str
        Name of the target column (default ``"target"``).
    id_cols : list[str]
        Identifier columns to exclude from ``X`` (default ``["machineID"]``).
    datetime_col : str
        Datetime column to exclude from ``X`` (default ``"datetime"``).
    test_size : float
        Fraction reserved for the test set (default 0.2).
    random_state : int
        Reproducibility seed (default 42).
    stratify : bool
        Whether to stratify the split on the target (default ``True``).
    """

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        target_col: str = DEFAULT_TARGET_COL,
        id_cols: list[str] | None = None,
        datetime_col: str = DEFAULT_DATETIME_COL,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
    ) -> None:
        self.dataset_path: Path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
        self.target_col: str = target_col
        self.id_cols: list[str] = id_cols if id_cols is not None else list(DEFAULT_ID_COLS)
        self.datetime_col: str = datetime_col
        self.test_size: float = test_size
        self.random_state: int = random_state
        self.stratify: bool = stratify

        # Populated after ``ingest()`` runs.
        self.df: pd.DataFrame | None = None
        self.X: pd.DataFrame | None = None
        self.y: pd.Series | None = None
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

    # ── Step 1: Load ────────────────────────────────────────────────────────────

    def load_data(self) -> pd.DataFrame:
        """
        Read the CSV file into a DataFrame.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        FileNotFoundCustomException
            If the file does not exist.
        DataIngestionException
            If the file cannot be parsed.
        """
        logger.info("Loading dataset from: %s", self.dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundCustomException(
                f"Dataset file not found: {self.dataset_path}",
                details={"path": str(self.dataset_path)},
            )

        try:
            df = pd.read_csv(self.dataset_path)
            logger.info("Dataset loaded — shape: %s, columns: %d", df.shape, len(df.columns))
            return df
        except Exception as exc:
            log_exception(exc, context="DataIngestion.load_data")
            raise DataIngestionException(
                f"Failed to read CSV: {self.dataset_path}",
                cause=exc,
                details={"path": str(self.dataset_path)},
            ) from exc

    # ── Step 2: Validate ─────────────────────────────────────────────────────────

    def validate_dataset(self, df: pd.DataFrame) -> None:
        """
        Validate that the DataFrame is non-empty and has the target column.

        Parameters
        ----------
        df : pd.DataFrame

        Raises
        ------
        ValidationException
            If the DataFrame is empty or the target column is missing.
        """
        if df is None or df.empty:
            raise ValidationException(
                "Dataset is empty — cannot proceed with ingestion.",
                details={"shape": str(df.shape) if df is not None else "None"},
            )

        if self.target_col not in df.columns:
            raise ValidationException(
                f"Target column '{self.target_col}' not found in dataset.",
                details={
                    "target_col": self.target_col,
                    "available_columns": list(df.columns),
                },
            )

        # Log basic structure.
        logger.info(
            "Dataset validated — rows: %d, cols: %d, target present: '%s'",
            len(df),
            len(df.columns),
            self.target_col,
        )

        # Report missing values (informational, not a hard failure).
        missing = df.isnull().sum()
        n_cols_with_missing = int((missing > 0).sum())
        if n_cols_with_missing > 0:
            logger.warning(
                "Missing values detected in %d columns: %s",
                n_cols_with_missing,
                missing[missing > 0].to_dict(),
            )
        else:
            logger.info("No missing values detected in the dataset.")

    # ── Step 3: Separate features and target ────────────────────────────────────

    def separate_features_target(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Split the DataFrame into feature matrix ``X`` and target vector ``y``.

        The target, identifier, and datetime columns are excluded from ``X``.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            ``(X, y)``

        Raises
        ------
        ValidationException
            If the target column is not present.
        """
        if self.target_col not in df.columns:
            raise ValidationException(
                f"Target column '{self.target_col}' not found.",
                details={"columns": list(df.columns)},
            )

        drop_cols = {self.target_col, self.datetime_col}
        drop_cols.update(self.id_cols)

        feature_cols = [c for c in df.columns if c not in drop_cols]
        X = df[feature_cols].copy()
        y = df[self.target_col].copy()

        logger.info(
            "Separated features (%d cols) and target — X: %s, y: %s",
            len(feature_cols),
            X.shape,
            y.shape,
        )
        return X, y

    # ── Step 4: Train-test split ─────────────────────────────────────────────────

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform a (stratified) train-test split.

        Parameters
        ----------
        X : pd.DataFrame
        y : pd.Series

        Returns
        -------
        tuple
            ``(X_train, X_test, y_train, y_test)``

        Raises
        ------
        ValidationException
            If ``X`` and ``y`` have mismatched lengths.
        """
        if len(X) != len(y):
            raise ValidationException(
                "X and y must have the same number of rows.",
                details={"X_rows": len(X), "y_rows": len(y)},
            )

        stratify_y = y if self.stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_y,
        )

        logger.info(
            "Train-test split — train: X=%s y=%s, test: X=%s y=%s "
            "(test_size=%.2f, random_state=%d, stratified=%s)",
            X_train.shape,
            y_train.shape,
            X_test.shape,
            y_test.shape,
            self.test_size,
            self.random_state,
            self.stratify,
        )

        # Log class distribution in each split (critical for imbalanced data).
        for name, y_split in [("train", y_train), ("test", y_test)]:
            dist = y_split.value_counts(normalize=True).to_dict()
            logger.info("Target distribution in %s: %s", name, dist)

        return X_train, X_test, y_train, y_test

    # ── Step 5: Save splits ───────────────────────────────────────────────────────

    def save_splits(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> dict[str, Path]:
        """
        Save train/test CSV files to ``data/interim/`` and metadata to artifacts.

        Parameters
        ----------
        X_train, X_test : pd.DataFrame
        y_train, y_test : pd.Series

        Returns
        -------
        dict[str, Path]
            Mapping of logical name -> saved file path.
        """
        DATA_INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        # Reconstruct full DataFrames for convenience.
        train_df = X_train.copy()
        train_df[self.target_col] = y_train.values
        test_df = X_test.copy()
        test_df[self.target_col] = y_test.values

        train_path = DATA_INTERIM_DIR / "train.csv"
        test_path = DATA_INTERIM_DIR / "test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        logger.info("Saved train.csv (%s) to %s", train_df.shape, train_path)
        logger.info("Saved test.csv (%s) to %s", test_df.shape, test_path)

        # Save split metadata.
        metadata = {
            "dataset_path": str(self.dataset_path),
            "target_col": self.target_col,
            "id_cols": self.id_cols,
            "datetime_col": self.datetime_col,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "stratify": self.stratify,
            "train_shape": list(train_df.shape),
            "test_shape": list(test_df.shape),
            "train_target_distribution": y_train.value_counts().to_dict(),
            "test_target_distribution": y_test.value_counts().to_dict(),
            "feature_columns": list(X_train.columns),
        }
        metadata_path = ARTIFACTS_DIR / "split_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        logger.info("Saved split metadata to %s", metadata_path)

        return {
            "train": train_path,
            "test": test_path,
            "metadata": metadata_path,
        }

    # ── Orchestrator ──────────────────────────────────────────────────────────────

    def ingest(self) -> dict[str, Any]:
        """
        Run the full ingestion pipeline: load → validate → split → save.

        Returns
        -------
        dict[str, Any]
            Keys: ``X_train``, ``X_test``, ``y_train``, ``y_test``,
            ``feature_columns``, ``target_col``, ``saved_paths``.
        """
        logger.info("=" * 60)
        logger.info("MODULE IV — Data Ingestion")
        logger.info("=" * 60)

        # 1. Load
        self.df = self.load_data()

        # 2. Validate
        self.validate_dataset(self.df)

        # 3. Separate features and target
        self.X, self.y = self.separate_features_target(self.df)

        # 4. Split
        self.X_train, self.X_test, self.y_train, self.y_test = self.split_data(self.X, self.y)

        # 5. Save
        saved_paths = self.save_splits(
            self.X_train, self.X_test, self.y_train, self.y_test,
        )

        logger.info("Data ingestion completed successfully.")
        logger.info("=" * 60)

        return {
            "X_train": self.X_train,
            "X_test": self.X_test,
            "y_train": self.y_train,
            "y_test": self.y_test,
            "feature_columns": list(self.X.columns),
            "target_col": self.target_col,
            "saved_paths": saved_paths,
        }
