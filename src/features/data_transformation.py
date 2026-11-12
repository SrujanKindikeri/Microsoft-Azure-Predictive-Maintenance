"""
data_transformation.py
-----------------------
Scikit-learn Pipeline and ColumnTransformer-based data transformation
for Module IV.

This module builds a reusable ``DataTransformation`` class that:

1.  Automatically identifies numerical and categorical columns from the
    training data's dtypes.
2.  Constructs a **numerical pipeline** (``SimpleImputer(median)`` +
    ``StandardScaler``).
3.  Constructs a **categorical pipeline** (``SimpleImputer(most_frequent)``
    + ``OneHotEncoder(handle_unknown="ignore")``).
4.  Combines them with a ``ColumnTransformer``.
5.  **Fits only on the training data** and transforms both train and test
    — preventing data leakage.
6.  Persists the fitted preprocessor (``preprocessor.pkl``), the
    transformed arrays (``.npy``), the target vectors, and a
    ``feature_metadata.json`` to ``artifacts/module_4/``.

The saved preprocessor can be loaded by Module V / VI to apply the
exact same transformation to new data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.module4_logging import get_logger, log_exception
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    ValidationException,
)

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts" / "module_4"


class DataTransformation:
    """
    Build, fit, and persist a ColumnTransformer-based preprocessor.

    Parameters
    ----------
    numerical_strategy : str
        ``SimpleImputer`` strategy for numerical columns (default ``"median"``).
    categorical_strategy : str
        ``SimpleImputer`` strategy for categorical columns
        (default ``"most_frequent"``).
    scale_numerical : bool
        Whether to apply ``StandardScaler`` to numerical columns (default True).
    """

    def __init__(
        self,
        numerical_strategy: str = "median",
        categorical_strategy: str = "most_frequent",
        scale_numerical: bool = True,
    ) -> None:
        self.numerical_strategy = numerical_strategy
        self.categorical_strategy = categorical_strategy
        self.scale_numerical = scale_numerical

        # Populated during ``fit`` / ``build_preprocessor``.
        self.numerical_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.preprocessor: ColumnTransformer | None = None
        self.transformed_feature_names: list[str] = []

    # ── Step 1: Identify column types ───────────────────────────────────────────

    def identify_column_types(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        """
        Automatically classify columns into numerical and categorical
        based on their pandas dtype.

        Parameters
        ----------
        X : pd.DataFrame

        Returns
        -------
        tuple[list[str], list[str]]
            ``(numerical_cols, categorical_cols)``
        """
        numerical_cols = list(X.select_dtypes(include=["number"]).columns)
        categorical_cols = list(X.select_dtypes(exclude=["number"]).columns)

        # Exclude any constant all-NaN columns from numerical (edge case).
        numerical_cols = [
            c for c in numerical_cols
            if not X[c].isnull().all()
        ]

        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols

        logger.info(
            "Column types identified — numerical: %d (%s), categorical: %d (%s)",
            len(numerical_cols),
            numerical_cols,
            len(categorical_cols),
            categorical_cols,
        )
        return numerical_cols, categorical_cols

    # ── Step 2: Build the numerical pipeline ──────────────────────────────────────

    def build_numerical_pipeline(self) -> Pipeline:
        """
        Build the numerical preprocessing pipeline.

        Steps:
        1. ``SimpleImputer(strategy="median")`` — fill missing values.
        2. ``StandardScaler()`` — standardise to zero mean / unit variance.

        Returns
        -------
        Pipeline
        """
        steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=self.numerical_strategy)),
        ]
        if self.scale_numerical:
            steps.append(("scaler", StandardScaler()))

        pipeline = Pipeline(steps)
        logger.info(
            "Numerical pipeline built — steps: %s (imputer_strategy=%s, scale=%s)",
            [name for name, _ in steps],
            self.numerical_strategy,
            self.scale_numerical,
        )
        return pipeline

    # ── Step 3: Build the categorical pipeline ────────────────────────────────────

    def build_categorical_pipeline(self) -> Pipeline:
        """
        Build the categorical preprocessing pipeline.

        Steps:
        1. ``SimpleImputer(strategy="most_frequent")`` — fill missing values.
        2. ``OneHotEncoder(handle_unknown="ignore")`` — encode categories;
           ``handle_unknown="ignore"`` prevents errors on unseen categories
           at prediction time.

        Returns
        -------
        Pipeline
        """
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=self.categorical_strategy)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        logger.info(
            "Categorical pipeline built — steps: imputer(%s), onehot(handle_unknown=ignore)",
            self.categorical_strategy,
        )
        return pipeline

    # ── Step 4: Build the ColumnTransformer ───────────────────────────────────────

    def build_preprocessor(
        self,
        numerical_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
    ) -> ColumnTransformer:
        """
        Combine the numerical and categorical pipelines into a ColumnTransformer.

        Supports datasets that are **numerical-only** or **categorical-only**
        by omitting the corresponding pipeline.

        Parameters
        ----------
        numerical_cols : list[str] | None
            Override for self.numerical_cols.
        categorical_cols : list[str] | None
            Override for self.categorical_cols.

        Returns
        -------
        ColumnTransformer
        """
        if numerical_cols is not None:
            self.numerical_cols = numerical_cols
        if categorical_cols is not None:
            self.categorical_cols = categorical_cols

        transformers: list[tuple[str, Any, list[str]]] = []

        if self.numerical_cols:
            transformers.append(
                ("num", self.build_numerical_pipeline(), self.numerical_cols),
            )

        if self.categorical_cols:
            transformers.append(
                ("cat", self.build_categorical_pipeline(), self.categorical_cols),
            )

        if not transformers:
            raise ValidationException(
                "No numerical or categorical columns found — "
                "cannot build a preprocessor.",
                details={
                    "numerical_cols": self.numerical_cols,
                    "categorical_cols": self.categorical_cols,
                },
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        n_num = len(self.numerical_cols)
        n_cat = len(self.categorical_cols)
        logger.info(
            "ColumnTransformer built — numerical: %d cols, categorical: %d cols",
            n_num,
            n_cat,
        )
        self.preprocessor = preprocessor
        return preprocessor

    # ── Step 5: Fit ──────────────────────────────────────────────────────────────

    def fit(self, X_train: pd.DataFrame) -> "DataTransformation":
        """
        Fit the preprocessor **on the training data only**.

        Parameters
        ----------
        X_train : pd.DataFrame

        Returns
        -------
        DataTransformation
            self (for method chaining).
        """
        if self.preprocessor is None:
            self.build_preprocessor()

        logger.info("Fitting preprocessor on training data (shape: %s)…", X_train.shape)
        self.preprocessor.fit(X_train)
        logger.info("Preprocessor fitted successfully.")

        # Extract transformed feature names.
        self._extract_feature_names()
        return self

    def _extract_feature_names(self) -> None:
        """Extract the output feature names from the fitted ColumnTransformer."""
        try:
            self.transformed_feature_names = list(self.preprocessor.get_feature_names_out())
        except Exception:
            # Older scikit-learn may not support get_feature_names_out for
            # all transformers — build manually.
            names: list[str] = []
            for name, _, cols in self.preprocessor.transformers_:
                if name == "num":
                    names.extend(cols)
                elif name == "cat":
                    ohe = self.preprocessor.named_transformers_["cat"].named_steps.get("onehot")
                    if ohe is not None and hasattr(ohe, "categories_"):
                        for col, cats in zip(cols, ohe.categories_):
                            names.extend([f"cat__{col}_{c}" for c in cats])
                    else:
                        names.extend(cols)
            self.transformed_feature_names = names
        logger.info("Transformed feature names: %d columns.", len(self.transformed_feature_names))

    # ── Step 6: Transform ─────────────────────────────────────────────────────────

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using the **already-fitted** preprocessor.

        Parameters
        ----------
        X : pd.DataFrame

        Returns
        -------
        np.ndarray
            Transformed feature matrix.

        Raises
        ------
        ProjectException
            If the preprocessor has not been fitted or the transform fails.
        """
        if self.preprocessor is None:
            raise ProjectException(
                "Preprocessor has not been built — call build_preprocessor() first.",
            )

        logger.info("Transforming data (shape: %s)…", X.shape)
        try:
            transformed = self.preprocessor.transform(X)
        except Exception as exc:
            # Catches sklearn's NotFittedError and any other transform failures.
            log_exception(exc, context="DataTransformation.transform")
            raise ProjectException(
                "Transform failed — ensure the preprocessor is fitted "
                "and the input columns match.",
                cause=exc,
                details={"input_shape": str(X.shape)},
            ) from exc
        logger.info("Transformed shape: %s", transformed.shape)
        return transformed

    def fit_transform(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit on train, then transform both train and test.

        This is the standard anti-leakage pattern: the preprocessor
        sees only the training data during ``fit``.

        Parameters
        ----------
        X_train : pd.DataFrame
        X_test : pd.DataFrame

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(X_train_transformed, X_test_transformed)``
        """
        self.fit(X_train)
        X_train_transformed = self.transform(X_train)
        X_test_transformed = self.transform(X_test)
        logger.info(
            "fit_transform complete — train: %s, test: %s",
            X_train_transformed.shape,
            X_test_transformed.shape,
        )
        return X_train_transformed, X_test_transformed

    # ── Step 7: Save artifacts ────────────────────────────────────────────────────

    def save_artifacts(
        self,
        X_train_transformed: np.ndarray,
        X_test_transformed: np.ndarray,
        y_train: pd.Series | np.ndarray,
        y_test: pd.Series | np.ndarray,
    ) -> dict[str, Path]:
        """
        Save all Module IV artifacts to ``artifacts/module_4/``.

        Files written:
        - ``preprocessor.pkl`` — fitted ColumnTransformer (joblib).
        - ``X_train_transformed.npy``
        - ``X_test_transformed.npy``
        - ``y_train.npy``
        - ``y_test.npy``
        - ``feature_metadata.json``

        Parameters
        ----------
        X_train_transformed, X_test_transformed : np.ndarray
        y_train, y_test : pd.Series | np.ndarray

        Returns
        -------
        dict[str, Path]
            Mapping logical name -> file path.
        """
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}

        # 1. Preprocessor (joblib).
        preprocessor_path = ARTIFACTS_DIR / "preprocessor.pkl"
        joblib.dump(self.preprocessor, preprocessor_path)
        logger.info("Saved preprocessor to %s", preprocessor_path)
        paths["preprocessor"] = preprocessor_path

        # 2. Transformed arrays.
        train_t_path = ARTIFACTS_DIR / "X_train_transformed.npy"
        test_t_path = ARTIFACTS_DIR / "X_test_transformed.npy"
        np.save(train_t_path, X_train_transformed)
        np.save(test_t_path, X_test_transformed)
        logger.info("Saved X_train_transformed (%s) to %s", X_train_transformed.shape, train_t_path)
        logger.info("Saved X_test_transformed (%s) to %s", X_test_transformed.shape, test_t_path)
        paths["X_train_transformed"] = train_t_path
        paths["X_test_transformed"] = test_t_path

        # 3. Target vectors.
        y_train_path = ARTIFACTS_DIR / "y_train.npy"
        y_test_path = ARTIFACTS_DIR / "y_test.npy"
        np.save(y_train_path, np.asarray(y_train))
        np.save(y_test_path, np.asarray(y_test))
        logger.info("Saved y_train (%s) to %s", np.asarray(y_train).shape, y_train_path)
        logger.info("Saved y_test (%s) to %s", np.asarray(y_test).shape, y_test_path)
        paths["y_train"] = y_train_path
        paths["y_test"] = y_test_path

        # 4. Feature metadata.
        metadata = {
            "numerical_features": self.numerical_cols,
            "categorical_features": self.categorical_cols,
            "original_feature_names": (
                self.numerical_cols + self.categorical_cols
            ),
            "transformed_feature_names": self.transformed_feature_names,
            "numerical_pipeline": {
                "imputer_strategy": self.numerical_strategy,
                "scaler": "StandardScaler" if self.scale_numerical else None,
            },
            "categorical_pipeline": {
                "imputer_strategy": self.categorical_strategy,
                "encoder": "OneHotEncoder(handle_unknown=ignore)",
            },
            "dataset_dimensions": {
                "X_train_transformed": list(X_train_transformed.shape),
                "X_test_transformed": list(X_test_transformed.shape),
                "y_train": list(np.asarray(y_train).shape),
                "y_test": list(np.asarray(y_test).shape),
            },
            "n_numerical_features": len(self.numerical_cols),
            "n_categorical_features": len(self.categorical_cols),
            "n_transformed_features": len(self.transformed_feature_names),
        }
        metadata_path = ARTIFACTS_DIR / "feature_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        logger.info("Saved feature metadata to %s", metadata_path)
        paths["feature_metadata"] = metadata_path

        return paths

    # ── Orchestrator ──────────────────────────────────────────────────────────────

    def transform_data(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        y_test: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """
        Run the full transformation pipeline.

        Steps:
        1. Identify column types.
        2. Build preprocessor (ColumnTransformer).
        3. Fit on training data only.
        4. Transform train and test.
        5. Save artifacts.

        Parameters
        ----------
        X_train, X_test : pd.DataFrame
        y_train, y_test : pd.Series | np.ndarray

        Returns
        -------
        dict[str, Any]
            Keys: ``X_train_transformed``, ``X_test_transformed``,
            ``y_train``, ``y_test``, ``numerical_cols``, ``categorical_cols``,
            ``transformed_feature_names``, ``saved_paths``.
        """
        logger.info("=" * 60)
        logger.info("MODULE IV — Data Transformation")
        logger.info("=" * 60)

        # 1. Identify column types.
        self.identify_column_types(X_train)

        # 2. Build preprocessor.
        self.build_preprocessor()

        # 3 + 4. Fit on train, transform both.
        X_train_t, X_test_t = self.fit_transform(X_train, X_test)

        # 5. Save artifacts.
        saved_paths = self.save_artifacts(
            X_train_t, X_test_t, y_train, y_test,
        )

        logger.info("Data transformation completed successfully.")
        logger.info("=" * 60)

        return {
            "X_train_transformed": X_train_t,
            "X_test_transformed": X_test_t,
            "y_train": y_train,
            "y_test": y_test,
            "numerical_cols": self.numerical_cols,
            "categorical_cols": self.categorical_cols,
            "transformed_feature_names": self.transformed_feature_names,
            "saved_paths": saved_paths,
        }


def load_preprocessor(path: str | Path | None = None) -> ColumnTransformer:
    """
    Load a saved preprocessor from disk.

    Intended for use by Module V / VI to apply the same transformation
    to new data.

    Parameters
    ----------
    path : str | Path | None
        Path to the ``preprocessor.pkl`` file.  Defaults to
        ``artifacts/module_4/preprocessor.pkl``.

    Returns
    -------
    ColumnTransformer
        The fitted preprocessor.

    Raises
    ------
    ProjectException
        If the file cannot be loaded.
    """
    if path is None:
        path = ARTIFACTS_DIR / "preprocessor.pkl"
    path = Path(path)
    if not path.exists():
        raise ProjectException(
            f"Preprocessor file not found: {path}",
            details={"path": str(path)},
        )
    try:
        preprocessor = joblib.load(path)
        logger.info("Loaded preprocessor from %s (type: %s)", path, type(preprocessor).__name__)
        return preprocessor
    except Exception as exc:
        log_exception(exc, context="load_preprocessor")
        raise ProjectException(
            f"Failed to load preprocessor from {path}",
            cause=exc,
            details={"path": str(path)},
        ) from exc
