"""
model_training.py
-----------------
Module V model training, chronological purged cross-validation, sklearn
Pipeline construction, and GridSearchCV hyperparameter tuning.

Key guarantees:
- Reuses Module IV's ``DataTransformation`` preprocessor builder so there is
  never a second conflicting preprocessing implementation.
- Wraps preprocessing + classifier inside an ``sklearn.pipeline.Pipeline`` so
  imputation, scaling, and one-hot encoding are fit strictly inside each CV
  training fold (zero validation-fold preprocessing leakage).
- Uses ``PurgedChronologicalSplit`` operating on unique sorted timestamps with
  an explicit purge gap (default 24 hours) rather than shuffled K-fold or raw
  row-index ``TimeSeriesSplit`` (which splits machines sharing a timestamp
  across folds and ignores the 24-hour label overlap window).
"""

from __future__ import annotations

import time
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import BaseCrossValidator, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features.data_transformation import DataTransformation
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    ValidationException,
)
from src.utils.module5_logging import get_logger, log_exception

logger = get_logger(__name__)

SUPPORTED_SCORING_METRICS: tuple[str, ...] = (
    "f1",
    "average_precision",
    "recall",
    "precision",
    "roc_auc",
)


class PurgedChronologicalSplit(BaseCrossValidator):
    """
    Expanding-window chronological cross-validator with a temporal purge gap.

    Unlike standard ``TimeSeriesSplit``, which slices by row index and can split
    multiple machines sharing the same timestamp across train and validation
    folds, this splitter partitions **unique sorted timestamps** into
    contiguous chronological blocks and removes ``gap_hours`` before each
    validation block's start timestamp so training label windows
    ``[t, t + gap_hours]`` never overlap the validation fold.

    Parameters
    ----------
    timestamps : pd.Series | np.ndarray | list
        Timestamps aligned with the rows of ``X`` passed to ``split()``.
    n_splits : int
        Number of expanding chronological validation folds (default 3).
    gap_hours : int
        Purge buffer in hours before each validation fold start (default 24).
    """

    def __init__(
        self,
        timestamps: pd.Series | np.ndarray | list[Any],
        n_splits: int = 3,
        gap_hours: int = 24,
    ) -> None:
        if n_splits < 2:
            raise ValidationException(
                f"n_splits must be at least 2, got {n_splits}.",
                details={"n_splits": n_splits},
            )
        if gap_hours < 0:
            raise ValidationException(
                f"gap_hours must be non-negative, got {gap_hours}.",
                details={"gap_hours": gap_hours},
            )

        ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), errors="coerce")
        if ts.empty or ts.isna().any():
            raise ValidationException(
                "timestamps must be non-empty and free of NaT/invalid values.",
                details={"length": len(ts), "invalid_count": int(ts.isna().sum())},
            )

        self.timestamps: pd.Series = ts
        self.n_splits: int = n_splits
        self.gap_hours: int = gap_hours

    def get_n_splits(
        self,
        X: Any = None,
        y: Any = None,
        groups: Any = None,
    ) -> int:
        """Return the number of splitting iterations."""
        return self.n_splits

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Any = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate purged chronological ``(train_idx, val_idx)`` arrays."""
        n_samples = len(X)
        if n_samples != len(self.timestamps):
            raise ValidationException(
                "X length must match timestamps length in PurgedChronologicalSplit.",
                details={"X_rows": n_samples, "timestamps_rows": len(self.timestamps)},
            )

        unique_ts = np.sort(self.timestamps.unique())
        if len(unique_ts) < self.n_splits + 1:
            raise ValidationException(
                "Insufficient unique timestamps for requested n_splits.",
                details={"unique_timestamps": len(unique_ts), "n_splits": self.n_splits},
            )

        blocks = np.array_split(unique_ts, self.n_splits + 1)
        ts_values = self.timestamps.to_numpy()
        y_arr = np.asarray(y) if y is not None else None

        for fold_idx in range(self.n_splits):
            val_block = blocks[fold_idx + 1]
            val_start = pd.Timestamp(val_block[0])
            val_end = pd.Timestamp(val_block[-1])

            if self.gap_hours > 0:
                train_cutoff = val_start - pd.Timedelta(hours=self.gap_hours)
                train_mask = ts_values < np.datetime64(train_cutoff)
            else:
                train_mask = ts_values < np.datetime64(val_start)

            val_mask = (ts_values >= np.datetime64(val_start)) & (
                ts_values <= np.datetime64(val_end)
            )

            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)

            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValidationException(
                    f"Fold {fold_idx} produced an empty train or validation split.",
                    details={
                        "fold": fold_idx,
                        "train_rows": int(len(train_idx)),
                        "val_rows": int(len(val_idx)),
                        "val_start": str(val_start),
                        "gap_hours": self.gap_hours,
                    },
                )

            if y_arr is not None and len(np.unique(y_arr[train_idx])) < 2:
                raise ValidationException(
                    f"Fold {fold_idx} training split contains only one target class.",
                    details={"fold": fold_idx, "classes": np.unique(y_arr[train_idx]).tolist()},
                )

            yield train_idx, val_idx

    def get_fold_summary(self, X: Any, y: Any = None) -> list[dict[str, Any]]:
        """Return descriptive metadata for every CV fold."""
        y_arr = np.asarray(y) if y is not None else None
        summaries: list[dict[str, Any]] = []
        for fold_idx, (train_idx, val_idx) in enumerate(self.split(X, y), start=1):
            train_ts = self.timestamps.iloc[train_idx]
            val_ts = self.timestamps.iloc[val_idx]
            pre_val_mask = self.timestamps < val_ts.min()
            purged_rows = int(pre_val_mask.sum() - len(train_idx))
            item: dict[str, Any] = {
                "fold": fold_idx,
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "purged_rows": purged_rows,
                "train_start": str(train_ts.min()),
                "train_end": str(train_ts.max()),
                "val_start": str(val_ts.min()),
                "val_end": str(val_ts.max()),
            }
            if y_arr is not None:
                item["train_positives"] = int(y_arr[train_idx].sum())
                item["val_positives"] = int(y_arr[val_idx].sum())
            summaries.append(item)
        return summaries


def build_module5_preprocessor(
    X_train: pd.DataFrame,
    numerical_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    scale_numerical: bool = True,
) -> tuple[ColumnTransformer, DataTransformation]:
    """
    Build an unfitted Module IV ``ColumnTransformer`` from ``X_train`` schema.

    Reuses ``DataTransformation`` directly so Module V has one unified
    preprocessing definition with Module IV.
    """
    transformer = DataTransformation(
        numerical_strategy=numerical_strategy,
        categorical_strategy=categorical_strategy,
        scale_numerical=scale_numerical,
    )
    transformer.identify_column_types(X_train)
    preprocessor = transformer.build_preprocessor()
    return preprocessor, transformer


def get_default_classifiers(
    random_state: int = 42,
    rf_n_jobs: int = -1,
) -> dict[str, Any]:
    """
    Return the four Module V baseline classifier configurations.

    Uses ``class_weight="balanced"`` on estimators that support it to counter
    the ~2% failure-class imbalance.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=10,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=100,
            max_depth=15,
            random_state=random_state,
            n_jobs=rf_n_jobs,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            random_state=random_state,
        ),
    }


def get_default_param_grids() -> dict[str, dict[str, list[Any]]]:
    """
    Return computationally calibrated hyperparameter grids for the full dataset.

    Designed for chronological purged CV across all four algorithms without
    nested thread contention or multi-hour runtime.
    """
    return {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__solver": ["lbfgs"],
            "classifier__max_iter": [1000, 2000],
        },
        "Decision Tree": {
            "classifier__max_depth": [5, 10, 15],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 4],
            "classifier__class_weight": ["balanced"],
        },
        "Random Forest": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [10, 15],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1],
            "classifier__class_weight": ["balanced"],
        },
        "Gradient Boosting": {
            "classifier__n_estimators": [50, 100],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [3],
            "classifier__subsample": [0.8],
        },
    }


def get_full_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Return expanded starting hyperparameter grids for thorough offline runs."""
    return {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__solver": ["lbfgs"],
            "classifier__max_iter": [1000, 2000],
        },
        "Decision Tree": {
            "classifier__max_depth": [5, 10, 15, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": ["balanced"],
        },
        "Random Forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [10, 15, 20, None],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__class_weight": ["balanced"],
        },
        "Gradient Boosting": {
            "classifier__n_estimators": [50, 100, 150],
            "classifier__learning_rate": [0.01, 0.05, 0.1],
            "classifier__max_depth": [2, 3, 5],
            "classifier__subsample": [0.8, 1.0],
        },
    }


def build_model_pipeline(
    preprocessor: ColumnTransformer,
    classifier: Any,
) -> Pipeline:
    """Create a fresh unfitted ``Pipeline(preprocessor, classifier)``."""
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", clone(classifier)),
        ]
    )


def train_baseline_pipelines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
    classifiers: dict[str, Any] | None = None,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """
    Fit baseline ``Pipeline(preprocessor, classifier)`` instances on ``X_train``.
    """
    if classifiers is None:
        classifiers = get_default_classifiers(random_state=random_state)

    fitted_models: dict[str, Pipeline] = {}
    for name, clf in classifiers.items():
        t0 = time.perf_counter()
        try:
            pipe = build_model_pipeline(preprocessor, clf)
            pipe.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0
            fitted_models[name] = pipe
            logger.info("Trained baseline pipeline %-20s in %.2fs.", name, elapsed)
        except Exception as exc:
            log_exception(exc, context=f"train_baseline_pipelines/{name}")
            raise ProjectException(
                f"Failed to train baseline pipeline for {name}.",
                cause=exc,
                details={"model": name},
            ) from exc

    return fitted_models


def tune_models_with_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    timestamps_train: pd.Series | np.ndarray,
    preprocessor: ColumnTransformer,
    param_grids: dict[str, dict[str, list[Any]]] | None = None,
    classifiers: dict[str, Any] | None = None,
    cv_folds: int = 3,
    gap_hours: int = 24,
    scoring: str = "f1",
    n_jobs: int = -1,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Tune all four pipelines via ``GridSearchCV`` with ``PurgedChronologicalSplit``.

    ``X_test`` is never passed here — only ``X_train`` and ``timestamps_train``
    are used for CV and final refitting of ``best_estimator_``.
    """
    if scoring not in SUPPORTED_SCORING_METRICS:
        raise ValidationException(
            f"Unsupported scoring metric '{scoring}'. Expected one of {SUPPORTED_SCORING_METRICS}.",
            details={"scoring": scoring},
        )

    if len(X_train) != len(y_train) or len(X_train) != len(timestamps_train):
        raise ValidationException(
            "X_train, y_train, and timestamps_train must have equal length.",
            details={
                "X_train": len(X_train),
                "y_train": len(y_train),
                "timestamps_train": len(timestamps_train),
            },
        )

    if classifiers is None:
        # Avoid nested thread oversubscription inside RF when GridSearchCV parallelizes folds/candidates.
        rf_jobs = 1 if n_jobs != 1 else -1
        classifiers = get_default_classifiers(random_state=random_state, rf_n_jobs=rf_jobs)

    if param_grids is None:
        param_grids = get_default_param_grids()

    cv = PurgedChronologicalSplit(
        timestamps=timestamps_train,
        n_splits=cv_folds,
        gap_hours=gap_hours,
    )
    fold_summaries = cv.get_fold_summary(X_train, y_train)
    logger.info(
        "Initialized PurgedChronologicalSplit (folds=%d, gap_hours=%d, scoring=%s)",
        cv_folds,
        gap_hours,
        scoring,
    )
    for fs in fold_summaries:
        logger.info(
            "  CV Fold %d: train=%d [%s -> %s], val=%d [%s -> %s], purged=%d",
            fs["fold"],
            fs["train_rows"],
            fs["train_start"],
            fs["train_end"],
            fs["val_rows"],
            fs["val_start"],
            fs["val_end"],
            fs["purged_rows"],
        )

    multi_scoring = {
        metric: metric
        for metric in ("f1", "average_precision", "recall", "precision", "roc_auc")
    }

    tuned_models: dict[str, Pipeline] = {}
    best_params: dict[str, dict[str, Any]] = {}
    cv_scores: dict[str, float] = {}
    tuning_records: list[dict[str, Any]] = []
    fit_times: dict[str, float] = {}

    for name, clf in classifiers.items():
        grid = param_grids.get(name)
        if not grid:
            raise ValidationException(
                f"No hyperparameter grid supplied for model '{name}'.",
                details={"model": name, "available_grids": list(param_grids.keys())},
            )

        pipeline = build_model_pipeline(preprocessor, clf)
        n_candidates = int(np.prod([len(v) for v in grid.values()]))
        logger.info(
            "Starting GridSearchCV for %-20s (%d candidates x %d folds = %d fits)…",
            name,
            n_candidates,
            cv_folds,
            n_candidates * cv_folds,
        )

        t0 = time.perf_counter()
        try:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring=multi_scoring,
                refit=scoring,
                cv=cv,
                n_jobs=n_jobs,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(X_train, y_train)
        except Exception as exc:
            log_exception(exc, context=f"tune_models_with_grid_search/{name}")
            raise ProjectException(
                f"GridSearchCV failed for {name}.",
                cause=exc,
                details={"model": name, "grid": grid},
            ) from exc

        elapsed = time.perf_counter() - t0
        fit_times[name] = round(elapsed, 3)
        tuned_models[name] = search.best_estimator_
        best_params[name] = dict(search.best_params_)
        cv_scores[name] = round(float(search.best_score_), 6)

        logger.info(
            "GridSearchCV finished for %-20s in %.2fs — best CV %s=%.6f, params=%s",
            name,
            elapsed,
            scoring,
            search.best_score_,
            search.best_params_,
        )

        cv_res = search.cv_results_
        for idx, params in enumerate(cv_res["params"]):
            row: dict[str, Any] = {
                "model_name": name,
                "rank": int(cv_res[f"rank_test_{scoring}"][idx]),
                "is_best": bool(idx == search.best_index_),
                "mean_fit_time": round(float(cv_res["mean_fit_time"][idx]), 4),
                "params": str(params),
            }
            for metric in multi_scoring:
                row[f"cv_mean_{metric}"] = round(float(cv_res[f"mean_test_{metric}"][idx]), 6)
                row[f"cv_std_{metric}"] = round(float(cv_res[f"std_test_{metric}"][idx]), 6)
            tuning_records.append(row)

    tuning_results_df = pd.DataFrame(tuning_records)
    return {
        "tuned_models": tuned_models,
        "best_params": best_params,
        "cv_scores": cv_scores,
        "tuning_results_df": tuning_results_df,
        "fold_summaries": fold_summaries,
        "fit_times": fit_times,
        "scoring": scoring,
        "cv_folds": cv_folds,
        "gap_hours": gap_hours,
    }
