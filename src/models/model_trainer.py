"""
model_trainer.py
----------------
High-level orchestrator for Module V: Model Training & Hyperparameter Tuning.

Connects Module IV's chronological ``DataIngestion`` and ``DataTransformation``
to Module V's ``PurgedChronologicalSplit``, ``GridSearchCV`` tuning,
evaluation, best-model selection, artifact serialization, and verification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.data_ingestion import DataIngestion, DEFAULT_DATASET_PATH
from src.module_2.exceptions.custom_exception import ValidationException
from src.module_5.model_evaluation import (
    build_comparison_dataframe,
    evaluate_all_pipelines,
    save_evaluation_artifacts,
)
from src.module_5.model_selection import (
    MODULE_5_ARTIFACTS_DIR,
    save_best_model_artifacts,
    select_best_model,
    verify_saved_model,
)
from src.module_5.model_training import (
    build_module5_preprocessor,
    get_default_param_grids,
    get_full_param_grids,
    train_baseline_pipelines,
    tune_models_with_grid_search,
)
from src.utils.module5_logging import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """
    End-to-end Module V training, tuning, evaluation, and selection pipeline.
    """

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        target_col: str = "target",
        id_cols: list[str] | None = None,
        datetime_col: str = "datetime",
        test_size: float = 0.2,
        gap_hours: int = 24,
        cv_folds: int = 3,
        scoring: str = "f1",
        param_grids: dict[str, dict[str, list[Any]]] | None = None,
        use_full_grid: bool = False,
        n_jobs: int = -1,
        random_state: int = 42,
        artifacts_dir: str | Path | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
        self.target_col = target_col
        self.id_cols = id_cols if id_cols is not None else ["machineID"]
        self.datetime_col = datetime_col
        self.test_size = test_size
        self.gap_hours = gap_hours
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.use_full_grid = use_full_grid
        self.param_grids = (
            param_grids
            if param_grids is not None
            else (get_full_param_grids() if use_full_grid else get_default_param_grids())
        )
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else MODULE_5_ARTIFACTS_DIR

    def run(self) -> dict[str, Any]:
        """Execute the full Module V workflow."""
        logger.info("=" * 60)
        logger.info("MODULE V — Model Training & Hyperparameter Tuning")
        logger.info("=" * 60)

        # 1. Load and validate prepared dataset using Module IV DataIngestion.
        ingestion = DataIngestion(
            dataset_path=self.dataset_path,
            target_col=self.target_col,
            id_cols=self.id_cols,
            datetime_col=self.datetime_col,
            test_size=self.test_size,
            random_state=self.random_state,
            split_strategy="chronological",
            gap_hours=self.gap_hours,
        )
        df = ingestion.load_data()
        ingestion.validate_dataset(df)

        if self.datetime_col not in df.columns:
            raise ValidationException(
                f"Dataset must contain timestamp column '{self.datetime_col}' for chronological splitting.",
                details={"columns": list(df.columns)},
            )

        # 2. Separate features and target while keeping timestamps aside.
        timestamps = pd.to_datetime(df[self.datetime_col], errors="coerce")
        X, y = ingestion.separate_features_target(df)

        for excluded in [self.target_col, self.datetime_col, *self.id_cols]:
            if excluded in X.columns:
                raise ValidationException(
                    f"Non-feature column '{excluded}' leaked into X.",
                    details={"columns": list(X.columns)},
                )

        # 3. Chronological split with purge gap (final X_test untouched during tuning).
        X_train, X_test, y_train, y_test = ingestion.split_data(X, y, timestamps=timestamps)
        if list(X_train.columns) != list(X_test.columns):
            raise ValidationException("Train and test feature columns do not match.")

        timestamps_train = timestamps.loc[X_train.index].reset_index(drop=True)
        timestamps_test = timestamps.loc[X_test.index].reset_index(drop=True)
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

        # 4. Build Module IV preprocessor schema from X_train only.
        preprocessor, data_transformation = build_module5_preprocessor(X_train)

        # 5. Train baseline pipelines for baseline vs. tuned comparison.
        logger.info(">>> Training baseline pipelines (untuned)…")
        baseline_models = train_baseline_pipelines(
            X_train=X_train,
            y_train=y_train,
            preprocessor=preprocessor,
            random_state=self.random_state,
        )
        baseline_results = evaluate_all_pipelines(
            models=baseline_models,
            X_test=X_test,
            y_test=y_test,
            stage="baseline",
        )

        # 6. Hyperparameter tuning using GridSearchCV + PurgedChronologicalSplit.
        logger.info(">>> Running GridSearchCV with PurgedChronologicalSplit…")
        tuning_outcome = tune_models_with_grid_search(
            X_train=X_train,
            y_train=y_train,
            timestamps_train=timestamps_train,
            preprocessor=preprocessor,
            param_grids=self.param_grids,
            cv_folds=self.cv_folds,
            gap_hours=self.gap_hours,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

        # 7. Evaluate tuned pipelines on the untouched chronological test set.
        logger.info(">>> Evaluating tuned pipelines on untouched test set…")
        tuned_results = evaluate_all_pipelines(
            models=tuning_outcome["tuned_models"],
            X_test=X_test,
            y_test=y_test,
            stage="tuned",
            cv_scores=tuning_outcome["cv_scores"],
        )

        comparison_df = build_comparison_dataframe(
            baseline_results=baseline_results,
            tuned_results=tuned_results,
        )
        logger.info("Model comparison table:\n%s", comparison_df.to_string(index=False))

        # 8. Select best model.
        selection_result = select_best_model(
            tuned_results=tuned_results,
            tuned_models=tuning_outcome["tuned_models"],
            cv_scores=tuning_outcome["cv_scores"],
        )

        # 9. Save evaluation & model artifacts.
        eval_paths = save_evaluation_artifacts(
            comparison_df=comparison_df,
            tuning_results_df=tuning_outcome["tuning_results_df"],
            tuned_results=tuned_results,
            baseline_results=baseline_results,
            results_dir=self.artifacts_dir / "results",
        )

        validation_info = {
            "split_strategy": "chronological",
            "test_size": self.test_size,
            "gap_hours": self.gap_hours,
            "cv_strategy": "PurgedChronologicalSplit",
            "cv_folds": self.cv_folds,
            "scoring": self.scoring,
            "target_col": self.target_col,
            "excluded_columns": [self.target_col, self.datetime_col, *self.id_cols],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_date_range": [str(timestamps_train.min()), str(timestamps_train.max())],
            "test_date_range": [str(timestamps_test.min()), str(timestamps_test.max())],
            **ingestion.split_metadata_extra,
            "cv_fold_summaries": tuning_outcome["fold_summaries"],
        }

        artifact_paths = save_best_model_artifacts(
            selection_result=selection_result,
            tuned_models=tuning_outcome["tuned_models"],
            best_params=tuning_outcome["best_params"],
            cv_scores=tuning_outcome["cv_scores"],
            data_transformation=data_transformation,
            validation_info=validation_info,
            artifacts_dir=self.artifacts_dir,
        )

        # 10. Independent load & prediction verification.
        sample_rows = min(25, len(X_test))
        verification = verify_saved_model(
            model_path=artifact_paths["best_model"],
            sample_X=X_test.iloc[:sample_rows],
            expected_columns=list(X_train.columns),
        )

        logger.info("Module V completed successfully — Best model: %s", selection_result["best_model_name"])
        logger.info("=" * 60)

        return {
            "baseline_results": baseline_results,
            "tuned_results": tuned_results,
            "comparison_df": comparison_df,
            "tuning_outcome": tuning_outcome,
            "selection_result": selection_result,
            "validation_info": validation_info,
            "eval_paths": eval_paths,
            "artifact_paths": artifact_paths,
            "verification": verification,
        }
