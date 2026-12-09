"""
test_module_5_training.py
-------------------------
Unit and integration tests for Module V training, chronological purged CV,
pipeline construction, and GridSearchCV hyperparameter tuning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_ingestion import DataIngestion
from src.module_2.exceptions.custom_exception import ValidationException
from src.module_5.model_training import (
    PurgedChronologicalSplit,
    build_model_pipeline,
    build_module5_preprocessor,
    get_default_classifiers,
    train_baseline_pipelines,
    tune_models_with_grid_search,
)


@pytest.fixture
def synthetic_temporal_dataset(tmp_path):
    """Create an imbalanced multi-machine hourly dataset (~15% positives) on disk."""
    rng = np.random.RandomState(42)
    rows = []
    # 2 machines x 240 hours = 480 rows.
    for mid, model_name, age in [(1, "model1", 8), (2, "model2", 14)]:
        for h in range(240):
            ts = pd.Timestamp("2015-01-01 00:00:00") + pd.Timedelta(hours=h)
            # Make failure rows distinguishable and present in every fold.
            is_fail = 1 if (h % 20 in (15, 16, 17)) else 0
            volt = 195.0 + rng.randn() * 3.0 if is_fail else 170.0 + rng.randn() * 4.0
            rows.append(
                {
                    "datetime": ts,
                    "machineID": mid,
                    "volt": volt,
                    "rotate": 400.0 + rng.randn() * 15.0,
                    "pressure": 100.0 + rng.randn() * 5.0,
                    "vibration": 40.0 + rng.randn() * 3.0,
                    "error_count_24h": float(3 if is_fail else 0),
                    "days_since_maint": 10.0 + h / 24.0,
                    "age": age,
                    "model": model_name,
                    "target": is_fail,
                }
            )
    df = pd.DataFrame(rows).sort_values(["datetime", "machineID"]).reset_index(drop=True)
    csv_path = tmp_path / "synthetic_pdm.csv"
    df.to_csv(csv_path, index=False)
    return df, csv_path


class TestFeatureTargetSeparationAndSplit:
    def test_feature_target_separation_excludes_timestamps_and_ids(self, synthetic_temporal_dataset):
        _, csv_path = synthetic_temporal_dataset
        ing = DataIngestion(
            dataset_path=csv_path,
            split_strategy="chronological",
            gap_hours=24,
        )
        df = ing.load_data()
        X, y = ing.separate_features_target(df)
        assert "target" not in X.columns
        assert "datetime" not in X.columns
        assert "machineID" not in X.columns
        assert len(X) == len(y)

    def test_chronological_split_preserves_24h_purge_gap(self, synthetic_temporal_dataset):
        _, csv_path = synthetic_temporal_dataset
        ing = DataIngestion(
            dataset_path=csv_path,
            test_size=0.2,
            split_strategy="chronological",
            gap_hours=24,
        )
        df = ing.load_data()
        ts = pd.to_datetime(df["datetime"])
        X, y = ing.separate_features_target(df)
        X_train, X_test, _, _ = ing.split_data(X, y, timestamps=ts)
        assert list(X_train.columns) == list(X_test.columns)
        assert (ts.loc[X_test.index].min() - ts.loc[X_train.index].max()) > pd.Timedelta(hours=24)


class TestPurgedChronologicalSplit:
    def test_folds_respect_chronological_order_and_24h_purge_gap(self, synthetic_temporal_dataset):
        df, _ = synthetic_temporal_dataset
        ts = pd.to_datetime(df["datetime"])
        cv = PurgedChronologicalSplit(timestamps=ts, n_splits=3, gap_hours=24)
        assert cv.get_n_splits() == 3

        folds = list(cv.split(df, df["target"]))
        assert len(folds) == 3
        for train_idx, val_idx in folds:
            assert set(train_idx).isdisjoint(set(val_idx))
            train_max = ts.iloc[train_idx].max()
            val_min = ts.iloc[val_idx].min()
            # Strictly > 24 hours between max training timestamp and min validation timestamp.
            assert (val_min - train_max) > pd.Timedelta(hours=24)
            # Machines sharing a timestamp are never split across train and val.
            assert set(ts.iloc[train_idx]).isdisjoint(set(ts.iloc[val_idx]))

    def test_invalid_n_splits_raises(self):
        with pytest.raises(ValidationException):
            PurgedChronologicalSplit(
                timestamps=pd.date_range("2015-01-01", periods=50, freq="h"),
                n_splits=1,
            )


class TestPipelineAndGridSearch:
    def test_pipeline_construction_and_four_algorithms(self, synthetic_temporal_dataset):
        df, _ = synthetic_temporal_dataset
        X = df.drop(columns=["target", "datetime", "machineID"])
        y = df["target"]
        pre, _ = build_module5_preprocessor(X)
        assert isinstance(pre, ColumnTransformer)

        classifiers = get_default_classifiers(random_state=42, rf_n_jobs=1)
        assert set(classifiers.keys()) == {
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
        }
        fitted = train_baseline_pipelines(X, y, pre, classifiers=classifiers, random_state=42)
        assert len(fitted) == 4
        for name, pipe in fitted.items():
            assert isinstance(pipe, Pipeline)
            assert "preprocessor" in pipe.named_steps
            assert "classifier" in pipe.named_steps
            preds = pipe.predict(X.iloc[:5])
            assert len(preds) == 5

    def test_preprocessor_fitted_only_on_training_fold(self, synthetic_temporal_dataset):
        """Scaling statistics inside each fold must match X_train_fold, not full dataset."""
        df, _ = synthetic_temporal_dataset
        ts = pd.to_datetime(df["datetime"])
        X = df.drop(columns=["target", "datetime", "machineID"])
        y = df["target"]
        pre, _ = build_module5_preprocessor(X)

        cv = PurgedChronologicalSplit(timestamps=ts, n_splits=2, gap_hours=24)
        train_idx, _ = next(cv.split(X, y))
        pipe = build_model_pipeline(pre, get_default_classifiers(rf_n_jobs=1)["Logistic Regression"])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])

        num_scaler = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
        expected_volt_mean = X.iloc[train_idx]["volt"].mean()
        assert num_scaler.mean_[0] == pytest.approx(expected_volt_mean, rel=1e-6)

    def test_grid_search_execution_and_hyperparameter_selection(self, synthetic_temporal_dataset):
        df, _ = synthetic_temporal_dataset
        ts = pd.to_datetime(df["datetime"])
        X = df.drop(columns=["target", "datetime", "machineID"])
        y = df["target"]
        pre, _ = build_module5_preprocessor(X)

        small_grids = {
            "Logistic Regression": {"classifier__C": [0.1, 1.0], "classifier__max_iter": [1000]},
            "Decision Tree": {"classifier__max_depth": [3, 5], "classifier__class_weight": ["balanced"]},
            "Random Forest": {"classifier__n_estimators": [10], "classifier__max_depth": [5], "classifier__class_weight": ["balanced"]},
            "Gradient Boosting": {"classifier__n_estimators": [10], "classifier__learning_rate": [0.1], "classifier__max_depth": [2]},
        }
        outcome = tune_models_with_grid_search(
            X_train=X,
            y_train=y,
            timestamps_train=ts,
            preprocessor=pre,
            param_grids=small_grids,
            cv_folds=2,
            gap_hours=24,
            scoring="f1",
            n_jobs=1,
            random_state=42,
        )
        assert len(outcome["tuned_models"]) == 4
        assert set(outcome["best_params"].keys()) == set(small_grids.keys())
        assert not outcome["tuning_results_df"].empty
        assert outcome["best_params"]["Logistic Regression"]["classifier__C"] in [0.1, 1.0]
