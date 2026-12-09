"""
test_module_5_selection.py
--------------------------
Unit and end-to-end tests for Module V best-model selection, pipeline
serialization/deserialization, prediction consistency, and schema checks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_trainer import ModelTrainer
from src.module_2.exceptions.custom_exception import (
    FileNotFoundCustomException,
    ValidationException,
)
from src.module_5.model_selection import (
    load_best_model,
    save_best_model_artifacts,
    select_best_model,
    verify_saved_model,
)
from src.module_5.model_training import (
    build_module5_preprocessor,
    get_default_classifiers,
    train_baseline_pipelines,
)


@pytest.fixture
def tiny_pipeline_set():
    rng = np.random.RandomState(42)
    X = pd.DataFrame(
        {
            "volt": rng.randn(80) + 170,
            "age": rng.randint(1, 20, 80),
            "model": rng.choice(["model1", "model2"], 80),
        }
    )
    y = pd.Series([0] * 65 + [1] * 15)
    pre, dt = build_module5_preprocessor(X)
    clfs = get_default_classifiers(random_state=42, rf_n_jobs=1)
    models = train_baseline_pipelines(X, y, pre, classifiers=clfs, random_state=42)
    return models, dt, X, y


class TestBestModelSelection:
    def test_does_not_select_by_accuracy_alone(self, tiny_pipeline_set):
        """A dummy high-accuracy / zero-recall model must lose to higher failure F1/recall."""
        models, _, _, _ = tiny_pipeline_set
        fake_results = {
            "Logistic Regression": {
                "model_name": "Logistic Regression",
                "accuracy": 0.98,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "roc_auc": 0.50,
                "average_precision": 0.02,
                "fn": 100,
                "fp": 0,
                "tn": 4900,
                "tp": 0,
                "confusion_matrix": [[4900, 0], [100, 0]],
            },
            "Gradient Boosting": {
                "model_name": "Gradient Boosting",
                "accuracy": 0.96,
                "precision": 0.70,
                "recall": 0.90,
                "f1_score": 0.7875,
                "roc_auc": 0.95,
                "average_precision": 0.82,
                "fn": 10,
                "fp": 38,
                "tn": 4862,
                "tp": 90,
                "confusion_matrix": [[4862, 38], [10, 90]],
            },
        }
        sel = select_best_model(fake_results, models, cv_scores={"Logistic Regression": 0.0, "Gradient Boosting": 0.75})
        assert sel["best_model_name"] == "Gradient Boosting"


class TestSerializationAndVerification:
    def test_save_load_and_prediction_consistency(self, tiny_pipeline_set, tmp_path):
        models, dt, X, _ = tiny_pipeline_set
        best_name = "Random Forest"
        selection_result = {
            "best_model_name": best_name,
            "best_model": models[best_name],
            "best_metrics": {
                "accuracy": 0.95,
                "precision": 0.80,
                "recall": 0.90,
                "f1_score": 0.847,
                "roc_auc": 0.96,
                "average_precision": 0.88,
                "tn": 60,
                "fp": 5,
                "fn": 2,
                "tp": 13,
                "confusion_matrix": [[60, 5], [2, 13]],
            },
            "composite_score": 0.87,
            "selection_rationale": "Test selection",
            "ranking": [],
        }

        paths = save_best_model_artifacts(
            selection_result=selection_result,
            tuned_models=models,
            best_params={k: {} for k in models},
            cv_scores={k: 0.8 for k in models},
            data_transformation=dt,
            validation_info={"split_strategy": "chronological", "gap_hours": 24, "scoring": "f1"},
            artifacts_dir=tmp_path / "m5",
        )
        assert paths["best_model"].exists()
        assert paths["best_model_metadata"].exists()
        assert paths["feature_metadata"].exists()

        loaded = load_best_model(paths["best_model"])
        np.testing.assert_array_equal(loaded.predict(X.iloc[:10]), models[best_name].predict(X.iloc[:10]))

        ver = verify_saved_model(paths["best_model"], X.iloc[:10], expected_columns=list(X.columns))
        assert ver["n_samples"] == 10

    def test_invalid_or_missing_columns_raises(self, tiny_pipeline_set, tmp_path):
        models, _, X, _ = tiny_pipeline_set
        model_path = tmp_path / "best_model.pkl"
        joblib.dump(models["Logistic Regression"], model_path)

        with pytest.raises(ValidationException):
            verify_saved_model(model_path, X.drop(columns=["volt"]), expected_columns=list(X.columns))

        bad_extra = X.copy()
        bad_extra["extra_col"] = 1
        with pytest.raises(ValidationException):
            verify_saved_model(model_path, bad_extra, expected_columns=list(X.columns))

    def test_missing_model_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundCustomException):
            load_best_model(tmp_path / "missing.pkl")

    def test_end_to_end_model_trainer_synthetic(self, tmp_path):
        rng = np.random.RandomState(42)
        rows = []
        for mid, mod in [(1, "model1"), (2, "model2")]:
            for h in range(220):
                is_fail = 1 if (h % 18 in (12, 13, 14)) else 0
                rows.append(
                    {
                        "datetime": pd.Timestamp("2015-01-01") + pd.Timedelta(hours=h),
                        "machineID": mid,
                        "volt": (195.0 if is_fail else 170.0) + rng.randn() * 2.0,
                        "rotate": 400.0 + rng.randn() * 10.0,
                        "age": 10 + mid,
                        "model": mod,
                        "target": is_fail,
                    }
                )
        csv_path = tmp_path / "pdm_synth.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        small_grids = {
            "Logistic Regression": {"classifier__C": [1.0], "classifier__max_iter": [1000]},
            "Decision Tree": {"classifier__max_depth": [5], "classifier__class_weight": ["balanced"]},
            "Random Forest": {"classifier__n_estimators": [10], "classifier__max_depth": [5], "classifier__class_weight": ["balanced"]},
            "Gradient Boosting": {"classifier__n_estimators": [10], "classifier__learning_rate": [0.1], "classifier__max_depth": [2]},
        }
        trainer = ModelTrainer(
            dataset_path=csv_path,
            test_size=0.2,
            gap_hours=24,
            cv_folds=2,
            scoring="f1",
            param_grids=small_grids,
            n_jobs=1,
            random_state=42,
            artifacts_dir=tmp_path / "artifacts_m5",
        )
        outcome = trainer.run()
        assert (tmp_path / "artifacts_m5" / "best_model.pkl").exists()
        assert outcome["verification"]["n_samples"] > 0
        best_meta = json.loads((tmp_path / "artifacts_m5" / "best_model_metadata.json").read_text(encoding="utf-8"))
        assert best_meta["validation_strategy"]["gap_hours"] == 24
