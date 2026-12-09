"""
test_module_5_evaluation.py
---------------------------
Unit tests for Module V model evaluation, imbalanced-class metrics,
comparison table generation, and evaluation artifact persistence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.module_2.exceptions.custom_exception import ValidationException
from src.module_5.model_evaluation import (
    build_comparison_dataframe,
    evaluate_all_pipelines,
    evaluate_pipeline,
    save_evaluation_artifacts,
)
from src.module_5.model_training import (
    build_module5_preprocessor,
    get_default_classifiers,
    train_baseline_pipelines,
)


@pytest.fixture
def fitted_pipelines_and_test():
    rng = np.random.RandomState(11)
    n_train, n_test = 160, 60
    def make_df(n):
        y = pd.Series(rng.choice([0, 1], size=n, p=[0.85, 0.15]))
        X = pd.DataFrame(
            {
                "volt": np.where(y == 1, 190.0, 170.0) + rng.randn(n) * 3.0,
                "rotate": 400.0 + rng.randn(n) * 10.0,
                "age": rng.randint(1, 20, size=n),
                "model": rng.choice(["model1", "model2"], size=n),
            }
        )
        return X, y

    X_train, y_train = make_df(n_train)
    X_test, y_test = make_df(n_test)
    pre, _ = build_module5_preprocessor(X_train)
    clfs = get_default_classifiers(random_state=42, rf_n_jobs=1)
    models = train_baseline_pipelines(X_train, y_train, pre, classifiers=clfs, random_state=42)
    return models, X_test, y_test


class TestModelEvaluation:
    def test_evaluate_pipeline_computes_imbalanced_metrics(self, fitted_pipelines_and_test):
        models, X_test, y_test = fitted_pipelines_and_test
        metrics = evaluate_pipeline(models["Logistic Regression"], X_test, y_test, "Logistic Regression")
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "average_precision", "tn", "fp", "fn", "tp"):
            assert key in metrics
        assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(y_test)
        assert "1" in metrics["classification_report_dict"]

    def test_evaluate_all_and_comparison_dataframe(self, fitted_pipelines_and_test):
        models, X_test, y_test = fitted_pipelines_and_test
        baseline = evaluate_all_pipelines(models, X_test, y_test, stage="baseline")
        tuned = evaluate_all_pipelines(
            models,
            X_test,
            y_test,
            stage="tuned",
            cv_scores={k: 0.85 for k in models},
        )
        comp = build_comparison_dataframe(baseline_results=baseline, tuned_results=tuned)
        assert len(comp) == 8
        assert set(comp["stage"]) == {"baseline", "tuned"}
        tuned_rows = comp[comp["stage"] == "tuned"]
        assert tuned_rows["f1_score"].tolist() == sorted(tuned_rows["f1_score"].tolist(), reverse=True)

    def test_save_evaluation_artifacts_creates_expected_files(self, fitted_pipelines_and_test, tmp_path):
        models, X_test, y_test = fitted_pipelines_and_test
        tuned = evaluate_all_pipelines(models, X_test, y_test, stage="tuned")
        comp = build_comparison_dataframe(tuned_results=tuned)
        tuning_df = pd.DataFrame([{"model_name": "Logistic Regression", "rank": 1, "cv_mean_f1": 0.9}])

        paths = save_evaluation_artifacts(
            comparison_df=comp,
            tuning_results_df=tuning_df,
            tuned_results=tuned,
            results_dir=tmp_path / "results",
        )
        assert paths["model_comparison"].exists()
        assert paths["tuning_results"].exists()
        assert paths["comparison_plot"].exists()
        assert paths["confusion_matrices_plot"].exists()

        cm_json = tmp_path / "results" / "confusion_matrices" / "logistic_regression_tuned_confusion_matrix.json"
        assert cm_json.exists()
        assert "fn" in json.loads(cm_json.read_text(encoding="utf-8"))

    def test_empty_test_set_raises(self, fitted_pipelines_and_test):
        models, X_test, _ = fitted_pipelines_and_test
        with pytest.raises(ValidationException):
            evaluate_pipeline(models["Decision Tree"], X_test.iloc[:0], pd.Series([], dtype=int), "Decision Tree")
