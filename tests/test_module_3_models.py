"""
test_module_3_models.py
------------------------
Tests for Module III model training, evaluation, comparison, and
experiment result saving.

Uses small synthetic classification datasets so tests run fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.baseline_models import (
    split_data,
    get_classification_models,
    train_models,
    evaluate_model,
    evaluate_models,
    compare_models,
    save_experiment_results,
    generate_experiment_summary,
    run_baseline_experiments,
)
from src.module_2.exceptions.custom_exception import ValidationException


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_classification_data():
    """Small binary classification dataset (200 rows, 5 features)."""
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n) * 2,
            "f3": np.random.rand(n) * 10,
            "f4": np.random.randn(n) + 1,
            "f5": np.random.rand(n) * 5,
        }
    )
    # Create a target with some signal: positive when f1 + f2 > 1.
    y = pd.Series(((X["f1"] + X["f2"] > 1).astype(int)))
    # Ensure at least 20% positive class.
    if y.sum() < 40:
        y.iloc[:40] = 1
    return X, y


@pytest.fixture
def small_classification_data():
    """Even smaller dataset for faster model tests."""
    np.random.seed(99)
    n = 100
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.rand(n),
        }
    )
    y = pd.Series((X["f1"] + X["f2"] > 0.5).astype(int))
    return X, y


# ── Train-test split ───────────────────────────────────────────────────────────

class TestSplitData:
    def test_split_shapes(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        assert len(X_train) == 160
        assert len(X_test) == 40
        assert len(y_train) == 160
        assert len(y_test) == 40

    def test_stratified_preserves_ratio(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        # Ratios should be very close due to stratification.
        assert abs(train_ratio - test_ratio) < 0.1

    def test_mismatched_lengths_raise(self):
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([0, 1])
        with pytest.raises(ValidationException):
            split_data(X, y)

    def test_random_state_reproducible(self, synthetic_classification_data):
        X, y = synthetic_classification_data
        X1, _, y1, _ = split_data(X, y, random_state=42)
        X2, _, y2, _ = split_data(X, y, random_state=42)
        pd.testing.assert_frame_equal(X1, X2)
        pd.testing.assert_series_equal(y1, y2)


# ── Model definitions ───────────────────────────────────────────────────────────

class TestGetClassificationModels:
    def test_returns_four_models(self):
        models = get_classification_models(random_state=42)
        assert len(models) == 4

    def test_model_names(self):
        models = get_classification_models()
        expected = {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
        assert set(models.keys()) == expected

    def test_models_not_fitted(self):
        models = get_classification_models()
        for name, model in models.items():
            # Unfitted models should not have classes_ attribute.
            assert not hasattr(model, "classes_")


# ── Training ───────────────────────────────────────────────────────────────────

class TestTrainModels:
    def test_train_all_models(self, small_classification_data):
        X, y = small_classification_data
        models = get_classification_models(random_state=42)
        fitted = train_models(models, X, y)
        for name in models:
            assert name in fitted
            assert hasattr(fitted[name], "classes_")

    def test_scaler_attached(self, small_classification_data):
        X, y = small_classification_data
        models = get_classification_models(random_state=42)
        fitted = train_models(models, X, y)
        assert "__scaler__" in fitted


# ── Evaluation ─────────────────────────────────────────────────────────────────

class TestEvaluateModel:
    def test_evaluate_returns_metrics(self, small_classification_data):
        X, y = small_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        models = get_classification_models(random_state=42)
        fitted = train_models(models, X_train, y_train)
        scaler = fitted.pop("__scaler__")
        results = evaluate_models(fitted, X_test, y_test)
        assert len(results) == 4
        for name, metrics in results.items():
            assert "accuracy" in metrics
            assert "precision" in metrics
            assert "recall" in metrics
            assert "f1_score" in metrics
            assert "roc_auc" in metrics
            assert "confusion_matrix" in metrics

    def test_metrics_in_valid_range(self, small_classification_data):
        X, y = small_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        models = {"Decision Tree": get_classification_models()["Decision Tree"]}
        fitted = train_models(models, X_train, y_train)
        fitted.pop("__scaler__")
        results = evaluate_models(fitted, X_test, y_test)
        for name, metrics in results.items():
            assert 0.0 <= metrics["accuracy"] <= 1.0
            assert 0.0 <= metrics["precision"] <= 1.0
            assert 0.0 <= metrics["recall"] <= 1.0
            assert 0.0 <= metrics["f1_score"] <= 1.0

    def test_confusion_matrix_shape(self, small_classification_data):
        X, y = small_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        models = {"Decision Tree": get_classification_models()["Decision Tree"]}
        fitted = train_models(models, X_train, y_train)
        fitted.pop("__scaler__")
        results = evaluate_models(fitted, X_test, y_test)
        for name, metrics in results.items():
            cm = metrics["confusion_matrix"]
            assert len(cm) == 2
            assert len(cm[0]) == 2


# ── Comparison ──────────────────────────────────────────────────────────────────

class TestCompareModels:
    def test_comparison_sorted_by_f1(self, small_classification_data):
        X, y = small_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        models = get_classification_models(random_state=42)
        fitted = train_models(models, X_train, y_train)
        results = evaluate_models(fitted, X_test, y_test)
        comparison = compare_models(results)
        assert len(comparison) == 4
        # F1 should be sorted descending.
        f1_vals = comparison["f1_score"].tolist()
        assert f1_vals == sorted(f1_vals, reverse=True)

    def test_comparison_has_columns(self):
        results = {
            "Model A": {
                "model_name": "Model A", "accuracy": 0.9, "precision": 0.8,
                "recall": 0.7, "f1_score": 0.75, "roc_auc": 0.85,
                "confusion_matrix": [[10, 2], [3, 5]],
            },
            "Model B": {
                "model_name": "Model B", "accuracy": 0.85, "precision": 0.75,
                "recall": 0.8, "f1_score": 0.77, "roc_auc": 0.88,
                "confusion_matrix": [[8, 4], [2, 6]],
            },
        }
        comp = compare_models(results)
        assert "model_name" in comp.columns
        assert "accuracy" in comp.columns
        assert "f1_score" in comp.columns
        # Model B has higher F1.
        assert comp.iloc[0]["model_name"] == "Model B"


# ── Experiment result saving ────────────────────────────────────────────────────

class TestSaveExperimentResults:
    def test_creates_csv(self, small_classification_data, tmp_path):
        X, y = small_classification_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        models = {"Decision Tree": get_classification_models()["Decision Tree"]}
        fitted = train_models(models, X_train, y_train)
        results = evaluate_models(fitted, X_test, y_test)
        out = tmp_path / "experiment_results.csv"
        path = save_experiment_results(results, "test_dataset", 42, out)
        assert path.exists()
        df = pd.read_csv(path)
        assert len(df) == 1
        assert "model_name" in df.columns
        assert "experiment_id" in df.columns
        assert "timestamp" in df.columns
        assert "dataset_name" in df.columns
        assert df["dataset_name"].iloc[0] == "test_dataset"

    def test_appends_to_existing(self, tmp_path):
        out = tmp_path / "experiment_results.csv"
        results1 = {
            "Model A": {
                "model_name": "Model A", "accuracy": 0.9, "precision": 0.8,
                "recall": 0.7, "f1_score": 0.75, "roc_auc": 0.85,
                "confusion_matrix": [[10, 2], [3, 5]],
            }
        }
        results2 = {
            "Model B": {
                "model_name": "Model B", "accuracy": 0.85, "precision": 0.75,
                "recall": 0.8, "f1_score": 0.77, "roc_auc": 0.88,
                "confusion_matrix": [[8, 4], [2, 6]],
            }
        }
        save_experiment_results(results1, "ds", 42, out)
        save_experiment_results(results2, "ds", 42, out)
        df = pd.read_csv(out)
        assert len(df) == 2


class TestGenerateExperimentSummary:
    def test_creates_markdown(self, tmp_path):
        results = {
            "Model A": {
                "model_name": "Model A", "accuracy": 0.9, "precision": 0.8,
                "recall": 0.7, "f1_score": 0.75, "roc_auc": 0.85,
                "confusion_matrix": [[10, 2], [3, 5]],
            },
        }
        comparison = compare_models(results)
        out = tmp_path / "experiment_summary.md"
        path = generate_experiment_summary(results, comparison, "test_dataset", output_path=out)
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Experiment Summary" in content
        assert "Model A" in content


# ── Full pipeline ───────────────────────────────────────────────────────────────

class TestRunBaselineExperiments:
    def test_full_pipeline(self, small_classification_data, tmp_path):
        X, y = small_classification_data
        results_csv = tmp_path / "exp_results.csv"
        summary_md = tmp_path / "exp_summary.md"
        outcome = run_baseline_experiments(
            X=X,
            y=y,
            dataset_name="test_data",
            random_state=42,
            test_size=0.2,
            save_results=True,
            results_path=results_csv,
            summary_path=summary_md,
        )
        assert "comparison" in outcome
        assert "results" in outcome
        assert "best_model" in outcome
        assert len(outcome["comparison"]) == 4
        assert results_csv.exists()
        assert summary_md.exists()
        assert outcome["best_model"] != "N/A"

    def test_sample_size(self, synthetic_classification_data, tmp_path):
        X, y = synthetic_classification_data
        results_csv = tmp_path / "exp_results.csv"
        summary_md = tmp_path / "exp_summary.md"
        outcome = run_baseline_experiments(
            X=X,
            y=y,
            dataset_name="sampled_data",
            random_state=42,
            sample_size=50,
            save_results=True,
            results_path=results_csv,
            summary_path=summary_md,
        )
        assert len(outcome["X_train"]) <= 50
        assert results_csv.exists()

    def test_no_save(self, small_classification_data):
        X, y = small_classification_data
        outcome = run_baseline_experiments(
            X=X, y=y, dataset_name="no_save", random_state=42, save_results=False
        )
        assert len(outcome["comparison"]) == 4
