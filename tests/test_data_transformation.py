"""
test_data_transformation.py
----------------------------
Unit tests for Module IV data transformation (``src.features.data_transformation``).

All tests use small synthetic DataFrames so they run fast and never
touch the real project dataset destructively.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.data_transformation import DataTransformation, load_preprocessor
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    ValidationException,
)


# ── Fixtures ────────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_train_test():
    """Small synthetic train/test DataFrames with numerical and categorical cols."""
    rng = np.random.RandomState(42)
    train = pd.DataFrame(
        {
            "volt": rng.randn(100) + 170,
            "rotate": rng.randn(100) + 400,
            "age": rng.randint(1, 25, 100),
            "model": rng.choice(["model1", "model2", "model3"], 100),
        }
    )
    test = pd.DataFrame(
        {
            "volt": rng.randn(30) + 170,
            "rotate": rng.randn(30) + 400,
            "age": rng.randint(1, 25, 30),
            "model": rng.choice(["model1", "model2", "model3"], 30),
        }
    )
    y_train = pd.Series(rng.choice([0, 1], 100, p=[0.8, 0.2]))
    y_test = pd.Series(rng.choice([0, 1], 30, p=[0.8, 0.2]))
    return train, test, y_train, y_test


@pytest.fixture
def numerical_only_data():
    """DataFrame with only numerical columns."""
    rng = np.random.RandomState(42)
    train = pd.DataFrame(
        {"a": rng.randn(50), "b": rng.randn(50) + 10}
    )
    test = pd.DataFrame(
        {"a": rng.randn(20), "b": rng.randn(20) + 10}
    )
    return train, test


@pytest.fixture
def categorical_only_data():
    """DataFrame with only categorical columns."""
    rng = np.random.RandomState(42)
    train = pd.DataFrame(
        {"color": rng.choice(["red", "green", "blue"], 50)}
    )
    test = pd.DataFrame(
        {"color": rng.choice(["red", "green", "blue"], 20)}
    )
    return train, test


# ── Column type identification ──────────────────────────────────────────────────

class TestIdentifyColumnTypes:
    def test_mixed_types(self):
        df = pd.DataFrame({"a": [1, 2], "b": [1.0, 2.0], "c": ["x", "y"]})
        dt = DataTransformation()
        num, cat = dt.identify_column_types(df)
        assert set(num) == {"a", "b"}
        assert set(cat) == {"c"}

    def test_numerical_only(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        dt = DataTransformation()
        num, cat = dt.identify_column_types(df)
        assert set(num) == {"a", "b"}
        assert cat == []

    def test_categorical_only(self):
        df = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
        dt = DataTransformation()
        num, cat = dt.identify_column_types(df)
        assert num == []
        assert set(cat) == {"a", "b"}


# ── Numerical pipeline ───────────────────────────────────────────────────────────

class TestNumericalPipeline:
    def test_pipeline_has_imputer_and_scaler(self):
        dt = DataTransformation()
        pipe = dt.build_numerical_pipeline()
        assert "imputer" in pipe.named_steps
        assert "scaler" in pipe.named_steps

    def test_median_strategy(self):
        dt = DataTransformation(numerical_strategy="median")
        pipe = dt.build_numerical_pipeline()
        assert pipe.named_steps["imputer"].strategy == "median"

    def test_mean_strategy(self):
        dt = DataTransformation(numerical_strategy="mean")
        pipe = dt.build_numerical_pipeline()
        assert pipe.named_steps["imputer"].strategy == "mean"

    def test_no_scaling(self):
        dt = DataTransformation(scale_numerical=False)
        pipe = dt.build_numerical_pipeline()
        assert "scaler" not in pipe.named_steps

    def test_imputes_missing_values(self):
        """The numerical pipeline should fill NaN with the median."""
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 5.0]})
        dt = DataTransformation()
        pipe = dt.build_numerical_pipeline()
        result = pipe.fit_transform(df)
        assert not np.isnan(result).any()

    def test_scales_to_zero_mean(self):
        """After scaling, the mean should be approximately zero."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({"a": rng.randn(100) * 100 + 50})
        dt = DataTransformation()
        pipe = dt.build_numerical_pipeline()
        result = pipe.fit_transform(df)
        assert abs(result.mean()) < 1e-10


# ── Categorical pipeline ─────────────────────────────────────────────────────────

class TestCategoricalPipeline:
    def test_pipeline_has_imputer_and_encoder(self):
        dt = DataTransformation()
        pipe = dt.build_categorical_pipeline()
        assert "imputer" in pipe.named_steps
        assert "onehot" in pipe.named_steps

    def test_most_frequent_strategy(self):
        dt = DataTransformation()
        pipe = dt.build_categorical_pipeline()
        assert pipe.named_steps["imputer"].strategy == "most_frequent"

    def test_imputes_missing_categorical(self):
        df = pd.DataFrame({"cat": ["a", "b", None, "a", "b"]})
        dt = DataTransformation()
        pipe = dt.build_categorical_pipeline()
        result = pipe.fit_transform(df)
        assert not np.isnan(result).any()

    def test_onehot_produces_expected_columns(self):
        df = pd.DataFrame({"cat": ["a", "b", "c"]})
        dt = DataTransformation()
        pipe = dt.build_categorical_pipeline()
        result = pipe.fit_transform(df)
        # 3 unique categories -> 3 one-hot columns.
        assert result.shape[1] == 3

    def test_handles_unseen_categories(self):
        """OneHotEncoder with handle_unknown='ignore' should not crash on unseen categories."""
        train = pd.DataFrame({"cat": ["a", "b", "c"]})
        test = pd.DataFrame({"cat": ["a", "d", "e"]})
        dt = DataTransformation()
        pipe = dt.build_categorical_pipeline()
        pipe.fit(train)
        result = pipe.transform(test)
        # Unseen categories become all-zeros, no crash.
        assert result.shape == (3, 3)


# ── ColumnTransformer ─────────────────────────────────────────────────────────────

class TestColumnTransformer:
    def test_build_preprocessor(self):
        dt = DataTransformation()
        dt.identify_column_types(
            pd.DataFrame({"num": [1, 2], "cat": ["a", "b"]})
        )
        preprocessor = dt.build_preprocessor()
        assert preprocessor is not None

    def test_transformer_names(self):
        dt = DataTransformation()
        dt.identify_column_types(
            pd.DataFrame({"num": [1, 2], "cat": ["a", "b"]})
        )
        preprocessor = dt.build_preprocessor()
        transformer_names = [t[0] for t in preprocessor.transformers]
        assert "num" in transformer_names
        assert "cat" in transformer_names

    def test_no_columns_raises(self):
        dt = DataTransformation()
        dt.numerical_cols = []
        dt.categorical_cols = []
        with pytest.raises(ValidationException):
            dt.build_preprocessor()

    def test_numerical_only_dataset(self, numerical_only_data):
        train, test = numerical_only_data
        dt = DataTransformation()
        dt.identify_column_types(train)
        assert len(dt.categorical_cols) == 0
        preprocessor = dt.build_preprocessor()
        # Should only have a numerical transformer.
        names = [t[0] for t in preprocessor.transformers]
        assert "num" in names
        assert "cat" not in names
        preprocessor.fit(train)
        result = preprocessor.transform(test)
        assert result.shape[1] == 2

    def test_categorical_only_dataset(self, categorical_only_data):
        train, test = categorical_only_data
        dt = DataTransformation()
        dt.identify_column_types(train)
        assert len(dt.numerical_cols) == 0
        preprocessor = dt.build_preprocessor()
        names = [t[0] for t in preprocessor.transformers]
        assert "cat" in names
        assert "num" not in names
        preprocessor.fit(train)
        result = preprocessor.transform(test)
        assert result.shape[0] == 20


# ── Fit / Transform ──────────────────────────────────────────────────────────────

class TestFitTransform:
    def test_fit_then_transform(self, synthetic_train_test):
        train, test, _, _ = synthetic_train_test
        dt = DataTransformation()
        dt.identify_column_types(train)
        dt.build_preprocessor()
        dt.fit(train)
        train_t = dt.transform(train)
        test_t = dt.transform(test)
        # Output dims: numerical cols (3) + one-hot for 3 model categories (3) = 6.
        assert train_t.shape == (100, 6)
        assert test_t.shape == (30, 6)

    def test_fit_transform_combined(self, synthetic_train_test):
        train, test, _, _ = synthetic_train_test
        dt = DataTransformation()
        dt.identify_column_types(train)
        dt.build_preprocessor()
        train_t, test_t = dt.fit_transform(train, test)
        assert train_t.shape == (100, 6)
        assert test_t.shape == (30, 6)

    def test_transform_before_fit_raises(self):
        dt = DataTransformation()
        dt.numerical_cols = ["a"]
        dt.categorical_cols = []
        dt.build_preprocessor()
        df = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(ProjectException):
            # Preprocessor is built but not fitted — transform should fail.
            dt.transform(df)

    def test_no_data_leakage_in_scaling(self):
        """Train mean after scaling should be ~0; test mean should NOT be 0."""
        rng = np.random.RandomState(42)
        train = pd.DataFrame({"a": rng.randn(100) * 10 + 50})
        test = pd.DataFrame({"a": rng.randn(30) * 10 + 60})
        dt = DataTransformation()
        dt.identify_column_types(train)
        dt.build_preprocessor()
        train_t, test_t = dt.fit_transform(train, test)
        # Train should be centered (mean ~0).
        assert abs(train_t.mean()) < 1e-10
        # Test should NOT be centered (scaled with train statistics).
        assert abs(test_t.mean()) > 1e-6

    def test_transformed_no_nan(self, synthetic_train_test):
        train, test, _, _ = synthetic_train_test
        # Inject NaNs.
        train.loc[0, "volt"] = np.nan
        test.loc[0, "model"] = np.nan
        dt = DataTransformation()
        dt.identify_column_types(train)
        dt.build_preprocessor()
        train_t, test_t = dt.fit_transform(train, test)
        assert not np.isnan(train_t).any()
        assert not np.isnan(test_t).any()


# ── Save / Load preprocessor ─────────────────────────────────────────────────────

class TestSerialization:
    def test_save_and_load_preprocessor(self, synthetic_train_test, tmp_path, monkeypatch):
        from src.features import data_transformation as dt_mod
        monkeypatch.setattr(dt_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        train, test, y_train, y_test = synthetic_train_test
        dt = DataTransformation()
        dt.identify_column_types(train)
        dt.build_preprocessor()
        train_t, test_t = dt.fit_transform(train, test)
        paths = dt.save_artifacts(train_t, test_t, y_train, y_test)

        assert paths["preprocessor"].exists()
        assert paths["X_train_transformed"].exists()
        assert paths["X_test_transformed"].exists()
        assert paths["y_train"].exists()
        assert paths["y_test"].exists()
        assert paths["feature_metadata"].exists()

        # Load preprocessor and verify it transforms correctly.
        loaded = load_preprocessor(paths["preprocessor"])
        loaded_test_t = loaded.transform(test)
        assert np.allclose(loaded_test_t, test_t)

    def test_feature_metadata_content(self, synthetic_train_test, tmp_path, monkeypatch):
        from src.features import data_transformation as dt_mod
        monkeypatch.setattr(dt_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        train, test, y_train, y_test = synthetic_train_test
        dt = DataTransformation()
        dt.transform_data(train, test, y_train, y_test)

        metadata_path = tmp_path / "artifacts" / "feature_metadata.json"
        metadata = json.loads(metadata_path.read_text())

        assert "numerical_features" in metadata
        assert "categorical_features" in metadata
        assert "transformed_feature_names" in metadata
        assert "dataset_dimensions" in metadata
        assert metadata["n_numerical_features"] == 3
        assert metadata["n_categorical_features"] == 1


# ── Full transformation pipeline ──────────────────────────────────────────────────

class TestTransformDataPipeline:
    def test_transform_data_returns_expected_keys(self, synthetic_train_test, tmp_path, monkeypatch):
        from src.features import data_transformation as dt_mod
        monkeypatch.setattr(dt_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        train, test, y_train, y_test = synthetic_train_test
        dt = DataTransformation()
        result = dt.transform_data(train, test, y_train, y_test)

        assert "X_train_transformed" in result
        assert "X_test_transformed" in result
        assert "numerical_cols" in result
        assert "categorical_cols" in result
        assert "saved_paths" in result

    def test_output_dimensions(self, synthetic_train_test, tmp_path, monkeypatch):
        from src.features import data_transformation as dt_mod
        monkeypatch.setattr(dt_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        train, test, y_train, y_test = synthetic_train_test
        dt = DataTransformation()
        result = dt.transform_data(train, test, y_train, y_test)

        # 3 numerical + 3 one-hot = 6 features.
        assert result["X_train_transformed"].shape == (100, 6)
        assert result["X_test_transformed"].shape == (30, 6)
