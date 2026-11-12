"""
test_module_3_data.py
----------------------
Tests for Module III data loading, validation, feature engineering, and
feature-target separation.

These tests use small synthetic DataFrames (not production data) so they
run fast and never touch the real datasets destructively.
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

from src.data.dataset_loader import (
    build_modeling_dataset,
    encode_categorical,
    separate_features_target,
    get_dataset_info,
    EXPECTED_COLUMNS,
)
from src.features.exploratory_analysis import (
    missing_value_analysis,
    duplicate_analysis,
    numerical_summary,
    correlation_matrix,
    outlier_analysis,
    target_distribution,
    get_column_types,
)
from src.module_2.exceptions.custom_exception import (
    ValidationException,
    FileNotFoundCustomException,
)


# ── Fixtures: synthetic data ───────────────────────────────────────────────────

@pytest.fixture
def synthetic_telemetry():
    """200 rows of synthetic hourly telemetry for 2 machines over 100 hours."""
    rows = []
    for mid in [1, 2]:
        for h in range(100):
            rows.append(
                {
                    "datetime": pd.Timestamp("2015-01-01 06:00:00") + pd.Timedelta(hours=h),
                    "machineID": mid,
                    "volt": 170 + np.random.randn() * 10,
                    "rotate": 400 + np.random.randn() * 20,
                    "pressure": 100 + np.random.randn() * 10,
                    "vibration": 40 + np.random.randn() * 5,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_errors():
    """A few error records for the two machines."""
    return pd.DataFrame(
        [
            {"datetime": "2015-01-02 06:00:00", "machineID": 1, "errorID": "error1"},
            {"datetime": "2015-01-03 06:00:00", "machineID": 1, "errorID": "error2"},
            {"datetime": "2015-01-02 12:00:00", "machineID": 2, "errorID": "error3"},
        ]
    )


@pytest.fixture
def synthetic_failures():
    """One failure for machine 1 and one for machine 2."""
    return pd.DataFrame(
        [
            {"datetime": "2015-01-04 06:00:00", "machineID": 1, "failure": "comp1"},
            {"datetime": "2015-01-05 06:00:00", "machineID": 2, "failure": "comp2"},
        ]
    )


@pytest.fixture
def synthetic_machines():
    return pd.DataFrame(
        [
            {"machineID": 1, "model": "model1", "age": 10},
            {"machineID": 2, "model": "model2", "age": 15},
        ]
    )


@pytest.fixture
def synthetic_maint():
    return pd.DataFrame(
        [
            {"datetime": "2014-12-01 06:00:00", "machineID": 1, "comp": "comp1"},
            {"datetime": "2014-12-01 06:00:00", "machineID": 2, "comp": "comp2"},
        ]
    )


@pytest.fixture
def synthetic_dataframes(
    synthetic_telemetry,
    synthetic_errors,
    synthetic_failures,
    synthetic_machines,
    synthetic_maint,
):
    return {
        "telemetry": synthetic_telemetry,
        "errors": synthetic_errors,
        "failures": synthetic_failures,
        "machines": synthetic_machines,
        "maint": synthetic_maint,
    }


# ── Dataset loading / info ─────────────────────────────────────────────────────

class TestDatasetInfo:
    def test_get_dataset_info_keys(self, synthetic_dataframes):
        info = get_dataset_info(synthetic_dataframes)
        assert set(info.keys()) == {"telemetry", "errors", "failures", "machines", "maint"}

    def test_get_dataset_info_shape(self, synthetic_dataframes):
        info = get_dataset_info(synthetic_dataframes)
        assert info["telemetry"]["shape"] == (200, 6)
        assert info["failures"]["shape"] == (2, 3)

    def test_get_dataset_info_missing_values(self, synthetic_dataframes):
        info = get_dataset_info(synthetic_dataframes)
        assert sum(info["telemetry"]["missing_values"].values()) == 0

    def test_get_dataset_info_duplicates(self, synthetic_dataframes):
        info = get_dataset_info(synthetic_dataframes)
        assert info["telemetry"]["duplicates"] == 0


# ── Build modelling dataset ────────────────────────────────────────────────────

class TestBuildModelingDataset:
    def test_returns_dataframe(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_has_target_column(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert "target" in df.columns

    def test_target_is_binary(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert set(df["target"].unique()).issubset({0, 1})

    def test_has_rolling_features(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert "volt_mean_24h" in df.columns
        assert "vibration_std_24h" in df.columns

    def test_has_error_count(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert "error_count_24h" in df.columns

    def test_has_maintenance_feature(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert "days_since_maint" in df.columns

    def test_has_machine_metadata(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert "age" in df.columns
        assert "model" in df.columns

    def test_drops_rows_with_nan_rolling(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        # 200 rows total, first 24 per machine dropped -> ~152 rows.
        assert len(df) <= 200
        assert df["volt_mean_24h"].isnull().sum() == 0

    def test_target_has_positives(self, synthetic_dataframes):
        """At least one row should have target=1 (failure within 24h)."""
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        assert df["target"].sum() > 0

    def test_empty_telemetry_raises(self):
        empty = {
            "telemetry": pd.DataFrame(columns=EXPECTED_COLUMNS["telemetry"]),
            "errors": pd.DataFrame(columns=EXPECTED_COLUMNS["errors"]),
            "failures": pd.DataFrame(columns=EXPECTED_COLUMNS["failures"]),
            "machines": pd.DataFrame(columns=EXPECTED_COLUMNS["machines"]),
            "maint": pd.DataFrame(columns=EXPECTED_COLUMNS["maint"]),
        }
        with pytest.raises((ValidationException, Exception)):
            build_modeling_dataset(empty, window_hours=24)


# ── Encode categorical ─────────────────────────────────────────────────────────

class TestEncodeCategorical:
    def test_encode_model_column(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        encoded = encode_categorical(df, columns=["model"])
        assert "model" not in encoded.columns
        assert any(c.startswith("model_") for c in encoded.columns)

    def test_encode_auto_detect(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        encoded = encode_categorical(df)
        assert "model" not in encoded.columns

    def test_no_categorical_returns_copy(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        encoded = encode_categorical(df)
        assert list(encoded.columns) == ["a", "b"]


# ── Separate features and target ───────────────────────────────────────────────

class TestSeparateFeaturesTarget:
    def test_separates_correctly(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        encoded = encode_categorical(df, columns=["model"])
        X, y = separate_features_target(encoded, target_col="target", id_cols=["machineID"])
        assert "target" not in X.columns
        assert "datetime" not in X.columns
        assert "machineID" not in X.columns
        assert len(X) == len(y)

    def test_missing_target_raises(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        with pytest.raises(ValidationException):
            separate_features_target(df, target_col="target")

    def test_y_values(self, synthetic_dataframes):
        df = build_modeling_dataset(synthetic_dataframes, window_hours=24)
        X, y = separate_features_target(df, target_col="target", id_cols=["machineID"])
        assert set(y.unique()).issubset({0, 1})


# ── EDA functions ──────────────────────────────────────────────────────────────

class TestMissingValueAnalysis:
    def test_no_missing(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = missing_value_analysis(df)
        assert (result["missing_count"] == 0).all()

    def test_with_missing(self):
        df = pd.DataFrame({"a": [1, None, 3], "b": [1, 2, None]})
        result = missing_value_analysis(df)
        assert result.loc[result["column"] == "a", "missing_count"].values[0] == 1
        assert result.loc[result["column"] == "b", "missing_count"].values[0] == 1


class TestDuplicateAnalysis:
    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = duplicate_analysis(df)
        assert result["duplicate_count"] == 0

    def test_with_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2, 2]})
        result = duplicate_analysis(df)
        assert result["duplicate_count"] == 2


class TestNumericalSummary:
    def test_returns_stats(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        result = numerical_summary(df)
        assert "mean" in result.columns
        assert result.loc["a", "mean"] == pytest.approx(3.0)

    def test_no_numerical(self):
        df = pd.DataFrame({"a": ["x", "y"]})
        result = numerical_summary(df)
        assert result.empty


class TestCorrelationMatrix:
    def test_returns_matrix(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
        corr = correlation_matrix(df)
        assert corr.shape == (2, 2)

    def test_perfect_correlation(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]})
        corr = correlation_matrix(df)
        assert corr.loc["a", "b"] == pytest.approx(1.0)


class TestOutlierAnalysis:
    def test_detects_outliers(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 100]})
        result = outlier_analysis(df)
        assert int(result.loc[result["column"] == "a", "outlier_count"].values[0]) == 1

    def test_no_outliers(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        result = outlier_analysis(df)
        assert int(result.loc[result["column"] == "a", "outlier_count"].values[0]) == 0


class TestTargetDistribution:
    def test_binary_distribution(self):
        y = pd.Series([0, 0, 0, 1, 1])
        dist = target_distribution(y)
        assert len(dist) == 2
        assert "count" in dist.columns
        assert "percent" in dist.columns

    def test_distribution_values(self):
        y = pd.Series([0] * 80 + [1] * 20)
        dist = target_distribution(y)
        pos = dist[dist["class"] == 1]["percent"].values[0]
        assert pos == pytest.approx(20.0)


class TestColumnTypes:
    def test_classification(self):
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.0, 2.0]})
        types = get_column_types(df)
        assert set(types["numerical"]) == {"a", "c"}
        assert set(types["categorical"]) == {"b"}
