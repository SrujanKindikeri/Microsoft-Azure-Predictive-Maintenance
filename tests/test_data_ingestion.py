"""
test_data_ingestion.py
-----------------------
Unit tests for Module IV data ingestion (``src.data.data_ingestion``).

All tests use small synthetic DataFrames so they run fast and never
touch the real project dataset destructively.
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

from src.data.data_ingestion import DataIngestion
from src.module_2.exceptions.custom_exception import (
    FileNotFoundCustomException,
    ValidationException,
    DataIngestionException,
)


# ── Fixtures ────────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_csv(tmp_path):
    """Create a small CSV that mirrors the modelling dataset structure."""
    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2015-01-01", periods=100, freq="h"),
            "machineID": [1] * 50 + [2] * 50,
            "volt": np.random.randn(100) + 170,
            "rotate": np.random.randn(100) + 400,
            "pressure": np.random.randn(100) + 100,
            "vibration": np.random.randn(100) + 40,
            "volt_mean_24h": np.random.randn(100) + 170,
            "age": [10] * 50 + [15] * 50,
            "model": ["model1"] * 50 + ["model2"] * 50,
            "target": [0] * 80 + [1] * 20,
        }
    )
    path = tmp_path / "test_dataset.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def empty_csv(tmp_path):
    """Create a CSV with headers but no rows."""
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=["a", "b", "target"]).to_csv(path, index=False)
    return path


@pytest.fixture
def ingestion(synthetic_csv):
    """Return a DataIngestion configured for the synthetic CSV."""
    return DataIngestion(
        dataset_path=synthetic_csv,
        target_col="target",
        id_cols=["machineID"],
        datetime_col="datetime",
        test_size=0.2,
        random_state=42,
        stratify=True,
    )


# ── CSV loading ──────────────────────────────────────────────────────────────────

class TestLoadData:
    def test_load_existing_file(self, ingestion):
        df = ingestion.load_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100
        assert "target" in df.columns

    def test_load_missing_file_raises(self, tmp_path):
        ing = DataIngestion(dataset_path=tmp_path / "nonexistent.csv")
        with pytest.raises(FileNotFoundCustomException):
            ing.load_data()

    def test_load_malformed_csv_raises(self, tmp_path):
        """Loading a directory path (not a file) should raise an error."""
        dir_path = tmp_path / "not_a_file"
        dir_path.mkdir()
        ing = DataIngestion(dataset_path=dir_path)
        with pytest.raises((DataIngestionException, Exception)):
            ing.load_data()


# ── Dataset validation ──────────────────────────────────────────────────────────

class TestValidateDataset:
    def test_valid_dataset(self, ingestion):
        df = ingestion.load_data()
        # Should not raise.
        ingestion.validate_dataset(df)

    def test_empty_dataset_raises(self, empty_csv):
        ing = DataIngestion(dataset_path=empty_csv, target_col="target")
        df = ing.load_data()
        with pytest.raises(ValidationException):
            ing.validate_dataset(df)

    def test_missing_target_raises(self, synthetic_csv):
        ing = DataIngestion(dataset_path=synthetic_csv, target_col="nonexistent_col")
        df = ing.load_data()
        with pytest.raises(ValidationException):
            ing.validate_dataset(df)

    def test_none_dataframe_raises(self):
        ing = DataIngestion()
        with pytest.raises(ValidationException):
            ing.validate_dataset(None)


# ── Feature-target separation ───────────────────────────────────────────────────

class TestSeparateFeaturesTarget:
    def test_target_excluded_from_X(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        assert "target" not in X.columns
        assert "datetime" not in X.columns
        assert "machineID" not in X.columns

    def test_y_is_target_column(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        assert y.name == "target"
        assert set(y.unique()).issubset({0, 1})

    def test_X_has_features(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        assert "volt" in X.columns
        assert "model" in X.columns

    def test_X_y_same_length(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        assert len(X) == len(y)

    def test_missing_target_raises(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        ing = DataIngestion(target_col="target")
        with pytest.raises(ValidationException):
            ing.separate_features_target(df)


# ── Train-test splitting ─────────────────────────────────────────────────────────

class TestSplitData:
    def test_split_shapes(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        X_train, X_test, y_train, y_test = ingestion.split_data(X, y)
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)

    def test_test_size(self, ingestion):
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        X_train, X_test, _, _ = ingestion.split_data(X, y)
        # 20% test -> 20 rows out of 100.
        assert len(X_test) == 20
        assert len(X_train) == 80

    def test_mismatched_lengths_raise(self, ingestion):
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([0, 1])
        with pytest.raises(ValidationException):
            ingestion.split_data(X, y)

    def test_stratification_preserves_distribution(self):
        """Ensure the positive class appears in both splits."""
        df = pd.DataFrame(
            {
                "datetime": pd.date_range("2015-01-01", periods=1000, freq="h"),
                "machineID": [1] * 1000,
                "volt": np.random.randn(1000),
                "model": ["model1"] * 1000,
                "target": [0] * 980 + [1] * 20,
            }
        )
        ing = DataIngestion(
            dataset_path=None,
            target_col="target",
            id_cols=["machineID"],
            datetime_col="datetime",
            test_size=0.2,
            stratify=True,
        )
        X, y = ing.separate_features_target(df)
        X_train, X_test, y_train, y_test = ing.split_data(X, y)
        # Both splits should have positive samples.
        assert y_train.sum() > 0
        assert y_test.sum() > 0

    def test_no_train_test_leakage(self, ingestion):
        """Train and test indices must not overlap."""
        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        X_train, X_test, _, _ = ingestion.split_data(X, y)
        train_idx = set(X_train.index)
        test_idx = set(X_test.index)
        assert train_idx.isdisjoint(test_idx)


# ── Save splits ──────────────────────────────────────────────────────────────────

class TestSaveSplits:
    def test_save_creates_files(self, ingestion, tmp_path, monkeypatch):
        # Redirect interim/artifact dirs to tmp so we don't pollute the repo.
        from src.data import data_ingestion as di_mod
        monkeypatch.setattr(di_mod, "DATA_INTERIM_DIR", tmp_path / "interim")
        monkeypatch.setattr(di_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        df = ingestion.load_data()
        X, y = ingestion.separate_features_target(df)
        X_train, X_test, y_train, y_test = ingestion.split_data(X, y)
        paths = ingestion.save_splits(X_train, X_test, y_train, y_test)

        assert paths["train"].exists()
        assert paths["test"].exists()
        assert paths["metadata"].exists()

        # Verify CSV contents.
        train_loaded = pd.read_csv(paths["train"])
        assert len(train_loaded) == len(X_train)
        assert "target" in train_loaded.columns


# ── Full ingestion pipeline ──────────────────────────────────────────────────────

class TestIngestPipeline:
    def test_ingest_returns_expected_keys(self, ingestion, tmp_path, monkeypatch):
        from src.data import data_ingestion as di_mod
        monkeypatch.setattr(di_mod, "DATA_INTERIM_DIR", tmp_path / "interim")
        monkeypatch.setattr(di_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        result = ingestion.ingest()
        assert "X_train" in result
        assert "X_test" in result
        assert "y_train" in result
        assert "y_test" in result
        assert "feature_columns" in result
        assert "saved_paths" in result

    def test_ingest_shapes(self, ingestion, tmp_path, monkeypatch):
        from src.data import data_ingestion as di_mod
        monkeypatch.setattr(di_mod, "DATA_INTERIM_DIR", tmp_path / "interim")
        monkeypatch.setattr(di_mod, "ARTIFACTS_DIR", tmp_path / "artifacts")

        result = ingestion.ingest()
        assert result["X_train"].shape[0] == 80
        assert result["X_test"].shape[0] == 20
        assert result["y_train"].shape[0] == 80
        assert result["y_test"].shape[0] == 20
