"""
test_module_4.py
-----------------
Integration tests for the full Module IV pipeline.

These tests verify that the data ingestion and data transformation
components work together correctly, and that the saved artifacts
are consistent and loadable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_ingestion import DataIngestion
from src.features.data_transformation import DataTransformation, load_preprocessor
from src.module_2.exceptions.custom_exception import (
    FileNotFoundCustomException,
    ValidationException,
)


# ── Fixtures ────────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_dataset_csv(tmp_path):
    """Create a synthetic dataset mirroring the real modelling dataset structure."""
    rng = np.random.RandomState(42)
    n = 200
    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2015-01-01", periods=n, freq="h"),
            "machineID": [1] * (n // 2) + [2] * (n // 2),
            "volt": rng.randn(n) + 170,
            "rotate": rng.randn(n) + 400,
            "pressure": rng.randn(n) + 100,
            "vibration": rng.randn(n) + 40,
            "volt_mean_24h": rng.randn(n) + 170,
            "volt_std_24h": rng.randn(n) + 12,
            "error_count_24h": rng.randint(0, 5, n).astype(float),
            "days_since_maint": rng.randn(n) + 30,
            "age": rng.randint(1, 25, n),
            "model": rng.choice(["model1", "model2", "model3", "model4"], n),
            "target": rng.choice([0, 1], n, p=[0.85, 0.15]),
        }
    )
    path = tmp_path / "modeling_dataset.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Redirect all module_4 output directories to a temp dir."""
    from src.data import data_ingestion as di_mod
    from src.features import data_transformation as dt_mod

    interim = tmp_path / "data" / "interim"
    artifacts = tmp_path / "artifacts" / "module_4"

    monkeypatch.setattr(di_mod, "DATA_INTERIM_DIR", interim)
    monkeypatch.setattr(di_mod, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(dt_mod, "ARTIFACTS_DIR", artifacts)

    return {"interim": interim, "artifacts": artifacts}


# ── End-to-end pipeline tests ────────────────────────────────────────────────────

class TestFullPipeline:
    def test_ingestion_then_transformation(self, synthetic_dataset_csv, isolated_dirs):
        """Verify ingestion output feeds cleanly into transformation."""
        # 1. Ingestion
        ingestion = DataIngestion(
            dataset_path=synthetic_dataset_csv,
            target_col="target",
            id_cols=["machineID"],
            datetime_col="datetime",
            test_size=0.2,
            random_state=42,
            stratify=True,
        )
        ing_result = ingestion.ingest()
        X_train = ing_result["X_train"]
        X_test = ing_result["X_test"]
        y_train = ing_result["y_train"]
        y_test = ing_result["y_test"]

        # 2. Transformation
        transformer = DataTransformation()
        trans_result = transformer.transform_data(X_train, X_test, y_train, y_test)

        # 3. Verify shapes are consistent.
        assert trans_result["X_train_transformed"].shape[0] == len(X_train)
        assert trans_result["X_test_transformed"].shape[0] == len(X_test)
        assert trans_result["X_train_transformed"].shape[1] == trans_result["X_test_transformed"].shape[1]

    def test_saved_artifacts_consistent(self, synthetic_dataset_csv, isolated_dirs):
        """Verify all saved artifacts exist and are loadable."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ing_result = ingestion.ingest()

        transformer = DataTransformation()
        trans_result = transformer.transform_data(
            ing_result["X_train"],
            ing_result["X_test"],
            ing_result["y_train"],
            ing_result["y_test"],
        )
        artifacts = isolated_dirs["artifacts"]

        # Check all expected files.
        assert (artifacts / "preprocessor.pkl").exists()
        assert (artifacts / "X_train_transformed.npy").exists()
        assert (artifacts / "X_test_transformed.npy").exists()
        assert (artifacts / "y_train.npy").exists()
        assert (artifacts / "y_test.npy").exists()
        assert (artifacts / "feature_metadata.json").exists()
        assert (artifacts / "split_metadata.json").exists()

    def test_preprocessor_reloadable_and_reproducible(self, synthetic_dataset_csv, isolated_dirs):
        """Loaded preprocessor must produce identical output to the original."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ing_result = ingestion.ingest()

        transformer = DataTransformation()
        transformer.transform_data(
            ing_result["X_train"],
            ing_result["X_test"],
            ing_result["y_train"],
            ing_result["y_test"],
        )

        artifacts = isolated_dirs["artifacts"]
        loaded_preprocessor = load_preprocessor(artifacts / "preprocessor.pkl")

        X_test_t_original = transformer.transform(ing_result["X_test"])
        X_test_t_loaded = loaded_preprocessor.transform(ing_result["X_test"])

        assert np.allclose(X_test_t_original, X_test_t_loaded)

    def test_train_test_interim_files_exist(self, synthetic_dataset_csv, isolated_dirs):
        """Verify train.csv and test.csv are saved to data/interim/."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ingestion.ingest()

        interim = isolated_dirs["interim"]
        assert (interim / "train.csv").exists()
        assert (interim / "test.csv").exists()

        train_df = pd.read_csv(interim / "train.csv")
        test_df = pd.read_csv(interim / "test.csv")
        assert len(train_df) + len(test_df) == 200
        assert "target" in train_df.columns
        assert "target" in test_df.columns

    def test_no_data_leakage_between_splits(self, synthetic_dataset_csv, isolated_dirs):
        """Train and test must not share any rows (by index)."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ing_result = ingestion.ingest()

        train_idx = set(ing_result["X_train"].index)
        test_idx = set(ing_result["X_test"].index)
        assert train_idx.isdisjoint(test_idx)

    def test_target_distribution_preserved(self, synthetic_dataset_csv, isolated_dirs):
        """Stratified split should preserve class proportions approximately."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv, stratify=True)
        ing_result = ingestion.ingest()

        y_train = ing_result["y_train"]
        y_test = ing_result["y_test"]

        train_pos_rate = y_train.mean()
        test_pos_rate = y_test.mean()

        # With 200 rows and ~15% positive, rates should be close.
        assert abs(train_pos_rate - test_pos_rate) < 0.1

    def test_feature_metadata_is_valid_json(self, synthetic_dataset_csv, isolated_dirs):
        """feature_metadata.json must be valid JSON with expected keys."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ing_result = ingestion.ingest()

        transformer = DataTransformation()
        transformer.transform_data(
            ing_result["X_train"],
            ing_result["X_test"],
            ing_result["y_train"],
            ing_result["y_test"],
        )

        artifacts = isolated_dirs["artifacts"]
        metadata = json.loads((artifacts / "feature_metadata.json").read_text())

        required_keys = {
            "numerical_features",
            "categorical_features",
            "original_feature_names",
            "transformed_feature_names",
            "dataset_dimensions",
        }
        assert required_keys.issubset(metadata.keys())

        # Numerical + categorical should equal original features.
        n_original = len(metadata["numerical_features"]) + len(metadata["categorical_features"])
        assert n_original == len(metadata["original_feature_names"])

    def test_transformed_dimensions_match(self, synthetic_dataset_csv, isolated_dirs):
        """Saved .npy arrays must have consistent dimensions."""
        ingestion = DataIngestion(dataset_path=synthetic_dataset_csv)
        ing_result = ingestion.ingest()

        transformer = DataTransformation()
        transformer.transform_data(
            ing_result["X_train"],
            ing_result["X_test"],
            ing_result["y_train"],
            ing_result["y_test"],
        )

        artifacts = isolated_dirs["artifacts"]
        X_train_t = np.load(artifacts / "X_train_transformed.npy")
        X_test_t = np.load(artifacts / "X_test_transformed.npy")
        y_train = np.load(artifacts / "y_train.npy")
        y_test = np.load(artifacts / "y_test.npy")

        # Same number of features in train and test.
        assert X_train_t.shape[1] == X_test_t.shape[1]
        # y lengths match X row counts.
        assert X_train_t.shape[0] == y_train.shape[0]
        assert X_test_t.shape[0] == y_test.shape[0]
