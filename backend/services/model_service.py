"""
model_service.py
----------------
Serves actual Module V evaluation metrics, confusion matrices, tuning results,
selection rationale, and real ROC / Precision-Recall curves computed from the
saved Module V pipelines on the untouched chronological test set.
"""

from __future__ import annotations

import json
from threading import RLock
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from utils.config import (
    BEST_MODEL_META_PATH,
    DATA_INTERIM_DIR,
    FEATURE_METADATA_PATH,
    M5_MODELS_DIR,
    M5_RESULTS_DIR,
    get_backend_logger,
)

logger = get_backend_logger("services.model_service")


def _downsample_curve(x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 60) -> list[tuple[float, float]]:
    if len(x_vals) <= max_points:
        indices = np.arange(len(x_vals))
    else:
        indices = np.unique(np.linspace(0, len(x_vals) - 1, max_points, dtype=int))
    return [(round(float(x_vals[i]), 5), round(float(y_vals[i]), 5)) for i in indices]


class ModelService:
    """Cached reader for Module V performance artifacts and real evaluation curves."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._cached_payload: dict[str, Any] | None = None

    def clear_cache(self) -> None:
        with self._lock:
            self._cached_payload = None

    def get_model_performance(self) -> dict[str, Any]:
        with self._lock:
            if self._cached_payload is not None:
                return self._cached_payload

            if not BEST_MODEL_META_PATH.is_file():
                raise FileNotFoundError("Module V best_model_metadata.json is missing.")

            best_meta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))

            comp_path = M5_RESULTS_DIR / "model_comparison.csv"
            comparison: list[dict[str, Any]] = []
            if comp_path.is_file():
                comp_df = pd.read_csv(comp_path)
                comp_df = comp_df.where(pd.notna(comp_df), None)
                for row in comp_df.to_dict(orient="records"):
                    comparison.append(
                        {
                            k: (None if pd.isna(v) else v) if isinstance(v, float) else v
                            for k, v in row.items()
                        }
                    )

            tuning_path = M5_RESULTS_DIR / "tuning_results.csv"
            tuning_summary: list[dict[str, Any]] = []
            if tuning_path.is_file():
                t_df = pd.read_csv(tuning_path)
                best_rows = t_df[t_df["is_best"] == True]  # noqa: E712
                for row in best_rows.to_dict(orient="records"):
                    tuning_summary.append(
                        {
                            k: (None if pd.isna(v) else v) if isinstance(v, float) else v
                            for k, v in row.items()
                        }
                    )

            cm_dir = M5_RESULTS_DIR / "confusion_matrices"
            confusion_matrices: dict[str, Any] = {}
            if cm_dir.is_dir():
                for cm_file in sorted(cm_dir.glob("*_tuned_confusion_matrix.json")):
                    payload = json.loads(cm_file.read_text(encoding="utf-8"))
                    confusion_matrices[payload["model_name"]] = payload

            roc_curves: dict[str, list[dict[str, float]]] = {}
            pr_curves: dict[str, list[dict[str, float]]] = {}
            curves_available = False

            test_csv = DATA_INTERIM_DIR / "test.csv"
            if test_csv.is_file() and FEATURE_METADATA_PATH.is_file() and M5_MODELS_DIR.is_dir():
                try:
                    fmeta = json.loads(FEATURE_METADATA_PATH.read_text(encoding="utf-8"))
                    feature_cols = fmeta["expected_input_columns"]
                    test_df = pd.read_csv(test_csv)
                    X_test = test_df[feature_cols]
                    y_test = test_df["target"].to_numpy()

                    model_files = {
                        "Random Forest": M5_MODELS_DIR / "random_forest.pkl",
                        "Gradient Boosting": M5_MODELS_DIR / "gradient_boosting.pkl",
                        "Decision Tree": M5_MODELS_DIR / "decision_tree.pkl",
                        "Logistic Regression": M5_MODELS_DIR / "logistic_regression.pkl",
                    }
                    for m_name, m_path in model_files.items():
                        if not m_path.is_file():
                            continue
                        pipe = joblib.load(m_path)
                        if not hasattr(pipe, "predict_proba"):
                            continue
                        scores = pipe.predict_proba(X_test)[:, 1]
                        fpr, tpr, _ = roc_curve(y_test, scores)
                        prec, rec, _ = precision_recall_curve(y_test, scores)

                        roc_curves[m_name] = [
                            {"fpr": fp_v, "tpr": tp_v}
                            for fp_v, tp_v in _downsample_curve(fpr, tpr, max_points=60)
                        ]
                        pr_curves[m_name] = [
                            {"recall": r_v, "precision": p_v}
                            for r_v, p_v in _downsample_curve(rec[::-1], prec[::-1], max_points=60)
                        ]

                    curves_available = bool(roc_curves and pr_curves)
                    logger.info("Computed real ROC & PR curves for %d models.", len(roc_curves))
                except Exception as exc:
                    logger.warning("Could not compute ROC/PR curves from test.csv: %s", exc)
                    curves_available = False

            payload = {
                "best_model_name": best_meta["best_model_name"],
                "best_hyperparameters": best_meta.get("best_hyperparameters", {}),
                "selection_rationale": best_meta.get("selection_rationale", ""),
                "validation_strategy": best_meta.get("validation_strategy", {}),
                "comparison": comparison,
                "confusion_matrices": confusion_matrices,
                "tuning_summary": tuning_summary,
                "curves_available": curves_available,
                "roc_curves": roc_curves,
                "pr_curves": pr_curves,
            }
            self._cached_payload = payload
            return payload


model_service = ModelService()
