"""
model_selection.py
------------------
Best-model selection, complete pipeline serialization, metadata persistence,
and independent reload/prediction verification for Module V.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.data_transformation import DataTransformation
from src.module_2.exceptions.custom_exception import (
    FileNotFoundCustomException,
    ProjectException,
    ValidationException,
)
from src.utils.module5_logging import get_logger, log_exception

logger = get_logger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MODULE_5_ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts" / "module_5"


def _slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def select_best_model(
    tuned_results: dict[str, dict[str, Any]],
    tuned_models: dict[str, Pipeline],
    cv_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Select the best tuned model for predictive maintenance.

    Selection never uses accuracy alone. Candidates are ranked by:
    1. Failure-class ``f1_score`` on the untouched chronological test set
       (rounded to 4 decimals for near-tie detection).
    2. Failure-class ``recall`` (fewer missed failures / lower ``fn``).
    3. ``average_precision`` (PR-AUC) and ``roc_auc``.
    4. Cross-validation score ``cv_score``.

    Also records a transparent weighted composite score:
    ``0.50 * f1_score + 0.30 * recall + 0.20 * average_precision``.
    """
    if not tuned_results or not tuned_models:
        raise ValidationException("Cannot select best model from empty evaluation results.")

    ranked: list[tuple[tuple[float, float, int, float, float], str, float]] = []
    for name, m in tuned_results.items():
        if name not in tuned_models:
            continue
        f1 = float(m.get("f1_score", 0.0))
        rec = float(m.get("recall", 0.0))
        ap = float(m.get("average_precision") or 0.0)
        cv_val = float(cv_scores.get(name, m.get("cv_score") or 0.0)) if cv_scores else float(m.get("cv_score") or 0.0)
        fn = int(m.get("fn", 0))
        composite = round(0.50 * f1 + 0.30 * rec + 0.20 * ap, 6)
        sort_key = (round(f1, 4), rec, -fn, ap, cv_val)
        ranked.append((sort_key, name, composite))

    if not ranked:
        raise ValidationException("No matching tuned models found for selection.")

    ranked.sort(key=lambda item: item[0], reverse=True)
    _, best_name, best_composite = ranked[0]
    best_model = tuned_models[best_name]
    best_metrics = tuned_results[best_name]

    rationale = (
        f"Selected '{best_name}' based on failure-class F1={best_metrics['f1_score']:.6f}, "
        f"recall={best_metrics['recall']:.6f} (FN={best_metrics['fn']}), "
        f"precision={best_metrics['precision']:.6f}, PR-AUC={best_metrics.get('average_precision')}, "
        f"ROC-AUC={best_metrics.get('roc_auc')}, composite={best_composite:.6f}."
    )
    logger.info("Best model selection: %s", rationale)

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "best_metrics": best_metrics,
        "composite_score": best_composite,
        "selection_rationale": rationale,
        "ranking": [
            {"model_name": name, "composite_score": comp, "f1_score": tuned_results[name]["f1_score"], "recall": tuned_results[name]["recall"], "fn": tuned_results[name]["fn"]}
            for _, name, comp in ranked
        ],
    }


def _validate_fitted_pipeline(model: Any, model_name: str) -> None:
    """Verify ``model`` is a fitted sklearn Pipeline with preprocessor + classifier."""
    if not isinstance(model, Pipeline):
        raise ValidationException(
            f"Model '{model_name}' must be an sklearn Pipeline bundling preprocessing and classifier.",
            details={"actual_type": type(model).__name__},
        )
    if "preprocessor" not in model.named_steps or "classifier" not in model.named_steps:
        raise ValidationException(
            f"Pipeline '{model_name}' must contain 'preprocessor' and 'classifier' steps.",
            details={"steps": list(model.named_steps.keys())},
        )
    pre = model.named_steps["preprocessor"]
    if not hasattr(pre, "transformers_"):
        raise ValidationException(
            f"Preprocessor inside '{model_name}' pipeline is not fitted.",
        )


def save_best_model_artifacts(
    selection_result: dict[str, Any],
    tuned_models: dict[str, Pipeline],
    best_params: dict[str, dict[str, Any]],
    cv_scores: dict[str, float],
    data_transformation: DataTransformation,
    validation_info: dict[str, Any],
    artifacts_dir: str | Path | None = None,
) -> dict[str, Path]:
    """
    Persist ``best_model.pkl``, individual tuned pipelines,
    ``best_model_metadata.json``, and ``feature_metadata.json``.
    """
    base_dir = Path(artifacts_dir) if artifacts_dir is not None else MODULE_5_ARTIFACTS_DIR
    models_dir = base_dir / "models"
    base_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    best_name: str = selection_result["best_model_name"]
    best_model: Pipeline = selection_result["best_model"]
    best_metrics: dict[str, Any] = selection_result["best_metrics"]

    _validate_fitted_pipeline(best_model, best_name)

    saved_paths: dict[str, Path] = {}

    # Save each tuned pipeline cleanly.
    for name, pipe in tuned_models.items():
        _validate_fitted_pipeline(pipe, name)
        m_path = models_dir / f"{_slugify(name)}.pkl"
        joblib.dump(pipe, m_path)
        saved_paths[f"model_{_slugify(name)}"] = m_path

    # Save the selected best model pipeline.
    best_model_path = base_dir / "best_model.pkl"
    joblib.dump(best_model, best_model_path)
    saved_paths["best_model"] = best_model_path

    # Extract transformed feature names from the fitted preprocessor inside best_model.
    fitted_pre = best_model.named_steps["preprocessor"]
    try:
        transformed_names = list(fitted_pre.get_feature_names_out())
    except Exception:
        transformed_names = list(data_transformation.transformed_feature_names)

    expected_cols = list(
        data_transformation.expected_input_cols
        or (data_transformation.numerical_cols + data_transformation.categorical_cols)
    )

    feature_metadata = {
        "numerical_features": list(data_transformation.numerical_cols),
        "categorical_features": list(data_transformation.categorical_cols),
        "expected_input_columns": expected_cols,
        "transformed_feature_names": transformed_names,
        "n_input_features": len(expected_cols),
        "n_transformed_features": len(transformed_names),
        "target_col": validation_info.get("target_col", "target"),
        "excluded_columns": list(validation_info.get("excluded_columns", ["machineID", "datetime", "target"])),
    }
    feature_meta_path = base_dir / "feature_metadata.json"
    feature_meta_path.write_text(json.dumps(feature_metadata, indent=2), encoding="utf-8")
    saved_paths["feature_metadata"] = feature_meta_path

    test_metrics_summary = {
        k: best_metrics[k]
        for k in (
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision",
            "tn",
            "fp",
            "fn",
            "tp",
            "confusion_matrix",
        )
    }

    best_metadata = {
        "best_model_name": best_name,
        "best_hyperparameters": best_params.get(best_name, {}),
        "cv_score": cv_scores.get(best_name),
        "cv_scoring_metric": validation_info.get("scoring", "f1"),
        "composite_selection_score": selection_result["composite_score"],
        "selection_rationale": selection_result["selection_rationale"],
        "ranking": selection_result["ranking"],
        "test_metrics": test_metrics_summary,
        "training_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "feature_names_order": expected_cols,
        "target_definition": "Binary: 1 if machine fails within next 24 hours, 0 otherwise",
        "validation_strategy": validation_info,
    }
    best_meta_path = base_dir / "best_model_metadata.json"
    best_meta_path.write_text(json.dumps(best_metadata, indent=2, default=str), encoding="utf-8")
    saved_paths["best_model_metadata"] = best_meta_path

    logger.info("Saved best model pipeline to %s and metadata to %s", best_model_path, best_meta_path)
    return saved_paths


def load_best_model(path: str | Path | None = None) -> Pipeline:
    """Load and validate a serialized Module V Pipeline from disk."""
    model_path = Path(path) if path is not None else (MODULE_5_ARTIFACTS_DIR / "best_model.pkl")
    if not model_path.exists():
        raise FileNotFoundCustomException(
            f"Best model file not found: {model_path}",
            details={"path": str(model_path)},
        )
    try:
        model = joblib.load(model_path)
        _validate_fitted_pipeline(model, model_path.name)
        logger.info("Loaded best model pipeline from %s", model_path)
        return model
    except (ValidationException, FileNotFoundCustomException):
        raise
    except Exception as exc:
        log_exception(exc, context="load_best_model")
        raise ProjectException(
            f"Failed to load model pipeline from {model_path}.",
            cause=exc,
            details={"path": str(model_path)},
        ) from exc


def verify_saved_model(
    model_path: str | Path,
    sample_X: pd.DataFrame,
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Reload ``best_model.pkl``, validate input schema, and generate predictions.
    """
    if sample_X is None or sample_X.empty:
        raise ValidationException("sample_X must be a non-empty DataFrame for model verification.")

    if expected_columns is not None:
        missing = [c for c in expected_columns if c not in sample_X.columns]
        unexpected = [c for c in sample_X.columns if c not in set(expected_columns)]
        if missing or unexpected:
            raise ValidationException(
                "Input feature columns do not match expected model schema.",
                details={
                    "missing_columns": missing,
                    "unexpected_columns": unexpected,
                    "expected_columns": expected_columns,
                },
            )
        sample_aligned = sample_X[expected_columns]
    else:
        sample_aligned = sample_X

    loaded_model = load_best_model(model_path)
    preds = loaded_model.predict(sample_aligned)

    proba_pos: np.ndarray | None = None
    if hasattr(loaded_model, "predict_proba"):
        proba_pos = loaded_model.predict_proba(sample_aligned)[:, 1]

    if len(preds) != len(sample_aligned):
        raise ValidationException(
            "Prediction length mismatch during model verification.",
            details={"expected": len(sample_aligned), "actual": len(preds)},
        )

    logger.info(
        "Verified saved model %s on %d samples (predicted positives=%d).",
        model_path,
        len(sample_aligned),
        int(np.sum(preds == 1)),
    )
    return {
        "n_samples": len(sample_aligned),
        "predictions": preds,
        "probabilities": proba_pos,
        "positive_predictions": int(np.sum(preds == 1)),
    }
