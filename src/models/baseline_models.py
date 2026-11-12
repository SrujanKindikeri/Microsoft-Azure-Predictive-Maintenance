"""
baseline_models.py
------------------
Baseline model training, evaluation, and lightweight experiment tracking
for Module III.

This module provides reusable functions for:
* Stratified train-test splitting.
* Instantiating a set of baseline classification models.
* Training and evaluating each model.
* Building a comparison table.
* Persisting experiment results to CSV and a human-readable Markdown summary.

No MLflow or external tracking server is used — results are recorded as
plain CSV / Markdown files under ``reports/module_3/``, which is sufficient
for baseline experimentation at this stage of the project.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.utils.common import get_logger, log_exception, save_dataframe
from src.module_2.exceptions.custom_exception import (
    ProjectException,
    ValidationException,
)

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
REPORTS_DIR: Path = PROJECT_ROOT / "reports" / "module_3"

MODELS_NEED_SCALING = {"Logistic Regression"}


# ── Train-test split ────────────────────────────────────────────────────────────

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform a stratified train-test split.

    Stratification preserves the class balance in both splits, which is
    essential for the heavily imbalanced PdM failure target.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float
        Fraction of data reserved for testing (default 0.2).
    random_state : int
        Reproducibility seed (default 42).
    stratify : pd.Series | None
        If None, stratify on *y* (default).  Pass an explicit Series to override.

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test)``

    Raises
    ------
    ValidationException
        If *X* and *y* have mismatched lengths.
    """
    from sklearn.model_selection import train_test_split

    if len(X) != len(y):
        raise ValidationException(
            "X and y must have the same number of rows.",
            details={"X_rows": len(X), "y_rows": len(y)},
        )

    if stratify is None:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    logger.info(
        "Train-test split — train: %s, test: %s (test_size=%.2f, random_state=%d, stratified=%s)",
        X_train.shape,
        X_test.shape,
        test_size,
        random_state,
        stratify is not None,
    )
    return X_train, X_test, y_train, y_test


# ── Model definitions ───────────────────────────────────────────────────────────

def get_classification_models(random_state: int = 42) -> dict[str, Any]:
    """
    Return a dict of baseline classification model instances.

    The models use ``class_weight='balanced'`` where supported so the
    heavily imbalanced target is handled without resampling.

    Parameters
    ----------
    random_state : int
        Reproducibility seed forwarded to each estimator.

    Returns
    -------
    dict[str, Any]
        Mapping model name -> unfitted estimator.
    """
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=10,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=50,
            max_depth=10,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=50,
            max_depth=3,
            random_state=random_state,
        ),
    }
    logger.info("Baseline models defined: %s", list(models.keys()))
    return models


# ── Training ───────────────────────────────────────────────────────────────────

def train_models(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """
    Train every model in *models* and return a dict of fitted estimators.

    Logistic Regression receives standardised features (fit on train only
    to prevent leakage).  Tree-based models are trained on raw features.

    Parameters
    ----------
    models : dict[str, Any]
        Mapping name -> unfitted estimator.
    X_train : pd.DataFrame
    y_train : pd.Series

    Returns
    -------
    dict[str, Any]
        Mapping name -> fitted estimator.
    """
    fitted: dict[str, Any] = {}

    # Fit the scaler once on training data for models that need it.
    scaler = StandardScaler()
    X_train_scaled = None

    for name, model in models.items():
        try:
            if name in MODELS_NEED_SCALING:
                if X_train_scaled is None:
                    X_train_scaled = scaler.fit_transform(X_train)
                model.fit(X_train_scaled, y_train)
            else:
                model.fit(X_train, y_train)
            fitted[name] = model
            logger.info("Trained %s successfully.", name)
        except Exception as exc:
            log_exception(exc, context=f"train_models/{name}")
            raise ProjectException(
                f"Failed to train model: {name}",
                cause=exc,
                details={"model": name},
            ) from exc

    # Stash the scaler alongside the Logistic Regression model for evaluation.
    fitted["__scaler__"] = scaler
    return fitted


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "",
    scaler: StandardScaler | None = None,
) -> dict[str, Any]:
    """
    Evaluate a single fitted model and return a metrics dict.

    Metrics computed (binary classification, positive class = failure):
    accuracy, precision, recall, F1, and ROC-AUC.

    Parameters
    ----------
    model : Any
        Fitted estimator with ``predict`` and optionally ``predict_proba``.
    X_test : pd.DataFrame
    y_test : pd.Series
    model_name : str
        Label used in the returned dict.
    scaler : StandardScaler | None
        If supplied (for Logistic Regression), *X_test* is scaled before
        prediction.

    Returns
    -------
    dict[str, Any]
        Keys: ``model_name``, ``accuracy``, ``precision``, ``recall``,
        ``f1_score``, ``roc_auc``, ``confusion_matrix``.
    """
    X_eval = X_test
    if scaler is not None:
        X_eval = scaler.transform(X_test)

    y_pred = model.predict(X_eval)

    # predict_proba is not guaranteed for all estimators.
    y_proba: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_eval)
        if proba.shape[1] == 2:
            y_proba = proba[:, 1]

    roc_auc: float | str = "N/A"
    if y_proba is not None:
        try:
            roc_auc = round(float(roc_auc_score(y_test, y_proba)), 6)
        except Exception:
            roc_auc = "N/A"

    cm = confusion_matrix(y_test, y_pred)

    result: dict[str, Any] = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    logger.info(
        "Evaluated %-20s — acc=%.4f, prec=%.4f, rec=%.4f, f1=%.4f, auc=%s",
        model_name,
        result["accuracy"],
        result["precision"],
        result["recall"],
        result["f1_score"],
        result["roc_auc"],
    )
    return result


def evaluate_models(
    fitted_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Evaluate all fitted models and return a dict of results.

    Parameters
    ----------
    fitted_models : dict[str, Any]
        Output of :func:`train_models` (includes the ``__scaler__`` key).
    X_test : pd.DataFrame
    y_test : pd.Series

    Returns
    -------
    dict[str, Any]
        Mapping model name -> metrics dict.
    """
    scaler = fitted_models.pop("__scaler__", None)
    results: dict[str, Any] = {}

    for name, model in fitted_models.items():
        sc = scaler if name in MODELS_NEED_SCALING else None
        results[name] = evaluate_model(model, X_test, y_test, model_name=name, scaler=sc)

    return results


# ── Comparison table ────────────────────────────────────────────────────────────

def compare_models(results: dict[str, Any]) -> pd.DataFrame:
    """
    Build a sorted comparison table from evaluation results.

    Parameters
    ----------
    results : dict[str, Any]
        Output of :func:`evaluate_models`.

    Returns
    -------
    pd.DataFrame
        One row per model, sorted by F1 score descending.
    """
    rows = []
    for name, metrics in results.items():
        row = {
            "model_name": metrics["model_name"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by F1 (primary), then recall (secondary).
    sort_col = "f1_score"
    if sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    logger.info("Comparison table built:\n%s", df.to_string(index=False))
    return df


# ── Experiment tracking ─────────────────────────────────────────────────────────

def save_experiment_results(
    results: dict[str, Any],
    dataset_name: str,
    random_state: int,
    output_path: str | Path | None = None,
) -> Path:
    """
    Append experiment results to a CSV file with experiment tracking metadata.

    Each model evaluation becomes one row with:
    ``experiment_id``, ``model_name``, ``dataset_name``, ``random_state``,
    ``accuracy``, ``precision``, ``recall``, ``f1_score``, ``roc_auc``,
    ``timestamp``.

    Parameters
    ----------
    results : dict[str, Any]
        Output of :func:`evaluate_models`.
    dataset_name : str
        Name of the dataset used.
    random_state : int
        Reproducibility seed.
    output_path : str | Path | None
        CSV path.  Defaults to ``reports/module_3/experiment_results.csv``.

    Returns
    -------
    Path
        Resolved path of the saved file.
    """
    if output_path is None:
        output_path = REPORTS_DIR / "experiment_results.csv"

    output_path = Path(output_path)
    experiment_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_rows = []
    for name, metrics in results.items():
        new_rows.append(
            {
                "experiment_id": experiment_id,
                "model_name": metrics["model_name"],
                "dataset_name": dataset_name,
                "random_state": random_state,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
                "timestamp": timestamp,
            }
        )

    new_df = pd.DataFrame(new_rows)

    # Append to existing CSV if present, otherwise create new.
    if output_path.exists():
        existing = pd.read_csv(output_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    save_dataframe(combined, output_path)
    logger.info("Experiment results saved to %s (%d rows).", output_path, len(combined))
    return output_path.resolve()


def generate_experiment_summary(
    results: dict[str, Any],
    comparison: pd.DataFrame,
    dataset_name: str,
    dataset_info: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """
    Generate a human-readable Markdown summary of the experiment.

    Parameters
    ----------
    results : dict[str, Any]
        Full evaluation results (output of :func:`evaluate_models`).
    comparison : pd.DataFrame
        Output of :func:`compare_models`.
    dataset_name : str
        Name of the dataset.
    dataset_info : dict[str, Any] | None
        Optional dataset metadata for inclusion in the summary.
    output_path : str | Path | None
        Markdown path.  Defaults to ``reports/module_3/experiment_summary.md``.

    Returns
    -------
    Path
        Resolved path of the saved file.
    """
    if output_path is None:
        output_path = REPORTS_DIR / "experiment_summary.md"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_row = comparison.iloc[0] if len(comparison) > 0 else None
    best_name = best_row["model_name"] if best_row is not None else "N/A"

    lines: list[str] = []
    lines.append("# Module III — Experiment Summary\n")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"**Dataset:** {dataset_name}\n")

    if dataset_info:
        lines.append("## Dataset Details\n")
        for key, info in dataset_info.items():
            shape = info.get("shape", "?") if isinstance(info, dict) else "?"
            lines.append(f"- **{key}:** shape {shape}")
        lines.append("")

    lines.append("## Model Comparison\n")
    lines.append(comparison.to_markdown(index=False))
    lines.append("")

    lines.append("## Confusion Matrices\n")
    for name, metrics in results.items():
        cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        lines.append(f"### {name}\n")
        lines.append("```")
        lines.append(f"  [[TN={cm[0][0]:>6}, FP={cm[0][1]:>6}],")
        lines.append(f"   [FN={cm[1][0]:>6}, TP={cm[1][1]:>6}]]")
        lines.append("```\n")

    lines.append("## Best Baseline Model\n")
    if best_row is not None:
        lines.append(f"**{best_name}** — selected by highest F1 score.\n")
        lines.append(f"- Accuracy:  {best_row['accuracy']}")
        lines.append(f"- Precision: {best_row['precision']}")
        lines.append(f"- Recall:    {best_row['recall']}")
        lines.append(f"- F1 Score:  {best_row['f1_score']}")
        lines.append(f"- ROC-AUC:   {best_row['roc_auc']}\n")
    else:
        lines.append("No models were evaluated.\n")

    lines.append("## Notes\n")
    lines.append("- **Recall** is the most important metric for predictive")
    lines.append("  maintenance because a missed failure (false negative)")
    lines.append("  is far more costly than a false alarm (false positive).")
    lines.append("- ``class_weight='balanced'`` is used where supported to")
    lines.append("  address the class imbalance (~2% positive).")
    lines.append("- No hyperparameter tuning (GridSearchCV) is performed at")
    lines.append("  this stage — that is reserved for Module IV.\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Experiment summary saved to %s.", output_path)
    return output_path.resolve()


# ── Full pipeline ──────────────────────────────────────────────────────────────

def run_baseline_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "PdM_modelling_dataset",
    random_state: int = 42,
    test_size: float = 0.2,
    sample_size: int | None = None,
    save_results: bool = True,
    results_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run the complete baseline experiment pipeline.

    Steps:
    1. (Optional) sample the data for faster experimentation.
    2. Stratified train-test split.
    3. Instantiate baseline models.
    4. Train all models.
    5. Evaluate all models.
    6. Build comparison table.
    7. (Optional) save results and summary.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target.
    dataset_name : str
        Label recorded in experiment tracking.
    random_state : int
        Reproducibility seed.
    test_size : float
        Test fraction.
    sample_size : int | None
        If set, randomly sample this many rows (stratified) before splitting.
        Useful for faster notebook iteration.
    save_results : bool
        Whether to persist results to disk.
    results_path : str | Path | None
        Override for the results CSV path.
    summary_path : str | Path | None
        Override for the summary Markdown path.

    Returns
    -------
    dict[str, Any]
        Keys: ``comparison`` (DataFrame), ``results`` (dict),
        ``X_train``, ``X_test``, ``y_train``, ``y_test``,
        ``best_model`` (str).
    """
    logger.info("=" * 60)
    logger.info("Starting baseline experiments — dataset: %s", dataset_name)
    logger.info("Initial data shape: X=%s, y=%s", X.shape, y.shape)

    # Optional stratified sampling for faster iteration.
    if sample_size is not None and sample_size < len(X):
        from sklearn.model_selection import train_test_split as _tts

        X, _, y, _ = _tts(
            X,
            y,
            train_size=sample_size,
            random_state=random_state,
            stratify=y,
        )
        logger.info("Sampled %d rows (stratified) for experimentation.", sample_size)

    # 1. Split.
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )

    # 2. Define models.
    models = get_classification_models(random_state=random_state)

    # 3. Train.
    fitted = train_models(models, X_train, y_train)

    # 4. Evaluate.
    results = evaluate_models(fitted, X_test, y_test)

    # 5. Compare.
    comparison = compare_models(results)
    best_model = comparison.iloc[0]["model_name"] if len(comparison) > 0 else "N/A"
    logger.info("Best baseline model (by F1): %s", best_model)

    # 6. Save.
    if save_results:
        try:
            save_experiment_results(results, dataset_name, random_state, results_path)
            generate_experiment_summary(results, comparison, dataset_name, output_path=summary_path)
        except Exception as exc:
            log_exception(exc, context="run_baseline_experiments/save")

    logger.info("Baseline experiments complete.")
    logger.info("=" * 60)

    return {
        "comparison": comparison,
        "results": results,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "best_model": best_model,
    }
