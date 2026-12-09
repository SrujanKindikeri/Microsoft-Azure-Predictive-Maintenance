"""
model_evaluation.py
-------------------
Evaluation, comparison, and artifact reporting for Module V pipelines.

Computes imbalanced-classification metrics (precision, recall, F1, ROC-AUC,
PR-AUC / average precision, false negatives, false positives, confusion
matrices, and classification reports) on the untouched chronological test set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.module_2.exceptions.custom_exception import (
    ProjectException,
    ValidationException,
)
from src.utils.module5_logging import get_logger, log_exception

logger = get_logger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = PROJECT_ROOT / "artifacts" / "module_5" / "results"


def _slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def evaluate_pipeline(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    model_name: str,
    stage: str = "tuned",
    cv_score: float | None = None,
) -> dict[str, Any]:
    """
    Evaluate a fitted pipeline on ``X_test, y_test`` without mutating it.
    """
    if X_test is None or len(X_test) == 0:
        raise ValidationException(
            "X_test must not be empty during evaluation.",
            details={"model_name": model_name},
        )
    if len(X_test) != len(y_test):
        raise ValidationException(
            "X_test and y_test must have the same number of rows.",
            details={"X_test_rows": len(X_test), "y_test_rows": len(y_test)},
        )

    try:
        y_true = np.asarray(y_test)
        y_pred = model.predict(X_test)

        y_score: np.ndarray | None = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                y_score = proba[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)

        roc_auc: float | None = None
        avg_precision: float | None = None
        if y_score is not None and len(np.unique(y_true)) == 2:
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 6)
            avg_precision = round(float(average_precision_score(y_true, y_score)), 6)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        report_dict = classification_report(
            y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_true, y_pred, labels=[0, 1], digits=4, zero_division=0
        )

        metrics: dict[str, Any] = {
            "model_name": model_name,
            "stage": stage,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
            "roc_auc": roc_auc,
            "average_precision": avg_precision,
            "cv_score": round(float(cv_score), 6) if cv_score is not None else None,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "confusion_matrix": cm.tolist(),
            "classification_report_dict": report_dict,
            "classification_report_text": report_text,
        }

        logger.info(
            "[%s] %-20s — acc=%.4f, prec=%.4f, rec=%.4f, f1=%.4f, auc=%s, ap=%s, FN=%d, FP=%d",
            stage,
            model_name,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
            f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
            f"{avg_precision:.4f}" if avg_precision is not None else "N/A",
            fn,
            fp,
        )
        return metrics
    except ValidationException:
        raise
    except Exception as exc:
        log_exception(exc, context=f"evaluate_pipeline/{model_name}")
        raise ProjectException(
            f"Evaluation failed for {model_name}.",
            cause=exc,
            details={"model_name": model_name, "stage": stage},
        ) from exc


def evaluate_all_pipelines(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    stage: str = "tuned",
    cv_scores: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate every pipeline in ``models`` without mutating the dictionary."""
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        cv_val = cv_scores.get(name) if cv_scores else None
        results[name] = evaluate_pipeline(
            model=model,
            X_test=X_test,
            y_test=y_test,
            model_name=name,
            stage=stage,
            cv_score=cv_val,
        )
    return results


def build_comparison_dataframe(
    baseline_results: dict[str, dict[str, Any]] | None = None,
    tuned_results: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """
    Build a structured comparison table sorted by failure-class F1, recall,
    and average precision (never by accuracy alone).
    """
    rows: list[dict[str, Any]] = []
    for source in (baseline_results, tuned_results):
        if not source:
            continue
        for _, m in source.items():
            rows.append(
                {
                    "model_name": m["model_name"],
                    "stage": m["stage"],
                    "cv_score": m.get("cv_score"),
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1_score": m["f1_score"],
                    "roc_auc": m.get("roc_auc"),
                    "average_precision": m.get("average_precision"),
                    "tn": m["tn"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tp": m["tp"],
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["stage", "f1_score", "recall", "average_precision"],
            ascending=[False, False, False, False],
            na_position="last",
        ).reset_index(drop=True)
    return df


def _save_evaluation_plots(
    tuned_results: dict[str, dict[str, Any]],
    results_dir: Path,
    cm_dir: Path,
) -> dict[str, Path]:
    """Generate comparison bar chart and confusion-matrix grid plots."""
    plot_paths: dict[str, Path] = {}
    if not tuned_results:
        return plot_paths

    names = list(tuned_results.keys())
    metrics_to_plot = ["precision", "recall", "f1_score", "roc_auc", "average_precision"]
    x = np.arange(len(names))
    width = 0.15

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, metric in enumerate(metrics_to_plot):
        vals = [tuned_results[n].get(metric) or 0.0 for n in names]
        ax.bar(x + (i - 2) * width, vals, width=width, label=metric.replace("_", " ").title())
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Module V Tuned Models — Chronological Test Set Comparison")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    comp_plot = results_dir / "model_comparison.png"
    fig.savefig(comp_plot, dpi=150)
    plt.close(fig)
    plot_paths["comparison_plot"] = comp_plot

    n_models = len(names)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, name in enumerate(names):
        ax_cm = axes_flat[idx]
        cm = np.asarray(tuned_results[name]["confusion_matrix"])
        im = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_title(f"{name} (F1={tuned_results[name]['f1_score']:.4f})")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred 0", "Pred 1"])
        ax_cm.set_yticklabels(["Actual 0", "Actual 1"])
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > thresh else "black"
                ax_cm.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color)
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    for extra_ax in axes_flat[n_models:]:
        extra_ax.axis("off")

    fig.suptitle("Module V Tuned Models — Confusion Matrices", fontsize=13)
    fig.tight_layout()
    cm_plot = cm_dir / "all_confusion_matrices.png"
    fig.savefig(cm_plot, dpi=150)
    plt.close(fig)
    plot_paths["confusion_matrices_plot"] = cm_plot

    return plot_paths


def save_evaluation_artifacts(
    comparison_df: pd.DataFrame,
    tuning_results_df: pd.DataFrame,
    tuned_results: dict[str, dict[str, Any]],
    baseline_results: dict[str, dict[str, Any]] | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Path]:
    """
    Save comparison CSVs, tuning CV results, confusion matrices,
    classification reports, and summary plots under ``artifacts/module_5/results/``.
    """
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    cm_dir = out_dir / "confusion_matrices"
    cr_dir = out_dir / "classification_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)
    cr_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    comparison_path = out_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    saved_paths["model_comparison"] = comparison_path

    tuning_path = out_dir / "tuning_results.csv"
    tuning_results_df.to_csv(tuning_path, index=False)
    saved_paths["tuning_results"] = tuning_path

    for stage_label, res_dict in (("tuned", tuned_results), ("baseline", baseline_results or {})):
        for name, metrics in res_dict.items():
            slug = f"{_slugify(name)}_{stage_label}"
            cm_path = cm_dir / f"{slug}_confusion_matrix.json"
            cm_payload = {
                "model_name": name,
                "stage": stage_label,
                "confusion_matrix": metrics["confusion_matrix"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
            }
            cm_path.write_text(json.dumps(cm_payload, indent=2), encoding="utf-8")

            cr_txt_path = cr_dir / f"{slug}_classification_report.txt"
            cr_txt_path.write_text(metrics["classification_report_text"], encoding="utf-8")

            cr_json_path = cr_dir / f"{slug}_classification_report.json"
            cr_json_path.write_text(
                json.dumps(metrics["classification_report_dict"], indent=2),
                encoding="utf-8",
            )

    plot_paths = _save_evaluation_plots(tuned_results, out_dir, cm_dir)
    saved_paths.update(plot_paths)

    logger.info("Saved Module V evaluation artifacts to %s", out_dir)
    return saved_paths
