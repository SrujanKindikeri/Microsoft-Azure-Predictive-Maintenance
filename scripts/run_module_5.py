#!/usr/bin/env python
"""
run_module_5.py
---------------
Main executable for Module V — Model Training & Hyperparameter Tuning Using Pipeline.

Executes:
    1.  Load prepared dataset (``data/processed/modeling_dataset.csv``).
    2.  Separate features ``X`` and target ``y`` (preserving timestamps).
    3.  Create chronological train/test sets with a 24-hour purge gap.
    4.  Build Module IV preprocessing + classifier Pipelines.
    5.  Train and evaluate baseline pipelines.
    6.  Run GridSearchCV with ``PurgedChronologicalSplit`` across 4 classifiers.
    7.  Evaluate tuned pipelines on the untouched chronological test set.
    8.  Select the best model for predictive maintenance.
    9.  Save ``best_model.pkl``, metadata JSONs, and evaluation artifacts.
    10. Reload ``best_model.pkl`` independently and verify predictions.
    11. Generate ``reports/MODULE_5_MODEL_TRAINING.md``.

Usage:
    python scripts/run_module_5.py
    python scripts/run_module_5.py --cv-folds 3 --gap-hours 24 --scoring f1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so `src.*` imports work from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_trainer import ModelTrainer
from src.module_2.exceptions.custom_exception import (
    DataIngestionException,
    FileNotFoundCustomException,
    ProjectException,
    ValidationException,
)
from src.module_5.model_training import SUPPORTED_SCORING_METRICS
from src.utils.module5_logging import get_logger, log_exception, setup_module5_logging

setup_module5_logging(console_level=20)
logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI configuration for Module V."""
    parser = argparse.ArgumentParser(
        description="Module V — Model Training & Hyperparameter Tuning Using Pipeline"
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv",
        help="Path to prepared modeling CSV dataset.",
    )
    parser.add_argument("--cv-folds", type=int, default=3, help="Number of purged chronological CV folds.")
    parser.add_argument("--gap-hours", type=int, default=24, help="Purge gap in hours across train/val and train/test cutoffs.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Chronological holdout test fraction.")
    parser.add_argument(
        "--scoring",
        type=str,
        default="f1",
        choices=list(SUPPORTED_SCORING_METRICS),
        help="Primary GridSearchCV scoring metric.",
    )
    parser.add_argument(
        "--grid-mode",
        type=str,
        default="default",
        choices=["default", "full"],
        help="Use calibrated 'default' grids or expanded 'full' grids.",
    )
    parser.add_argument(
        "--param-grids-json",
        type=Path,
        default=None,
        help="Optional JSON file overriding parameter grids per model.",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for GridSearchCV.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility random seed.")
    return parser.parse_args(argv)


def write_module5_report(outcome: dict[str, Any], output_path: Path | None = None) -> Path:
    """Write ``reports/MODULE_5_MODEL_TRAINING.md`` with observed metrics and metadata."""
    report_path = output_path or (PROJECT_ROOT / "reports" / "MODULE_5_MODEL_TRAINING.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    sel = outcome["selection_result"]
    val = outcome["validation_info"]
    comp_df = outcome["comparison_df"]
    tuning = outcome["tuning_outcome"]
    best_name = sel["best_model_name"]
    best_metrics = sel["best_metrics"]
    best_params = tuning["best_params"].get(best_name, {})

    fold_lines = []
    for fs in val.get("cv_fold_summaries", []):
        fold_lines.append(
            f"| Fold {fs['fold']} | {fs['train_rows']:,} | `{fs['train_start']}` → `{fs['train_end']}` | "
            f"{fs['purged_rows']:,} | {fs['val_rows']:,} | `{fs['val_start']}` → `{fs['val_end']}` |"
        )
    folds_table = "\n".join(fold_lines)

    best_params_rows = "\n".join(
        f"| {name} | `{params}` | {tuning['cv_scores'][name]:.6f} | {tuning['fit_times'][name]:.2f}s |"
        for name, params in tuning["best_params"].items()
    )

    content = f"""# Module V — Model Training & Hyperparameter Tuning Report

## 1. What Module V Does
Module V trains, tunes, evaluates, and selects the production-candidate predictive maintenance classifier using scikit-learn `Pipeline` objects that bundle Module IV's `ColumnTransformer` preprocessing directly with each classifier.

## 2. Feature and Label Splitting
- **Target column:** `target` (`1` = machine failure within the next 24 hours, `0` = no failure).
- **Excluded non-feature columns:** `target`, `datetime`, `machineID`.
- **Feature matrix `X` (16 raw columns):** 15 numerical features (`volt`, `rotate`, `pressure`, `vibration`, 8 rolling 24h mean/std features, `error_count_24h`, `days_since_maint`, `age`) and 1 categorical feature (`model`).
- **Chronological split:** `train` = {val['train_rows']:,} rows (`{val['train_date_range'][0]}` → `{val['train_date_range'][1]}`), `test` = {val['test_rows']:,} rows (`{val['test_date_range'][0]}` → `{val['test_date_range'][1]}`), purged boundary = {val.get('purged_gap_rows', 0):,} rows (`gap_hours={val['gap_hours']}`).
- **Strict holdout:** The test set is never touched during `GridSearchCV` or model fitting.

## 3. Why `sklearn.pipeline.Pipeline` Is Used
Each candidate model is wrapped as `Pipeline([("preprocessor", ColumnTransformer), ("classifier", Estimator)])`:
- Guarantees `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are fit exclusively on each CV training fold—preventing cross-fold preprocessing leakage.
- Serializes preprocessing and classification together in `artifacts/module_5/best_model.pkl`, eliminating train/inference skew.

## 4. Selected Algorithms & Class Imbalance Handling
1. **Logistic Regression** (`class_weight="balanced"`)
2. **Decision Tree Classifier** (`class_weight="balanced"`)
3. **Random Forest Classifier** (`class_weight="balanced"`)
4. **Gradient Boosting Classifier** (sequential boosting over residual gradients; tuned via `learning_rate`, `n_estimators`, `max_depth`, `subsample`)

## 5. Model Evaluation Metrics
Because only ~2% of rows are failures, **accuracy alone is misleading**. Evaluation emphasizes failure-class **Precision**, **Recall**, **F1-score**, **ROC-AUC**, **PR-AUC (`average_precision`)**, **False Negatives (`fn`)**, and **False Positives (`fp`)**.

## 6. Why `GridSearchCV` Is Used
`GridSearchCV` exhaustively searches each algorithm's parameter grid using multi-metric scoring (`f1`, `average_precision`, `recall`, `precision`, `roc_auc`) with `refit="{val['scoring']}"`, recording every candidate's CV mean/std in `artifacts/module_5/results/tuning_results.csv`.

## 7. Chronological Cross-Validation (`PurgedChronologicalSplit`)
Standard `TimeSeriesSplit` slices by row index—which splits 100 machines sharing the same timestamp across train and validation folds and ignores label-window overlap. `PurgedChronologicalSplit` partitions **unique sorted timestamps** into expanding chronological folds (`n_splits={val['cv_folds']}`):

| Fold | Train Rows | Train Window | Purged Rows | Val Rows | Validation Window |
|---|---:|---|---:|---:|---|
{folds_table}

## 8. Why the 24-Hour Purge Gap Matters
Each observation's label covers failures in `[t, t + 24h]`. Removing `gap_hours={val['gap_hours']}` immediately prior to every validation fold and the final test cutoff ensures no training target window leaks failure events occurring in the validation or test periods.

## 9. Best Model Selection Criterion
Accuracy alone is never used to select the winner. Tuned models are ranked primarily by failure-class **F1-score** on the untouched chronological test set, breaking near-ties (`1e-4`) by higher **Recall** (fewer missed failures / lower `fn`), then **PR-AUC (`average_precision`)**, and **CV score**, alongside a transparent composite index (`0.50 * F1 + 0.30 * Recall + 0.20 * PR-AUC`).

## 10. Model Serialization & Loading
The winning pipeline is serialized to `artifacts/module_5/best_model.pkl` via `joblib.dump`, accompanied by `best_model_metadata.json` and `feature_metadata.json`. Reloading is verified with `load_best_model()` and `verify_saved_model()` using `joblib.load()`.

## 11. Actual Module V Results

### Tuned Hyperparameters & CV Scores ({val['scoring']})
| Model | Best Parameters | Best CV {val['scoring']} | GridSearch Time |
|---|---|---:|---:|
{best_params_rows}

### Baseline vs. Tuned Chronological Test Set Comparison
{comp_df.to_markdown(index=False)}

### Selected Best Model
- **Winner:** `{best_name}`
- **Best Hyperparameters:** `{best_params}`
- **Test Failure-Class F1:** `{best_metrics['f1_score']:.6f}`
- **Test Recall / Precision:** `{best_metrics['recall']:.6f}` / `{best_metrics['precision']:.6f}`
- **Test ROC-AUC / PR-AUC:** `{best_metrics['roc_auc']}` / `{best_metrics['average_precision']}`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `{best_metrics['confusion_matrix']}` (`FN={best_metrics['fn']}`, `FP={best_metrics['fp']}`)
- **Independent Reload Verification:** Passed on {outcome['verification']['n_samples']} test samples (`positive_predictions={outcome['verification']['positive_predictions']}`).

## 12. Limitations & Possible Improvements
- **Fleet overlap across time:** All 100 machines appear in both training and test windows; unseen-machine generalization should be assessed with machine-grouped temporal splits in future iterations.
- **Fixed `0.50` decision threshold:** Threshold optimization (precision-recall / maintenance cost curve) can further trade false alarms against missed failures.
- **Gradient Boosting calibration:** Adding class/sample weights or calibrated probabilities (`CalibratedClassifierCV`) and `HistGradientBoostingClassifier` could improve speed and probability calibration in future work.
"""
    report_path.write_text(content, encoding="utf-8")
    logger.info("Generated Module V report at %s", report_path)
    return report_path


def main(argv: list[str] | None = None) -> int:
    """Entry point for Module V pipeline execution."""
    args = parse_args(argv)
    logger.info("Starting Module V execution script…")
    exit_code = 0

    try:
        custom_grids: dict[str, dict[str, list[Any]]] | None = None
        if args.param_grids_json is not None:
            if not args.param_grids_json.is_file():
                raise FileNotFoundCustomException(
                    f"Parameter grid JSON not found: {args.param_grids_json}",
                    details={"path": str(args.param_grids_json)},
                )
            custom_grids = json.loads(args.param_grids_json.read_text(encoding="utf-8"))

        trainer = ModelTrainer(
            dataset_path=args.dataset_path,
            test_size=args.test_size,
            gap_hours=args.gap_hours,
            cv_folds=args.cv_folds,
            scoring=args.scoring,
            param_grids=custom_grids,
            use_full_grid=(args.grid_mode == "full"),
            n_jobs=args.n_jobs,
            random_state=args.random_state,
        )
        outcome = trainer.run()
        write_module5_report(outcome)

    except FileNotFoundCustomException as exc:
        logger.critical("Required file not found — cannot proceed.")
        log_exception(exc, context="run_module_5/FileNotFound")
        exit_code = 1
    except DataIngestionException as exc:
        logger.critical("Data ingestion failed — cannot proceed.")
        log_exception(exc, context="run_module_5/DataIngestion")
        exit_code = 1
    except ValidationException as exc:
        logger.critical("Validation error — cannot proceed.")
        log_exception(exc, context="run_module_5/Validation")
        exit_code = 1
    except ProjectException as exc:
        logger.critical("Project error during Module V execution.")
        log_exception(exc, context="run_module_5/ProjectException")
        exit_code = 1
    except Exception as exc:
        logger.critical("Unexpected error during Module V execution.")
        log_exception(exc, context="run_module_5/Unexpected")
        exit_code = 2
    finally:
        logger.info("MODULE V — Execution complete (exit_code=%d)", exit_code)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
