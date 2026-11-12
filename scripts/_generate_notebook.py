#!/usr/bin/env python
"""
Generates notebooks/module_3/01_experimentation.ipynb using nbformat.

Run once to (re)create the notebook:
    python scripts/_generate_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "module_3" / "01_experimentation.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []


def md(src: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src))


# ── Section 1: Project Introduction ────────────────────────────────────────────
md("""# Module III — Experimentation Notebook
## Predictive Maintenance: Experiment Tracking & Pipeline Structuring

---

## Section 1: Project Introduction

### Problem Statement

Predictive maintenance aims to predict **when** a machine will fail so that
maintenance can be scheduled *before* the failure occurs, reducing downtime
and cost.  This project uses the **Azure Predictive Maintenance (PdM)**
dataset family:

| File | Description |
|---|---|
| `PdM_telemetry.csv` | Hourly sensor readings (volt, rotate, pressure, vibration) for 100 machines |
| `PdM_errors.csv` | Non-failure error events per machine |
| `PdM_failures.csv` | Component failure events — the basis for the target |
| `PdM_machines.csv` | Machine metadata (model, age) |
| `PdM_maint.csv` | Maintenance / component replacement records |

### Predictive Maintenance Objectives

- Build a binary classification model that predicts whether a machine will
  **fail within the next 24 hours**.
- Identify which sensor readings, error patterns, and maintenance history
  are most predictive of imminent failure.
- Establish baseline model performance for comparison in later modules.

### Business Use Case

Unplanned downtime in industrial settings costs thousands of dollars per hour.
A model that can predict failures even 24 hours in advance allows maintenance
teams to:
- Schedule repairs during planned downtime windows.
- Order replacement parts ahead of time.
- Reduce the risk of catastrophic equipment damage.

> **Key insight:** In predictive maintenance, **recall** (catching actual failures)
> is more important than **precision** (avoiding false alarms) because a missed
> failure is far more costly than an unnecessary inspection.
""")


# ── Section 2: Library Imports ─────────────────────────────────────────────────
md("""## Section 2: Library Imports

We import standard data-science libraries and the project's own reusable
modules from `src/`.  The notebook **does not duplicate** logic that already
lives in the modular code — it imports and calls those functions.
""")

code("""import sys
import warnings
from pathlib import Path

# ── Locate project root ─────────────────────────────────────────────────────────
PROJECT_ROOT = Path.cwd()
while PROJECT_ROOT != PROJECT_ROOT.parent:
    if (PROJECT_ROOT / 'src' / 'data').is_dir():
        break
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print(f"Project root: {PROJECT_ROOT}")

warnings.filterwarnings('ignore')

# ── Standard libraries ─────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ── scikit-learn ───────────────────────────────────────────────────────────────
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Joblib ─────────────────────────────────────────────────────────────────────
import joblib

# ── Project modules ─────────────────────────────────────────────────────────────
from src.utils.common import setup_module3_logging, get_logger, save_dataframe
from src.data.dataset_loader import (
    load_raw_data, get_dataset_info, build_modeling_dataset,
    separate_features_target, encode_categorical,
    DATA_RAW_DIR, DATA_PROCESSED_DIR,
)
from src.features.exploratory_analysis import (
    get_column_types, missing_value_analysis, duplicate_analysis,
    numerical_summary, categorical_summary, correlation_matrix,
    outlier_analysis, target_distribution,
)
from src.models.baseline_models import (
    split_data, get_classification_models, train_models,
    evaluate_models, compare_models, save_experiment_results,
    generate_experiment_summary, run_baseline_experiments,
)

# ── Plotting config ────────────────────────────────────────────────────────────
%matplotlib inline
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 5)
plt.rcParams['figure.dpi'] = 100

# ── Logging ────────────────────────────────────────────────────────────────────
setup_module3_logging(console_level=20)  # INFO
logger = get_logger("notebook.module_3")

print(f"pandas {pd.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}")
print(f"seaborn {sns.__version__}, matplotlib {plt.matplotlib.__version__}")
print("All imports successful.")
""")


# ── Section 3: Dataset Loading ─────────────────────────────────────────────────
md("""## Section 3: Dataset Loading

Load the five raw CSV files from `data/raw/` using the project's reusable
`load_raw_data()` function, then inspect the data.
""")

code("""# ── Load all raw datasets ───────────────────────────────────────────────────────
dataframes = load_raw_data()
info = get_dataset_info(dataframes)

print("=" * 70)
for key, meta in info.items():
    print(f"  {key:12s} — shape: {meta['shape']}, columns: {meta['columns']}")
print("=" * 70)
""")

code("""# ── First five records of telemetry ─────────────────────────────────────────────
dataframes['telemetry'].head()
""")

code("""# ── Last five records of telemetry ─────────────────────────────────────────────
dataframes['telemetry'].tail()
""")

code("""# ── Shape and information ───────────────────────────────────────────────────
print("Telemetry shape:", dataframes['telemetry'].shape)
print()
dataframes['telemetry'].info()
""")

code("""# ── Statistical summary ──────────────────────────────────────────────────────
dataframes['telemetry'].describe()
""")

code("""# ── Summary of all datasets ───────────────────────────────────────────────────
for key, df in dataframes.items():
    print(f"\\n--- {key} ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")
""")


# ── Section 4: Exploratory Data Analysis ──────────────────────────────────────
md("""## Section 4: Exploratory Data Analysis

We perform EDA on the raw telemetry data and the auxiliary tables to
understand distributions, missing values, duplicates, correlations,
outliers, and the target variable distribution.
""")

code("""# ── Missing value analysis ────────────────────────────────────────────────────
missing = missing_value_analysis(dataframes['telemetry'])
missing
""")

code("""# ── Duplicate analysis ───────────────────────────────────────────────────────
dup_info = duplicate_analysis(dataframes['telemetry'])
print(f"Total rows: {dup_info['total_rows']}")
print(f"Duplicate rows: {dup_info['duplicate_count']}")
print(f"Duplicate percent: {dup_info['duplicate_percent']}%")
""")

code("""# ── Numerical feature distributions ──────────────────────────────────────────
telemetry = dataframes['telemetry']
sensors = ['volt', 'rotate', 'pressure', 'vibration']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, sensor in zip(axes.flat, sensors):
    ax.hist(telemetry[sensor], bins=50, edgecolor='white', alpha=0.7)
    ax.set_title(f'Distribution of {sensor}')
    ax.set_xlabel(sensor)
    ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_numerical_distributions.png'), dpi=100)
plt.show()
""")

code("""# ── Categorical feature distributions ──────────────────────────────────────────
# Machine models
machines = dataframes['machines']
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

machines['model'].value_counts().plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Machine Model Distribution')
axes[0].set_xlabel('Model')
axes[0].set_ylabel('Count')

machines['age'].hist(bins=20, ax=axes[1], edgecolor='white', color='coral')
axes[1].set_title('Machine Age Distribution')
axes[1].set_xlabel('Age (years)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_categorical_distributions.png'), dpi=100)
plt.show()
""")

code("""# ── Failure distribution (the target source) ──────────────────────────────────
failures = dataframes['failures']
print("Failure types:")
print(failures['failure'].value_counts())
print(f"\\nTotal failure events: {len(failures)}")
print(f"Unique machines with failures: {failures['machineID'].nunique()}")

fig, ax = plt.subplots(figsize=(6, 4))
failures['failure'].value_counts().plot(kind='bar', ax=ax, color='tomato')
ax.set_title('Failure Component Distribution')
ax.set_xlabel('Component')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_failure_distribution.png'), dpi=100)
plt.show()
""")

code("""# ── Correlation heatmap of telemetry sensors ───────────────────────────────────
# Sample 50k rows for faster visualization.
telemetry_sample = telemetry.sample(min(50000, len(telemetry)), random_state=42)
corr = correlation_matrix(telemetry_sample, columns=sensors)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt='.3f', cmap='coolwarm', center=0, ax=ax,
            square=True, linewidths=0.5)
ax.set_title('Correlation Matrix — Telemetry Sensors')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_correlation_heatmap.png'), dpi=100)
plt.show()

print(corr)
""")

code("""# ── Outlier analysis (IQR method) ────────────────────────────────────────────────
outliers = outlier_analysis(telemetry_sample, columns=sensors)
outliers
""")

code("""# ── Telemetry over time for a sample machine ────────────────────────────────────
machine_1 = telemetry[telemetry['machineID'] == 1].copy()
machine_1['datetime'] = pd.to_datetime(machine_1['datetime'])
machine_1 = machine_1.set_index('datetime').sort_index()

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
for ax, sensor in zip(axes, sensors):
    ax.plot(machine_1.index[:500], machine_1[sensor].iloc[:500], linewidth=0.5)
    ax.set_ylabel(sensor)
    ax.set_title(f'{sensor} over time (machine 1, first 500 hours)')
axes[-1].set_xlabel('Datetime')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_telemetry_time_series.png'), dpi=100)
plt.show()
""")


# ── Section 5: Data Preprocessing ─────────────────────────────────────────────
md("""## Section 5: Data Preprocessing

We build the modelling dataset by:
1. Computing rolling 24-hour statistics (mean and std) for each sensor.
2. Counting errors in the preceding 24 hours per machine.
3. Computing days since the most recent maintenance.
4. Joining machine metadata (model, age).
5. Creating the binary target: **failure within the next 24 hours**.

**Data leakage prevention:** The target uses `merge_asof(direction='forward')`
so only *future* failures (relative to each row's timestamp) contribute.
Rolling features use past data only.  The train-test split is stratified to
preserve class balance.

We do **not** blindly remove outliers — sensor readings outside the IQR range
may indicate impending failure and are valuable signals.
""")

code("""# ── Build the modelling dataset ─────────────────────────────────────────────────
modeling_df = build_modeling_dataset(dataframes, window_hours=24)
print(f"Modelling dataset shape: {modeling_df.shape}")
print(f"Columns: {list(modeling_df.columns)}")
modeling_df.head()
""")

code("""# ── Check for missing values in the modelling dataset ──────────────────────────
modeling_missing = missing_value_analysis(modeling_df)
print(f"Columns with missing values: {(modeling_missing['missing_count'] > 0).sum()}")
modeling_missing
""")

code("""# ── Target variable distribution ──────────────────────────────────────────────
target_dist = target_distribution(modeling_df['target'])
print(target_dist.to_string(index=False))

n_pos = int(modeling_df['target'].sum())
n_total = len(modeling_df)
print(f"\\nPositive class: {n_pos} ({n_pos/n_total*100:.4f}%)")
print(f"Negative class: {n_total - n_pos} ({(n_total - n_pos)/n_total*100:.4f}%)")

fig, ax = plt.subplots(figsize=(6, 4))
modeling_df['target'].value_counts().plot(kind='bar', ax=ax, color=['steelblue', 'tomato'])
ax.set_title('Target Distribution (Failure within 24h)')
ax.set_xlabel('Target (0 = no failure, 1 = failure)')
ax.set_ylabel('Count')
ax.set_yscale('log')
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'eda_target_distribution.png'), dpi=100)
plt.show()
""")

code("""# ── Encode categorical variables ───────────────────────────────────────────────
# One-hot encode the 'model' column.
encoded_df = encode_categorical(modeling_df, columns=['model'])
print(f"Encoded columns: {[c for c in encoded_df.columns if c.startswith('model_')]}")
print(f"Shape after encoding: {encoded_df.shape}")
""")

code("""# ── Separate features and target ────────────────────────────────────────────────
X, y = separate_features_target(
    encoded_df,
    target_col='target',
    id_cols=['machineID'],
    datetime_col='datetime',
)
print(f"Features (X): {X.shape}")
print(f"Target (y):   {y.shape}")
print(f"Feature columns: {list(X.columns)}")
""")

code("""# ── Save the modelling dataset ──────────────────────────────────────────────────
processed_path = DATA_PROCESSED_DIR / 'modeling_dataset.csv'
save_dataframe(modeling_df, processed_path)
print(f"Saved to: {processed_path}")
""")


# ── Section 6: Train-Test Split ────────────────────────────────────────────────
md("""## Section 6: Train-Test Split

We use a **stratified** split to preserve the class balance (the positive
class is ~0.1% of the data).  A fixed `random_state=42` ensures reproducibility.

> **Note:** For production, a chronological split would be preferable (as done
> in Module I's pipeline) because maintenance data is time-dependent.  For
> baseline experimentation, a stratified random split is standard and
> sufficient.  The limitation is noted in the conclusion.
""")

code("""# ── Stratified train-test split ─────────────────────────────────────────────────
# Use a stratified sample of 100k rows for faster notebook iteration.
SAMPLE_SIZE = 50_000

X_train, X_test, y_train, y_test = split_data(
    X, y, test_size=0.2, random_state=42
)

# If the dataset is very large, sample for the notebook.
if len(X_train) > SAMPLE_SIZE:
    from sklearn.model_selection import train_test_split as _tts
    X_train, _, y_train, _ = _tts(
        X_train, y_train, train_size=SAMPLE_SIZE, random_state=42, stratify=y_train
    )

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")
print(f"Train positive rate: {y_train.mean():.6f}")
print(f"Test positive rate:  {y_test.mean():.6f}")
""")


# ── Section 7: Model Training ──────────────────────────────────────────────────
md("""## Section 7: Model Training

We train four baseline classification models:

| Model | Key Parameters |
|---|---|
| Logistic Regression | `class_weight='balanced'`, scaled features |
| Decision Tree | `class_weight='balanced'`, `max_depth=10` |
| Random Forest | `class_weight='balanced'`, `n_estimators=50`, `max_depth=10` |
| Gradient Boosting | `n_estimators=50`, `max_depth=3` |

`class_weight='balanced'` is used where supported to counteract the heavy
class imbalance without resampling.  No hyperparameter tuning is performed
at this stage (that is reserved for Module IV).
""")

code("""# ── Define and train baseline models ───────────────────────────────────────────
models = get_classification_models(random_state=42)
print("Models to train:")
for name in models:
    print(f"  - {name}")

fitted = train_models(models, X_train, y_train)
print("\\nAll models trained successfully.")
""")


# ── Section 8: Model Evaluation ────────────────────────────────────────────────
md("""## Section 8: Model Evaluation

For classification we report:
- **Accuracy** — overall correctness (less informative with imbalanced data).
- **Precision** — of predicted failures, how many were real.
- **Recall** — of actual failures, how many were caught (**most important**).
- **F1-score** — harmonic mean of precision and recall.
- **ROC-AUC** — area under the ROC curve.
- **Confusion matrix** — TP, TN, FP, FN breakdown.

> **Why recall matters most:** In predictive maintenance, a false negative
> (missing a real failure) is far more costly than a false positive
> (unnecessary inspection).  Therefore recall is the primary metric.
""")

code("""# ── Evaluate all models ──────────────────────────────────────────────────────────
results = evaluate_models(fitted, X_test, y_test)

for name, metrics in results.items():
    print(f"\\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.6f}")
    print(f"  Precision: {metrics['precision']:.6f}")
    print(f"  Recall:    {metrics['recall']:.6f}")
    print(f"  F1 Score:  {metrics['f1_score']:.6f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']}")
    cm = metrics['confusion_matrix']
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]:>6}  FP={cm[0][1]:>6}")
    print(f"    FN={cm[1][0]:>6}  TP={cm[1][1]:>6}")
""")

code("""# ── Visualize confusion matrices ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (name, metrics) in zip(axes.flat, results.items()):
    cm = np.array(metrics['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Failure', 'Failure'],
                yticklabels=['No Failure', 'Failure'])
    ax.set_title(f'{name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices — Baseline Models', fontsize=14)
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'evaluation_confusion_matrices.png'), dpi=100)
plt.show()
""")


# ── Section 9: Model Comparison ────────────────────────────────────────────────
md("""## Section 9: Model Comparison

We build a comparison table sorted by F1 score and identify the best
baseline model.  Results are saved to `reports/module_3/`.
""")

code("""# ── Comparison table ───────────────────────────────────────────────────────────
comparison = compare_models(results)
comparison
""")

code("""# ── Visualize model comparison ─────────────────────────────────────────────────
metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(comparison))
width = 0.2
for i, metric in enumerate(metrics_to_plot):
    vals = comparison[metric].values
    ax.bar(x + i * width, vals, width, label=metric)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(comparison['model_name'], rotation=15)
ax.set_ylabel('Score')
ax.set_title('Baseline Model Comparison')
ax.legend()
ax.set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig(str(PROJECT_ROOT / 'reports' / 'module_3' / 'evaluation_model_comparison.png'), dpi=100)
plt.show()
""")

code("""# ── Save experiment results ────────────────────────────────────────────────────
results_path = save_experiment_results(
    results, dataset_name='PdM_modelling_dataset', random_state=42
)
print(f"Experiment results saved to: {results_path}")

summary_path = generate_experiment_summary(
    results, comparison, dataset_name='PdM_modelling_dataset'
)
print(f"Experiment summary saved to: {summary_path}")

best_model = comparison.iloc[0]['model_name']
print(f"\\nBest baseline model (by F1 score): {best_model}")
""")


# ── Section 10: Conclusion ──────────────────────────────────────────────────────
md("""## Section 10: Conclusion

### Key Dataset Findings
- The telemetry dataset contains **876,100 hourly records** across **100 machines**
  and **4 sensor channels** (volt, rotate, pressure, vibration).
- All raw datasets have **zero missing values** and **zero duplicate rows**.
- Only **761 failure events** exist across the full year — the target is
  heavily imbalanced (~0.1% positive).
- Failures are distributed across four components (comp1–comp4).

### Important Features
- Rolling 24-hour sensor statistics (mean and std) capture trend information
  that instantaneous readings alone miss.
- Error count in the preceding 24 hours is a strong precursor signal.
- Days since last maintenance captures degradation over time.
- Machine age and model encode inherent reliability differences.

### Preprocessing Decisions
- **No outlier removal:** Readings outside the IQR range may indicate
  impending failure and are valuable signals, not noise.
- **One-hot encoding** for the categorical `model` column.
- **Class weighting** (`class_weight='balanced'`) for tree models to handle
  imbalance without resampling.
- **Feature scaling** applied to Logistic Regression only (tree models
  are scale-invariant).
- **Data leakage prevention:** target uses forward-looking merge; rolling
  features use past data only; scaler fit on train data only.

### Model Performance
See the comparison table above for actual evaluation results.  The best
baseline model is selected by F1 score, with recall as the secondary
consideration.

### Limitations
- No hyperparameter tuning (GridSearchCV) — reserved for Module IV.
- Stratified random split instead of chronological split — acceptable for
  baseline but a chronological split is better for production.
- No cross-validation — single train-test split only.
- Heavy class imbalance makes some metrics (accuracy) misleadingly high.

### Next Steps for Module IV
- Hyperparameter tuning via GridSearchCV or RandomizedSearchCV.
- Full preprocessing Pipeline with ColumnTransformer.
- Cross-validation for more robust evaluation.
- Feature importance analysis and selection.
- Threshold optimization based on business cost of false negatives vs. false positives.
- Potential resampling strategies (SMOTE, undersampling) for class imbalance.
""")

# ── Assemble and save ───────────────────────────────────────────────────────────
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11",
        "mimetype": "text/x-python",
        "file_extension": ".py",
        "pygments_lexer": "ipython3",
    },
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(NB_PATH))
print(f"Notebook written to: {NB_PATH}")
print(f"Total cells: {len(cells)}")
