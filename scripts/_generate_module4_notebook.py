#!/usr/bin/env python
"""
Generates notebooks/module_4/01_data_ingestion_transformation.ipynb using nbformat.

Run once to (re)create the notebook:
    python scripts/_generate_module4_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "module_4" / "01_data_ingestion_transformation.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []


def md(src: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src))


# ── Section 1: Introduction ─────────────────────────────────────────────────────
md("""# Module IV — Data Ingestion and Data Transformation Using Pipeline

## Predictive Maintenance: Data Ingestion, Train-Test Split & Transformation

---

## Section 1: Introduction to Data Ingestion

### What is Data Ingestion?

Data ingestion is the process of **loading, validating, and preparing** raw data
for downstream machine learning tasks. In a production ML pipeline, this is
the first critical step — if the data is wrong, everything built on top of it
will be wrong too.

### Why it Matters

- **Reproducibility:** A well-defined ingestion step ensures the same data
  enters the pipeline every time, regardless of who runs it.
- **Validation:** Catching structural issues (missing columns, empty datasets,
  wrong types) early prevents silent failures later.
- **Separation of concerns:** Ingestion, transformation, and modeling are
  separate steps so each can be tested and modified independently.

### Module IV Scope

This notebook demonstrates the Module IV syllabus:

1. **Data ingestion** from the modelling dataset produced in Module III.
2. **Train-test splitting** with stratification to preserve class balance.
3. **Saving intermediate files** to `data/interim/` and artifacts.
4. **Transformation logic** using Scikit-learn Pipelines.
5. **Numerical and categorical features** handled separately.
6. **ColumnTransformer** to combine the two pipelines.
7. **Saving the transformation object** (`preprocessor.pkl`) for reuse.

> **Key principle:** The preprocessor is **fit only on training data** to
> prevent data leakage. Test data is transformed using the fitted training
> transformer — never fit separately.
""")


# ── Section 2: Library Imports ──────────────────────────────────────────────────
md("""## Section 2: Library Imports and Setup

We import the project's reusable Module IV modules from `src/` — the notebook
calls these functions rather than duplicating the implementation.
""")

code("""import sys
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

# ── Standard libraries ─────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import joblib
import json

# ── scikit-learn ───────────────────────────────────────────────────────────────
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# ── Project modules (Module IV) ────────────────────────────────────────────────
from src.utils.module4_logging import setup_module4_logging, get_logger
from src.data.data_ingestion import DataIngestion
from src.features.data_transformation import DataTransformation, load_preprocessor

# ── Logging ────────────────────────────────────────────────────────────────────
setup_module4_logging(console_level=20)  # INFO
logger = get_logger("notebook.module_4")

print(f"pandas {pd.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}")
print("All imports successful.")
""")


# ── Section 3: Dataset Loading ──────────────────────────────────────────────────
md("""## Section 3: Dataset Loading

We load the **modelling dataset** produced by Module III
(`data/processed/modeling_dataset.csv`). This dataset was built at the
machine-hour level from the five raw Azure PdM tables and contains:

| Column Group | Columns |
|---|---|
| Identifiers | `datetime`, `machineID` |
| Raw sensors | `volt`, `rotate`, `pressure`, `vibration` |
| Rolling 24h stats | `*_mean_24h`, `*_std_24h` (8 columns) |
| Error count | `error_count_24h` |
| Maintenance | `days_since_maint` |
| Machine metadata | `model` (categorical), `age` |
| **Target** | `target` (1 = failure within 24h, 0 = no failure) |

The `DataIngestion` class handles loading and validation.
""")

code("""# ── Create the DataIngestion instance ──────────────────────────────────────────
ingestion = DataIngestion(
    dataset_path=PROJECT_ROOT / 'data' / 'processed' / 'modeling_dataset.csv',
    target_col='target',
    id_cols=['machineID'],
    datetime_col='datetime',
    test_size=0.2,
    random_state=42,
    stratify=True,
)

# ── Load the data ─────────────────────────────────────────────────────────────
df = ingestion.load_data()
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
df.head()
""")

code("""# ── Data types ──────────────────────────────────────────────────────────────────
print("Data types:")
print(df.dtypes)
print(f"\\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
""")


# ── Section 4: Dataset Validation ───────────────────────────────────────────────
md("""## Section 4: Dataset Validation

Before splitting or transforming, we validate that the dataset:
- Is **non-empty** (has rows).
- Contains the **target column**.
- Has no unexpected structural issues.

Missing values are reported (informational) — the transformation pipelines
will handle any that exist via `SimpleImputer`.
""")

code("""# ── Validate the dataset ────────────────────────────────────────────────────────
ingestion.validate_dataset(df)
print("✓ Dataset validation passed.")
""")

code("""# ── Missing value summary ───────────────────────────────────────────────────────
missing = df.isnull().sum()
n_cols_missing = (missing > 0).sum()
print(f"Columns with missing values: {n_cols_missing}")
if n_cols_missing > 0:
    print(missing[missing > 0])
else:
    print("No missing values detected.")
""")

code("""# ── Target distribution ─────────────────────────────────────────────────────────
print("Target distribution:")
print(df['target'].value_counts())
print(f"\\nPositive rate: {df['target'].mean():.6f} ({df['target'].sum()} / {len(df)})")
""")


# ── Section 5: Feature-Target Separation ───────────────────────────────────────
md("""## Section 5: Feature-Target Separation

We separate the dataset into:
- **X** — feature matrix (excludes `target`, `datetime`, and `machineID`).
- **y** — target vector (the `target` column).

The `datetime` and `machineID` columns are excluded because:
- `datetime` is a timestamp, not a predictive feature.
- `machineID` is an identifier — including it would let the model memorize
  specific machines rather than learning general patterns.
""")

code("""# ── Separate features and target ───────────────────────────────────────────────
X, y = ingestion.separate_features_target(df)
print(f"Features (X): {X.shape}")
print(f"Target (y):   {y.shape}")
print(f"\\nFeature columns ({len(X.columns)}):")
for i, col in enumerate(X.columns):
    print(f"  {i+1:2d}. {col} ({X[col].dtype})")
""")


# ── Section 6: Train-Test Splitting ─────────────────────────────────────────────
md("""## Section 6: Train-Test Splitting

We use `sklearn.model_selection.train_test_split` with:
- **Test size:** 20%
- **Random state:** 42 (for reproducibility)
- **Stratification:** on the target variable — critical because the positive
  class is only ~2% of the data. Without stratification, the test set might
  accidentally contain very few or zero positive examples.

The split is performed **before** any transformation to prevent data leakage.
""")

code("""# ── Perform the stratified split ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = ingestion.split_data(X, y)

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")
print(f"\\nTrain positive rate: {y_train.mean():.6f}")
print(f"Test positive rate:  {y_test.mean():.6f}")
""")

code("""# ── Verify no index overlap (no data leakage) ──────────────────────────────────
train_idx = set(X_train.index)
test_idx = set(X_test.index)
overlap = train_idx & test_idx
print(f"Index overlap between train and test: {len(overlap)} rows")
assert len(overlap) == 0, "Data leakage detected!"
print("✓ No data leakage — train and test indices are disjoint.")
""")


# ── Section 7: Save Train-Test Splits ───────────────────────────────────────────
md("""## Section 7: Saving Intermediate Files

The train and test splits are saved to `data/interim/` as CSV files.
Split metadata is saved to `artifacts/module_4/` as JSON.

This follows the project convention:
- `data/raw/` — original raw datasets (Module I/III).
- `data/interim/` — intermediate files (train/test splits).
- `data/processed/` — fully processed modelling dataset (Module III).
- `artifacts/module_4/` — Module IV artifacts and metadata.
""")

code("""# ── Save the splits ──────────────────────────────────────────────────────────────
saved_paths = ingestion.save_splits(X_train, X_test, y_train, y_test)
print("Saved files:")
for name, path in saved_paths.items():
    print(f"  {name}: {path}")
""")

code("""# ── Verify saved files ──────────────────────────────────────────────────────────
train_loaded = pd.read_csv(saved_paths['train'])
test_loaded = pd.read_csv(saved_paths['test'])
print(f"Train loaded: {train_loaded.shape}")
print(f"Test loaded:  {test_loaded.shape}")
print(f"\\nTrain target distribution:\\n{train_loaded['target'].value_counts()}")
print(f"\\nTest target distribution:\\n{test_loaded['target'].value_counts()}")
""")


# ── Section 8: Numerical Preprocessing ─────────────────────────────────────────
md("""## Section 8: Numerical Preprocessing Pipeline

The **numerical pipeline** handles:
1. **Missing values** — `SimpleImputer(strategy="median")` fills NaN with the
   column median (robust to outliers, unlike the mean).
2. **Scaling** — `StandardScaler()` standardizes features to zero mean and
   unit variance, which helps convergence for linear models.

We build the pipeline using `sklearn.pipeline.Pipeline` so the two steps
are always applied together in the correct order.
""")

code("""# ── Identify numerical columns ──────────────────────────────────────────────────
transformer = DataTransformation(
    numerical_strategy='median',
    categorical_strategy='most_frequent',
    scale_numerical=True,
)

numerical_cols, categorical_cols = transformer.identify_column_types(X_train)
print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
""")

code("""# ── Build and inspect the numerical pipeline ───────────────────────────────────
num_pipeline = transformer.build_numerical_pipeline()
print("Numerical pipeline steps:")
for name, step in num_pipeline.steps:
    print(f"  {name}: {step}")
""")

code("""# ── Demonstrate the numerical pipeline on a sample ───────────────────────────────
# Fit on training data, transform a small sample.
sample_num = X_train[numerical_cols].head(100)
sample_num.loc[0, numerical_cols[0]] = np.nan  # inject a missing value
result_num = num_pipeline.fit_transform(sample_num)
print(f"Input shape:  {sample_num.shape}")
print(f"Output shape: {result_num.shape}")
print(f"Has NaN in output: {np.isnan(result_num).any()}")
print(f"Mean (should be ~0 after scaling): {result_num.mean(axis=0)[:4]}")
print(f"Std  (should be ~1 after scaling): {result_num.std(axis=0)[:4]}")
""")


# ── Section 9: Categorical Preprocessing ───────────────────────────────────────
md("""## Section 9: Categorical Preprocessing Pipeline

The **categorical pipeline** handles:
1. **Missing values** — `SimpleImputer(strategy="most_frequent")` fills NaN
   with the most common category.
2. **Encoding** — `OneHotEncoder(handle_unknown="ignore")` converts each
   category into a binary column. `handle_unknown="ignore"` ensures that
   categories not seen during `fit` (but present during `transform`/prediction)
   are safely ignored instead of raising an error.

This is critical for production models that may encounter new machine models
or error types not present in the training data.
""")

code("""# ── Build and inspect the categorical pipeline ───────────────────────────────────
cat_pipeline = transformer.build_categorical_pipeline()
print("Categorical pipeline steps:")
for name, step in cat_pipeline.steps:
    print(f"  {name}: {step}")
""")

code("""# ── Demonstrate the categorical pipeline ────────────────────────────────────────
if categorical_cols:
    sample_cat = X_train[categorical_cols].head(100).copy()
    sample_cat.loc[0, categorical_cols[0]] = np.nan  # inject a missing value
    result_cat = cat_pipeline.fit_transform(sample_cat)
    print(f"Input shape:  {sample_cat.shape}")
    print(f"Output shape: {result_cat.shape}")
    print(f"Number of one-hot columns: {result_cat.shape[1]}")
    
    # Show the categories learned.
    ohe = cat_pipeline.named_steps['onehot']
    for col, cats in zip(categorical_cols, ohe.categories_):
        print(f"  {col}: {list(cats)}")
else:
    print("No categorical columns found in this dataset.")
""")


# ── Section 10: ColumnTransformer ───────────────────────────────────────────────
md("""## Section 10: ColumnTransformer — Combining Pipelines

The `ColumnTransformer` applies the numerical pipeline to numerical columns
and the categorical pipeline to categorical columns, then concatenates the
results. This ensures each column type receives the appropriate preprocessing.

### Anti-Leakage Pattern

1. **Fit** the `ColumnTransformer` on `X_train` **only**.
2. **Transform** both `X_train` and `X_test` using the fitted transformer.

The transformer never sees test data during `fit`, so no information from the
test set leaks into the training process.
""")

code("""# ── Build the ColumnTransformer ──────────────────────────────────────────────────
preprocessor = transformer.build_preprocessor()
print("ColumnTransformer configuration:")
print(preprocessor)
""")

code("""# ── Fit on training data ONLY, then transform both splits ─────────────────────────
X_train_transformed, X_test_transformed = transformer.fit_transform(X_train, X_test)

print(f"X_train_transformed: {X_train_transformed.shape}")
print(f"X_test_transformed:  {X_test_transformed.shape}")
print(f"\\nTransformed feature names ({len(transformer.transformed_feature_names)}):")
for i, name in enumerate(transformer.transformed_feature_names):
    print(f"  {i+1:2d}. {name}")
""")

code("""# ── Verify no NaN in transformed data ────────────────────────────────────────────
print(f"NaN in X_train_transformed: {np.isnan(X_train_transformed).sum()}")
print(f"NaN in X_test_transformed:  {np.isnan(X_test_transformed).sum()}")
assert np.isnan(X_train_transformed).sum() == 0
assert np.isnan(X_test_transformed).sum() == 0
print("✓ No NaN values in transformed data.")
""")


# ── Section 11: Saving Preprocessing Objects ───────────────────────────────────
md("""## Section 11: Saving Preprocessing Objects and Artifacts

All Module IV artifacts are saved to `artifacts/module_4/`:

| File | Description |
|---|---|
| `preprocessor.pkl` | Fitted ColumnTransformer (saved with joblib) |
| `X_train_transformed.npy` | Transformed training features (NumPy array) |
| `X_test_transformed.npy` | Transformed test features (NumPy array) |
| `y_train.npy` | Training target vector |
| `y_test.npy` | Test target vector |
| `feature_metadata.json` | Feature names, types, dimensions, config |
| `split_metadata.json` | Train-test split parameters and distributions |

The `preprocessor.pkl` can be loaded by Module V / VI to apply the exact same
transformation to new data — ensuring consistency between training and
inference.
""")

code("""# ── Save all artifacts ───────────────────────────────────────────────────────────
artifact_paths = transformer.save_artifacts(
    X_train_transformed, X_test_transformed, y_train, y_test
)
print("Saved artifacts:")
for name, path in artifact_paths.items():
    print(f"  {name}: {path}")
""")

code("""# ── Load and verify the preprocessor ────────────────────────────────────────────
loaded_preprocessor = load_preprocessor(artifact_paths['preprocessor'])
print(f"Loaded preprocessor type: {type(loaded_preprocessor).__name__}")

# Verify it produces the same output on the test set.
loaded_test_t = loaded_preprocessor.transform(X_test)
print(f"Loaded transform shape: {loaded_test_t.shape}")
print(f"Matches original: {np.allclose(loaded_test_t, X_test_transformed)}")
""")

code("""# ── Display feature metadata ───────────────────────────────────────────────────
metadata_path = PROJECT_ROOT / 'artifacts' / 'module_4' / 'feature_metadata.json'
with open(metadata_path, 'r') as f:
    metadata = json.load(f)

print("Feature Metadata:")
print(f"  Numerical features:      {metadata['n_numerical_features']}")
print(f"  Categorical features:    {metadata['n_categorical_features']}")
print(f"  Transformed features:     {metadata['n_transformed_features']}")
print(f"  X_train_transformed dims: {metadata['dataset_dimensions']['X_train_transformed']}")
print(f"  X_test_transformed dims:  {metadata['dataset_dimensions']['X_test_transformed']}")
print(f"\\nNumerical pipeline config: {metadata['numerical_pipeline']}")
print(f"Categorical pipeline config: {metadata['categorical_pipeline']}")
""")


# ── Section 12: Final Observations ─────────────────────────────────────────────
md("""## Section 12: Final Observations

### Summary of What Was Done

1. **Data Ingestion** — Loaded the Module III modelling dataset
   (`modeling_dataset.csv`, 873,800 rows × 19 columns) with validation checks.

2. **Train-Test Split** — Created a stratified 80/20 split with `random_state=42`.
   Stratification preserved the ~2% positive class rate in both splits.

3. **Numerical Pipeline** — `SimpleImputer(median)` + `StandardScaler()`.
   Handles missing values and standardizes features to zero mean / unit variance.

4. **Categorical Pipeline** — `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`.
   Safely encodes the `model` column and handles unseen categories at prediction time.

5. **ColumnTransformer** — Combined both pipelines, fit on training data only,
   and transformed both train and test sets without data leakage.

6. **Artifact Saving** — Saved the fitted preprocessor, transformed arrays,
   target vectors, and comprehensive metadata to `artifacts/module_4/`.

### Key Design Decisions

- **Median imputation** (not mean) for numerical features — robust to outliers
  in sensor readings.
- **Stratified split** — essential for the heavily imbalanced target (~2% positive).
- **`handle_unknown="ignore"`** in OneHotEncoder — prevents crashes when the
  model encounters new machine models in production.
- **Fit on train only** — the most important anti-leakage rule. The preprocessor
  never touches test data during fitting.
- **Exclusion of `machineID` and `datetime`** from features — identifiers and
  timestamps are not predictive features and would cause overfitting.

### Saved Artifacts

The following files are ready for Module V (model training) and Module VI
(model deployment):

```
artifacts/module_4/
├── preprocessor.pkl          # Fitted ColumnTransformer
├── X_train_transformed.npy   # Transformed training features
├── X_test_transformed.npy    # Transformed test features
├── y_train.npy               # Training target
├── y_test.npy                # Test target
├── feature_metadata.json     # Feature names and config
└── split_metadata.json       # Split parameters

data/interim/
├── train.csv                 # Raw train split (pre-transformation)
└── test.csv                  # Raw test split (pre-transformation)
```

### Next Steps (Module V)

- Load `preprocessor.pkl` and the `.npy` arrays.
- Train competing models (Logistic Regression, Random Forest, Gradient Boosting).
- Use GridSearchCV for hyperparameter tuning.
- Evaluate with cross-validation and select the best model.
- Do NOT refit the preprocessor — reuse the saved one for consistency.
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
