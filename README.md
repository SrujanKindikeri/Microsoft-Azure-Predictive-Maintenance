# Predictive Maintenance ML Project

Production-style end-to-end Predictive Maintenance project based on the Azure PdM dataset family shown in the supplied image:

- `PdM_telemetry`
- `PdM_errors`
- `PdM_failures`
- `PdM_machines`
- `PdM_maint`

## Syllabus coverage

### Module I — Project Environment Setup
- End-to-end Industry ML project
- Environment and pipeline setup
- `venv` and Conda
- Dependency management
- Data loading and validation
- Feature engineering
- Model training and evaluation
- Standard ML project folder structure
- GitHub and version control

### Module II — Logging, Exception Handling & Git Essentials
- `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
- File logging
- Custom exceptions
- Structured `try/except`
- `git init`, `clone`, `commit`, `push`, `pull`
- `.gitignore`
- Branching and merging
- GitHub Actions CI

<<<<<<< HEAD
### Module III — Experiment Tracking & Pipeline Structuring
- Notebook-based prototyping advantages
- Complete experimentation notebook (`notebooks/module_3/01_experimentation.ipynb`)
- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Baseline model training and evaluation
- Model comparison and experiment tracking
- Modular pipeline design (`src/data`, `src/features`, `src/models`, `src/utils`)

### Module IV — Data Ingestion and Data Transformation Using Pipeline
- Data ingestion from CSV with validation (`src/data/data_ingestion.py`)
- Train-test splitting with stratification (`data/interim/train.csv`, `test.csv`)
- Saving intermediate files in `artifacts/module_4/`
- Scikit-learn Pipelines for numerical and categorical features
- `SimpleImputer` + `StandardScaler` for numerical features
- `SimpleImputer` + `OneHotEncoder` for categorical features
- `ColumnTransformer` to combine pipelines (`src/features/data_transformation.py`)
- Saving the transformation object (`preprocessor.pkl`)
- Notebook (`notebooks/module_4/01_data_ingestion_transformation.ipynb`)

=======
>>>>>>> d3104492073dbc8081a4c818a9a28c3105debcfe
## 1. Dataset setup

Put the real dataset files in:

```text
data/raw/
```

Recommended names:

```text
PdM_telemetry.csv
PdM_errors.csv
PdM_failures.csv
PdM_machines.csv
PdM_maint.csv
```

The loader also accepts common variations such as `telemetry.csv`, `errors.csv`, `failures.csv`, `machines.csv`, and `maintenance.csv`, and supports CSV, Excel and Parquet.

**Important:** the supplied image showed the dataset filenames, not the actual data rows. The ZIP therefore does not contain fake or invented data. Add your real datasets to `data/raw/`.

## 2. Python venv

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Conda

```bash
conda env create -f environment.yml
conda activate pdm-maintenance
```

## 4. Run the full ML pipeline

After copying the five datasets into `data/raw/`:

```bash
python scripts/run_pipeline.py
```

The pipeline performs:

1. Load datasets
2. Validate schema
3. Build time-aware features
4. Create the 24-hour failure target
5. Chronological train/validation/test split
6. Train Random Forest model
7. Evaluate the model
8. Save model and metrics
9. Save test predictions

Generated files:

```text
data/processed/features.csv
data/processed/test_features.csv
artifacts/model.joblib
artifacts/feature_columns.json
artifacts/metrics.json
artifacts/test_predictions.csv
logs/pipeline.log
```

## 5. Individual commands

```bash
python scripts/validate_data.py
python scripts/build_features.py
python scripts/train.py
python scripts/evaluate.py
python scripts/predict.py
```

## 6. API

Start:

```bash
uvicorn src.api.app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

The API exposes:

- `GET /health`
- `POST /predict`

## 7. ML problem

The model predicts whether a machine will fail within the next 24 hours.

Features include:

- voltage
- rotation
- pressure
- vibration
- rolling telemetry statistics
- error frequency
- maintenance frequency
- hours since maintenance
- machine age
- machine model
- hour/day/month features

The split is chronological rather than random because maintenance data is time-dependent.

## 8. Logging

Logs are written to:

```text
logs/pipeline.log
```

Levels:

- `DEBUG` — detailed diagnostic information
- `INFO` — normal progress
- `WARNING` — suspicious but recoverable condition
- `ERROR` — operation failure
- `CRITICAL` — serious application failure

## 9. GitHub

```bash
git init
git add .
git commit -m "Initial predictive maintenance project"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Feature branch:

```bash
git checkout -b feature/model-improvement
git add .
git commit -m "Improve predictive maintenance model"
git push -u origin feature/model-improvement
```

Then create a Pull Request and merge it into `main`.

Update:

```bash
git pull origin main
```

History:

```bash
git log --oneline --graph --decorate --all
```

## 10. What should NOT be pushed

Do not commit:

- raw/private datasets
- model binaries
- logs
- `.env`
- virtual environments
- temporary files

`.gitignore` is already configured for these.

## 11. Architecture

```text
pdm_predictive_maintenance/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── artifacts/
<<<<<<< HEAD
│   ├── module_3/
│   └── module_4/
├── logs/
│   ├── module_1/
│   ├── module_2/
│   ├── module_3/
│   └── module_4/
├── notebooks/
│   ├── module_3/
│   └── module_4/
├── reports/
│   ├── module_3/
│   └── module_4/
├── scripts/
│   ├── run_module_3.py
│   └── run_module_4.py
=======
├── logs/
├── notebooks/
├── reports/
├── scripts/
>>>>>>> d3104492073dbc8081a4c818a9a28c3105debcfe
├── src/
│   ├── api/
│   ├── config/
│   ├── data/
│   ├── exceptions/
│   ├── features/
│   ├── models/
│   └── utils/
├── tests/
├── .github/workflows/
├── .env.example
├── .gitignore
├── environment.yml
├── requirements.txt
└── README.md
```

<<<<<<< HEAD
## 12. Module II — Logging, Exception Handling & Git Essentials

Module II adds production-grade logging, a custom exception hierarchy, and
reusable utility functions on top of the Module I pipeline.

### 12.1 Why logging is important

Logging gives visibility into what a pipeline is doing in production, where
you cannot attach a debugger. It provides an audit trail for debugging,
performance analysis, and incident response. Compared to `print()`,
logging offers severity levels, timestamps, structured output, and file
rotation — all essential for long-running ML pipelines.

### 12.2 Logging levels

| Level | When to use |
|---|---|
| `DEBUG` | Detailed diagnostic information for developers |
| `INFO` | Normal execution progress confirmation |
| `WARNING` | Something unexpected happened but execution continues |
| `ERROR` | An operation failed and could not be recovered |
| `CRITICAL` | A serious failure — the program may need to stop |

### 12.3 Log file locations

All Module II logs are written to `logs/module_2/` and never touch Module I logs.

```text
logs/module_2/
├── module_2.log    — all levels
├── execution.log   — INFO and above (execution progress)
└── error.log       — ERROR and CRITICAL only
```

Rotating file handlers prevent unlimited log growth.

### 12.4 Custom exceptions

Located in `src/module_2/exceptions/custom_exception.py`:

| Exception | Purpose |
|---|---|
| `ProjectException` | Root exception for the entire project |
| `DataIngestionException` | Data loading or parsing failures |
| `FileNotFoundCustomException` | Required file or directory missing |
| `ConfigurationException` | Invalid or incomplete configuration |
| `ValidationException` | Input data or parameter validation failures |

All exceptions preserve the original cause and expose a `details` dict for
structured metadata.

### 12.5 Try-Except-Finally

Module II utilities use structured `try-except-finally` blocks throughout:

- `try` — run the risky operation
- `except` — catch and convert to a typed project exception, then log
- `finally` — release resources or log completion

Exceptions are never swallowed silently — they are logged with full tracebacks
and re-raised as typed exceptions.

### 12.6 Git workflow

See `reports/MODULE_2_GIT_WORKFLOW.md` for a full practical guide covering
`git init`, `clone`, `status`, `add`, `commit`, `push`, `pull`, `branch`,
`switch`, `merge`, and conflict resolution. The example feature branch is
`module-2-logging`.

### 12.7 How to execute Module II

Run the demonstration script:

```bash
python scripts/run_module_2.py
```

This runs five controlled demonstrations (logging levels, file handling,
custom exceptions, try-except structures, and final execution flow) without
crashing. Logs are written to `logs/module_2/`.

### 12.8 How to run tests

```bash
pytest tests/ -v
```

Tests cover logger initialization, log file creation, logging levels, error
log filtering, duplicate handler prevention, custom exceptions, file
handling, input validation, and utility functions.

## 13. Module III — Experiment Tracking & Pipeline Structuring

Module III adds an experimentation notebook, reusable EDA functions, baseline
model training/evaluation, and lightweight experiment tracking on top of
Modules I and II.

### 13.1 Advantages of notebook-based prototyping

The Jupyter notebook (`notebooks/module_3/01_experimentation.ipynb`) is ideal
for exploratory work because it interleaves code, visual output, and narrative
in a single document.  However, reusable logic lives in `src/` so the notebook
imports and calls those functions rather than duplicating code.

### 13.2 How to execute Module III

Run the full pipeline:

```bash
python scripts/run_module_3.py
```

This performs:
1. Validate datasets exist
2. Load raw data
3. Build the modelling dataset (rolling features, error counts, maintenance
   history, binary target)
4. Encode categorical variables
5. Train four baseline models
6. Evaluate and compare
7. Save experiment results

Or open the notebook for interactive experimentation:

```bash
jupyter notebook notebooks/module_3/01_experimentation.ipynb
```

### 13.3 Modelling dataset

Built at the machine-hour level from the five raw tables:

| Feature | Source |
|---|---|
| `volt`, `rotate`, `pressure`, `vibration` | Raw telemetry sensors |
| `*_mean_24h`, `*_std_24h` (8 columns) | Rolling 24-hour statistics |
| `error_count_24h` | Error events in preceding 24 hours |
| `days_since_maint` | Days since most recent maintenance |
| `model_*` (one-hot) | Machine model |
| `age` | Machine age in years |
| `target` | 1 = failure within next 24 hours, 0 = no failure |

Target distribution: ~2% positive (17,481 failures out of 873,800 rows).

### 13.4 Baseline models

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | 0.9989 | 0.9571 | 0.9903 | **0.9734** | 0.9999 |
| Random Forest | 0.9979 | 0.9071 | 0.9994 | 0.9510 | 0.9999 |
| Decision Tree | 0.9963 | 0.8481 | 0.9937 | 0.9152 | 0.9970 |
| Logistic Regression | 0.9687 | 0.3877 | 0.9711 | 0.5542 | 0.9935 |

**Best baseline model: Gradient Boosting** (highest F1 score).

> **Recall** is the most important metric for predictive maintenance because
> a missed failure (false negative) is far more costly than a false alarm.

### 13.5 Experiment tracking

Results are saved to:

```text
reports/module_3/experiment_results.csv   — machine-readable tracking log
reports/module_3/experiment_summary.md     — human-readable summary
reports/module_3/*.png                     — EDA and evaluation plots
```

No MLflow or external tracking server is used at this stage.

### 13.6 Module III logs

```text
logs/module_3/
├── module_3.log    — all levels
├── execution.log   — INFO and above
└── error.log       — ERROR and CRITICAL only
```

Module III uses a separate `module_3` logger that never touches Module I or II logs.

### 13.7 How to run tests

```bash
pytest tests/ -v
```

Module III tests cover dataset loading, missing-value detection, duplicate
detection, feature-target separation, train-test splitting, model training,
model evaluation, and experiment result saving.

## 14. Module IV — Data Ingestion and Data Transformation Using Pipeline

Module IV adds production-grade data ingestion, train-test splitting, and
Scikit-learn Pipeline / ColumnTransformer-based preprocessing on top of
Modules I–III.

### 14.1 What Module IV does

1. **Data ingestion** — Load the Module III modelling dataset, validate
   structure, and separate features from the target.
2. **Train-test splitting** — Stratified 80/20 split with `random_state=42`
   to preserve the ~2% positive class ratio.
3. **Saving intermediate files** — Train/test CSVs in `data/interim/` and
   split metadata in `artifacts/module_4/`.
4. **Numerical pipeline** — `SimpleImputer(strategy="median")` +
   `StandardScaler()`.
5. **Categorical pipeline** — `SimpleImputer(strategy="most_frequent")` +
   `OneHotEncoder(handle_unknown="ignore")`.
6. **ColumnTransformer** — Combines both pipelines, fit on training data
   only (anti-leakage).
7. **Artifact saving** — Preprocessor (`.pkl`), transformed arrays (`.npy`),
   target vectors, and feature metadata (`.json`).

### 14.2 How to execute Module IV

```bash
python scripts/run_module_4.py
```

This performs the complete ingestion → split → transform → save pipeline.

Verify the saved preprocessor:

```bash
python -c "import joblib; p=joblib.load('artifacts/module_4/preprocessor.pkl'); print(type(p).__name__)"
```

### 14.3 Generated artifacts

```text
artifacts/module_4/
├── preprocessor.pkl          — fitted ColumnTransformer (joblib)
├── X_train_transformed.npy   — transformed training features
├── X_test_transformed.npy    — transformed test features
├── y_train.npy               — training target vector
├── y_test.npy                — test target vector
├── feature_metadata.json     — feature names, types, config, dimensions
└── split_metadata.json       — train-test split parameters

data/interim/
├── train.csv                 — raw train split (pre-transformation)
└── test.csv                  — raw test split (pre-transformation)
```

The `preprocessor.pkl` can be loaded by Module V / VI to apply the exact
same transformation to new data.

### 14.4 Feature summary

| Type | Count | Columns |
|---|---|---|
| Numerical | 15 | `volt`, `rotate`, `pressure`, `vibration`, `*_mean_24h`, `*_std_24h` (8), `error_count_24h`, `days_since_maint`, `age` |
| Categorical | 1 | `model` |
| Transformed | 19 | 15 scaled numerical + 4 one-hot encoded (`model1`–`model4`) |

Identifier (`machineID`) and timestamp (`datetime`) columns are excluded from
features. The target column `target` (binary: 1 = failure within 24h) is
separated before splitting.

### 14.5 Module IV logs

```text
logs/module_4/
├── module_4.log    — all levels
├── execution.log   — INFO and above
└── error.log       — ERROR and CRITICAL only
```

Module IV uses a separate `module_4` logger that never touches Module I, II,
or III logs.

### 14.6 How to run tests

```bash
pytest tests/ -v
```

Module IV tests cover CSV loading, missing-file handling, empty-dataset
validation, target-column validation, train-test splitting, stratification,
numerical pipeline, categorical pipeline, ColumnTransformer, missing-value
imputation, unseen categorical values, preprocessor serialization/loading,
output dimensions, and no train-test leakage.

## 15. Production note
=======
## 12. Production note
>>>>>>> d3104492073dbc8081a4c818a9a28c3105debcfe

The 0.50 classification threshold is only a baseline. In a real maintenance system, choose the threshold using the business cost of false alarms versus missed failures. Recall is often more important than raw accuracy because missing an actual machine failure can be expensive.
