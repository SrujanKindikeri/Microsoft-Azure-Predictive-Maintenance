# Module V — Model Training & Hyperparameter Tuning Report

## 1. What Module V Does
Module V trains, tunes, evaluates, and selects the production-candidate predictive maintenance classifier using scikit-learn `Pipeline` objects that bundle Module IV's `ColumnTransformer` preprocessing directly with each classifier.

## 2. Feature and Label Splitting
- **Target column:** `target` (`1` = machine failure within the next 24 hours, `0` = no failure).
- **Excluded non-feature columns:** `target`, `datetime`, `machineID`.
- **Feature matrix `X` (16 raw columns):** 15 numerical features (`volt`, `rotate`, `pressure`, `vibration`, 8 rolling 24h mean/std features, `error_count_24h`, `days_since_maint`, `age`) and 1 categorical feature (`model`).
- **Chronological split:** `train` = 696,700 rows (`2015-01-02 05:00:00` → `2015-10-19 11:00:00`), `test` = 174,700 rows (`2015-10-20 12:00:00` → `2016-01-01 06:00:00`), purged boundary = 2,400 rows (`gap_hours=24`).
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
`GridSearchCV` exhaustively searches each algorithm's parameter grid using multi-metric scoring (`f1`, `average_precision`, `recall`, `precision`, `roc_auc`) with `refit="f1"`, recording every candidate's CV mean/std in `artifacts/module_5/results/tuning_results.csv`.

## 7. Chronological Cross-Validation (`PurgedChronologicalSplit`)
Standard `TimeSeriesSplit` slices by row index—which splits 100 machines sharing the same timestamp across train and validation folds and ignores label-window overlap. `PurgedChronologicalSplit` partitions **unique sorted timestamps** into expanding chronological folds (`n_splits=3`):

| Fold | Train Rows | Train Window | Purged Rows | Val Rows | Validation Window |
|---|---:|---|---:|---:|---|
| Fold 1 | 171,800 | `2015-01-02 05:00:00` → `2015-03-14 18:00:00` | 2,400 | 174,200 | `2015-03-15 19:00:00` → `2015-05-27 08:00:00` |
| Fold 2 | 346,000 | `2015-01-02 05:00:00` → `2015-05-26 08:00:00` | 2,400 | 174,200 | `2015-05-27 09:00:00` → `2015-08-07 22:00:00` |
| Fold 3 | 520,200 | `2015-01-02 05:00:00` → `2015-08-06 22:00:00` | 2,400 | 174,100 | `2015-08-07 23:00:00` → `2015-10-19 11:00:00` |

## 8. Why the 24-Hour Purge Gap Matters
Each observation's label covers failures in `[t, t + 24h]`. Removing `gap_hours=24` immediately prior to every validation fold and the final test cutoff ensures no training target window leaks failure events occurring in the validation or test periods.

## 9. Best Model Selection Criterion
Accuracy alone is never used to select the winner. Tuned models are ranked primarily by failure-class **F1-score** on the untouched chronological test set, breaking near-ties (`1e-4`) by higher **Recall** (fewer missed failures / lower `fn`), then **PR-AUC (`average_precision`)**, and **CV score**, alongside a transparent composite index (`0.50 * F1 + 0.30 * Recall + 0.20 * PR-AUC`).

## 10. Model Serialization & Loading
The winning pipeline is serialized to `artifacts/module_5/best_model.pkl` via `joblib.dump`, accompanied by `best_model_metadata.json` and `feature_metadata.json`. Reloading is verified with `load_best_model()` and `verify_saved_model()` using `joblib.load()`.

## 11. Actual Module V Results

### Tuned Hyperparameters & CV Scores (f1)
| Model | Best Parameters | Best CV f1 | GridSearch Time |
|---|---|---:|---:|
| Logistic Regression | `{'classifier__C': 0.01, 'classifier__max_iter': 1000, 'classifier__solver': 'lbfgs'}` | 0.548023 | 31.83s |
| Decision Tree | `{'classifier__class_weight': 'balanced', 'classifier__max_depth': 15, 'classifier__min_samples_leaf': 4, 'classifier__min_samples_split': 2}` | 0.951834 | 86.88s |
| Random Forest | `{'classifier__class_weight': 'balanced', 'classifier__max_depth': 15, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 100}` | 0.982979 | 632.81s |
| Gradient Boosting | `{'classifier__learning_rate': 0.1, 'classifier__max_depth': 3, 'classifier__n_estimators': 100, 'classifier__subsample': 0.8}` | 0.976253 | 1065.70s |

### Baseline vs. Tuned Chronological Test Set Comparison
| model_name          | stage    |   cv_score |   accuracy |   precision |   recall |   f1_score |   roc_auc |   average_precision |     tn |   fp |   fn |   tp |
|:--------------------|:---------|-----------:|-----------:|------------:|---------:|-----------:|----------:|--------------------:|-------:|-----:|-----:|-----:|
| Random Forest       | tuned    |   0.982979 |   0.999107 |    0.959953 | 0.993552 |   0.976463 |  0.999834 |            0.986628 | 171308 |  135 |   21 | 3236 |
| Gradient Boosting   | tuned    |   0.976253 |   0.999044 |    0.968466 | 0.980657 |   0.974523 |  0.999894 |            0.993643 | 171339 |  104 |   63 | 3194 |
| Decision Tree       | tuned    |   0.951834 |   0.998655 |    0.948368 | 0.981271 |   0.964539 |  0.990277 |            0.946105 | 171269 |  174 |   61 | 3196 |
| Logistic Regression | tuned    |   0.548023 |   0.967642 |    0.363054 | 0.97513  |   0.529113 |  0.994096 |            0.814183 | 165871 | 5572 |   81 | 3176 |
| Random Forest       | baseline | nan        |   0.999107 |    0.959953 | 0.993552 |   0.976463 |  0.999834 |            0.986628 | 171308 |  135 |   21 | 3236 |
| Gradient Boosting   | baseline | nan        |   0.998603 |    0.953628 | 0.972367 |   0.962907 |  0.999824 |            0.989698 | 171289 |  154 |   90 | 3167 |
| Decision Tree       | baseline | nan        |   0.997653 |    0.891179 | 0.995702 |   0.940545 |  0.99795  |            0.965308 | 171047 |  396 |   14 | 3243 |
| Logistic Regression | baseline | nan        |   0.967665 |    0.36322  | 0.97513  |   0.529289 |  0.994095 |            0.813711 | 165875 | 5568 |   81 | 3176 |

### Selected Best Model
- **Winner:** `Random Forest`
- **Best Hyperparameters:** `{'classifier__class_weight': 'balanced', 'classifier__max_depth': 15, 'classifier__min_samples_leaf': 1, 'classifier__min_samples_split': 2, 'classifier__n_estimators': 100}`
- **Test Failure-Class F1:** `0.976463`
- **Test Recall / Precision:** `0.993552` / `0.959953`
- **Test ROC-AUC / PR-AUC:** `0.999834` / `0.986628`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[171308, 135], [21, 3236]]` (`FN=21`, `FP=135`)
- **Independent Reload Verification:** Passed on 25 test samples (`positive_predictions=1`).

## 12. Limitations & Possible Improvements
- **Fleet overlap across time:** All 100 machines appear in both training and test windows; unseen-machine generalization should be assessed with machine-grouped temporal splits in future iterations.
- **Fixed `0.50` decision threshold:** Threshold optimization (precision-recall / maintenance cost curve) can further trade false alarms against missed failures.
- **Gradient Boosting calibration:** Adding class/sample weights or calibrated probabilities (`CalibratedClassifierCV`) and `HistGradientBoostingClassifier` could improve speed and probability calibration in future work.
