# Module III — Experiment Summary

**Generated:** 2026-11-04 12:30:01

**Dataset:** PdM_modelling_dataset

## Model Comparison

| model_name          |   accuracy |   precision |   recall |   f1_score |   roc_auc |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|
| Gradient Boosting   |   0.998438 |    0.958986 | 0.963101 |   0.961039 |  0.999869 |
| Random Forest       |   0.997854 |    0.932871 | 0.961957 |   0.947191 |  0.999674 |
| Decision Tree       |   0.989797 |    0.671129 | 0.960812 |   0.79026  |  0.978628 |
| Logistic Regression |   0.974468 |    0.437548 | 0.967963 |   0.602671 |  0.992567 |

## Confusion Matrices

### Logistic Regression

```
  [[TN=166914, FP=  4350],
   [FN=   112, TP=  3384]]
```

### Decision Tree

```
  [[TN=169618, FP=  1646],
   [FN=   137, TP=  3359]]
```

### Random Forest

```
  [[TN=171022, FP=   242],
   [FN=   133, TP=  3363]]
```

### Gradient Boosting

```
  [[TN=171120, FP=   144],
   [FN=   129, TP=  3367]]
```

## Best Baseline Model

**Gradient Boosting** — selected by highest F1 score.

- Accuracy:  0.998438
- Precision: 0.958986
- Recall:    0.963101
- F1 Score:  0.961039
- ROC-AUC:   0.999869

## Notes

- **Recall** is the most important metric for predictive
  maintenance because a missed failure (false negative)
  is far more costly than a false alarm (false positive).
- ``class_weight='balanced'`` is used where supported to
  address the class imbalance (~2% positive).
- No hyperparameter tuning (GridSearchCV) is performed at
  this stage — that is reserved for Module IV.
