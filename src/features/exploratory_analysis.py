"""
exploratory_analysis.py
------------------------
Reusable EDA functions for Module III.

Every function returns plain pandas objects (DataFrames, Series, or dicts)
so they can be used both inside the notebook (with rich display) and inside
scripts (logged to files).  Plotting is intentionally kept in the notebook
so the modular code stays lightweight and testable.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.common import get_logger

logger = get_logger(__name__)


# ── Column type detection ──────────────────────────────────────────────────────

def get_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Classify columns into numerical and categorical.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict[str, list[str]]
        ``{"numerical": [...], "categorical": [...]}``
    """
    numerical = list(df.select_dtypes(include=["number"]).columns)
    categorical = list(df.select_dtypes(exclude=["number"]).columns)
    logger.debug("Column types — numerical: %d, categorical: %d", len(numerical), len(categorical))
    return {"numerical": numerical, "categorical": categorical}


# ── Missing values ──────────────────────────────────────────────────────────────

def missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with missing-value counts and percentages per column.

    Columns with zero missing values are included for completeness.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Columns: ``column``, ``missing_count``, ``missing_percent``.
    """
    missing_count = df.isnull().sum()
    total = len(df)
    result = pd.DataFrame(
        {
            "column": missing_count.index,
            "missing_count": missing_count.values,
            "missing_percent": (missing_count.values / total * 100).round(4),
        }
    )
    result = result.sort_values("missing_count", ascending=False).reset_index(drop=True)
    n_cols_with_missing = int((result["missing_count"] > 0).sum())
    logger.info("Missing-value analysis: %d / %d columns have missing values.", n_cols_with_missing, len(result))
    return result


# ── Duplicates ──────────────────────────────────────────────────────────────────

def duplicate_analysis(df: pd.DataFrame, subset: list[str] | None = None) -> dict[str, Any]:
    """
    Analyse duplicate rows in *df*.

    Parameters
    ----------
    df : pd.DataFrame
    subset : list[str] | None
        Columns to consider for duplicate detection.  If None, all columns.

    Returns
    -------
    dict[str, Any]
        Keys: ``total_rows``, ``duplicate_count``, ``duplicate_percent``,
        ``columns_checked``.
    """
    dup_count = int(df.duplicated(subset=subset).sum())
    total = len(df)
    result = {
        "total_rows": total,
        "duplicate_count": dup_count,
        "duplicate_percent": round(dup_count / total * 100, 4) if total else 0.0,
        "columns_checked": subset if subset else "all",
    }
    logger.info("Duplicate analysis: %d duplicates (%.4f%%).", dup_count, result["duplicate_percent"])
    return result


# ── Numerical summary ──────────────────────────────────────────────────────────

def numerical_summary(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """
    Return descriptive statistics for numerical columns.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str] | None
        Restrict to these columns.  If None, all numerical columns are used.

    Returns
    -------
    pd.DataFrame
        Transposed ``df.describe()`` with ``count``, ``mean``, ``std``, ``min``,
        quartiles, and ``max``.
    """
    if columns is None:
        columns = list(df.select_dtypes(include=["number"]).columns)
    if not columns:
        logger.warning("No numerical columns found for summary.")
        return pd.DataFrame()

    summary = df[columns].describe().T
    logger.info("Numerical summary generated for %d columns.", len(columns))
    return summary


# ── Categorical summary ────────────────────────────────────────────────────────

def categorical_summary(df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """
    Return value counts for each categorical column.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str] | None
        Restrict to these columns.  If None, all object/category columns.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping column name -> DataFrame with ``value`` and ``count`` columns.
    """
    if columns is None:
        columns = list(df.select_dtypes(exclude=["number"]).columns)

    result: dict[str, pd.DataFrame] = {}
    for col in columns:
        if col in df.columns:
            vc = df[col].value_counts().reset_index()
            vc.columns = ["value", "count"]
            result[col] = vc

    logger.info("Categorical summary generated for %d columns.", len(result))
    return result


# ── Correlation ─────────────────────────────────────────────────────────────────

def correlation_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """
    Compute the correlation matrix for numerical columns.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str] | None
        Restrict to these columns.  If None, all numerical columns.
    method : str
        Correlation method: ``"pearson"``, ``"spearman"``, or ``"kendall"``.

    Returns
    -------
    pd.DataFrame
        Square correlation matrix.
    """
    if columns is None:
        columns = list(df.select_dtypes(include=["number"]).columns)
    if not columns:
        logger.warning("No numerical columns for correlation matrix.")
        return pd.DataFrame()

    corr = df[columns].corr(method=method)
    logger.info("Correlation matrix computed (%dx%d, method=%s).", corr.shape[0], corr.shape[1], method)
    return corr


# ── Outliers (IQR method) ───────────────────────────────────────────────────────

def outlier_analysis(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Detect outliers using the IQR (interquartile range) method.

    A value is flagged as an outlier if it falls below
    ``Q1 - 1.5 * IQR`` or above ``Q3 + 1.5 * IQR``.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str] | None
        Restrict to these columns.  If None, all numerical columns.

    Returns
    -------
    pd.DataFrame
        Columns: ``column``, ``q1``, ``q3``, ``iqr``, ``lower_bound``,
        ``upper_bound``, ``outlier_count``, ``outlier_percent``.
    """
    if columns is None:
        columns = list(df.select_dtypes(include=["number"]).columns)
    if not columns:
        logger.warning("No numerical columns for outlier analysis.")
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "outlier_count": n_outliers,
                "outlier_percent": round(n_outliers / len(df) * 100, 4) if len(df) else 0.0,
            }
        )

    result = pd.DataFrame(rows).sort_values("outlier_count", ascending=False).reset_index(drop=True)
    logger.info("Outlier analysis completed for %d columns.", len(result))
    return result


# ── Target distribution ──────────────────────────────────────────────────────────

def target_distribution(y: pd.Series) -> pd.DataFrame:
    """
    Return the class distribution of a binary target.

    Parameters
    ----------
    y : pd.Series
        Binary target vector.

    Returns
    -------
    pd.DataFrame
        Columns: ``class``, ``count``, ``percent``.
    """
    vc = y.value_counts().reset_index()
    vc.columns = ["class", "count"]
    total = int(vc["count"].sum())
    vc["percent"] = (vc["count"] / total * 100).round(4)
    logger.info("Target distribution: %s", vc.to_dict("records"))
    return vc
