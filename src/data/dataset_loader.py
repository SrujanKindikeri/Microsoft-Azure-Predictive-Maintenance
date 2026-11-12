"""
dataset_loader.py
-----------------
Dataset loading, validation, and feature engineering for Module III.

This module loads the five Azure Predictive Maintenance CSV files from
``data/raw/``, validates their schema, and builds a single tabular
modelling dataset suitable for baseline supervised learning.

The modelling dataset is built at the **machine-hour** level:

* Rolling 24-hour statistics for each telemetry sensor (mean and std).
* Error count in the preceding 24 hours per machine.
* Days since the most recent maintenance per machine.
* Machine metadata (model, age).
* Binary target: ``1`` if the machine fails within the next 24 hours.

The target is created with ``pd.merge_asof(direction='forward')`` so only
future failures (relative to each row's timestamp) contribute — no data
leakage from the future into the present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.common import (
    get_logger,
    log_exception,
    save_dataframe,
    validate_file_path,
)
from src.module_2.exceptions.custom_exception import (
    DataIngestionException,
    FileNotFoundCustomException,
    ValidationException,
    ProjectException,
)

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"

# Canonical filenames and common variations.
REQUIRED_FILES: dict[str, list[str]] = {
    "telemetry": ["PdM_telemetry.csv", "telemetry.csv"],
    "errors": ["PdM_errors.csv", "errors.csv"],
    "failures": ["PdM_failures.csv", "failures.csv"],
    "machines": ["PdM_machines.csv", "machines.csv"],
    "maint": ["PdM_maint.csv", "maint.csv", "maintenance.csv"],
}

# Expected columns per dataset (used for schema validation).
EXPECTED_COLUMNS: dict[str, list[str]] = {
    "telemetry": ["datetime", "machineID", "volt", "rotate", "pressure", "vibration"],
    "errors": ["datetime", "machineID", "errorID"],
    "failures": ["datetime", "machineID", "failure"],
    "machines": ["machineID", "model", "age"],
    "maint": ["datetime", "machineID", "comp"],
}


# ── Data loading ───────────────────────────────────────────────────────────────

def _resolve_file(raw_dir: Path, candidates: list[str]) -> Path:
    """Return the first existing file from *candidates* inside *raw_dir*."""
    for name in candidates:
        path = raw_dir / name
        if path.is_file():
            return path
    raise FileNotFoundCustomException(
        f"None of the expected files found in {raw_dir}: {candidates}",
        details={"directory": str(raw_dir), "candidates": candidates},
    )


def load_raw_data(
    raw_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Load all five raw CSV files from ``data/raw/`` into a dict of DataFrames.

    Parameters
    ----------
    raw_dir : str | Path | None
        Directory containing the raw CSVs.  Defaults to
        ``<project_root>/data/raw``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: ``telemetry``, ``errors``, ``failures``, ``machines``, ``maint``.

    Raises
    ------
    FileNotFoundCustomException
        If a required file is missing.
    DataIngestionException
        If a file cannot be parsed or required columns are absent.
    """
    directory = Path(raw_dir) if raw_dir is not None else DATA_RAW_DIR
    logger.info("Loading raw datasets from: %s", directory)

    if not directory.is_dir():
        raise FileNotFoundCustomException(
            f"Raw data directory not found: {directory}",
            details={"directory": str(directory)},
        )

    dataframes: dict[str, pd.DataFrame] = {}

    for key, candidates in REQUIRED_FILES.items():
        try:
            path = _resolve_file(directory, candidates)
            df = pd.read_csv(path)
            dataframes[key] = df
            logger.info(
                "Loaded %-12s (%s) from %s",
                key,
                df.shape,
                path.name,
            )
        except FileNotFoundCustomException:
            raise
        except Exception as exc:
            log_exception(exc, context=f"load_raw_data/{key}")
            raise DataIngestionException(
                f"Failed to load {key} dataset",
                cause=exc,
                details={"key": key},
            ) from exc

    # Validate schemas.
    _validate_schemas(dataframes)

    return dataframes


def _validate_schemas(dataframes: dict[str, pd.DataFrame]) -> None:
    """Check that each loaded DataFrame has its expected columns."""
    for key, expected_cols in EXPECTED_COLUMNS.items():
        df = dataframes[key]
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise DataIngestionException(
                f"Dataset '{key}' is missing required columns: {missing}",
                details={"key": key, "missing": missing, "actual": list(df.columns)},
            )
        if df.empty:
            raise ValidationException(
                f"Dataset '{key}' is empty",
                details={"key": key},
            )
    logger.debug("All dataset schemas validated successfully.")


# ── Dataset inspection ─────────────────────────────────────────────────────────

def get_dataset_info(dataframes: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Return a summary dict of metadata for each loaded dataset.

    Includes shape, columns, dtypes, missing-value counts, and
    duplicate counts.
    """
    info: dict[str, Any] = {}
    for key, df in dataframes.items():
        info[key] = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicates": int(df.duplicated().sum()),
        }
    logger.info("Dataset info collected for %d tables.", len(info))
    return info


# ── Feature engineering ─────────────────────────────────────────────────────────

def _add_rolling_features(
    telemetry: pd.DataFrame,
    sensors: list[str],
    window: int,
) -> pd.DataFrame:
    """Add rolling *window*-hour mean and std columns for each sensor."""
    df = telemetry.sort_values(["machineID", "datetime"]).copy()
    for sensor in sensors:
        grp = df.groupby("machineID")[sensor]
        df[f"{sensor}_mean_{window}h"] = grp.rolling(window, min_periods=window).mean().reset_index(level=0, drop=True)
        df[f"{sensor}_std_{window}h"] = grp.rolling(window, min_periods=window).std().reset_index(level=0, drop=True)
    logger.info("Rolling %dh features added for sensors: %s", window, sensors)
    return df


def _add_error_count(
    telemetry: pd.DataFrame,
    errors: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Add ``error_count_{window}h`` — count of errors in preceding *window* hours."""
    df = telemetry.copy()

    err = errors.copy()
    err["datetime"] = pd.to_datetime(err["datetime"])
    # Floor error timestamps to the hour so they align with the telemetry timeline.
    err_hourly = (
        err.assign(datetime_hour=err["datetime"].dt.floor("1h"))
        .groupby(["machineID", "datetime_hour"])
        .size()
        .rename("error_count_hourly")
        .reset_index()
        .rename(columns={"datetime_hour": "datetime"})
    )
    # Left-join onto telemetry timeline so every machine-hour has a value.
    df = df.merge(err_hourly, on=["machineID", "datetime"], how="left")
    df["error_count_hourly"] = df["error_count_hourly"].fillna(0).astype(int)

    # Rolling sum over the window.
    df[f"error_count_{window}h"] = (
        df.groupby("machineID")["error_count_hourly"]
        .rolling(window, min_periods=window)
        .sum()
        .reset_index(level=0, drop=True)
    )
    df = df.drop(columns=["error_count_hourly"])
    logger.info("Error count feature added (window=%dh).", window)
    return df


def _add_maintenance_feature(
    telemetry: pd.DataFrame,
    maint: pd.DataFrame,
) -> pd.DataFrame:
    """Add ``days_since_maint`` — days since the most recent maintenance."""
    df = telemetry.sort_values("datetime").copy()

    m = maint[["datetime", "machineID"]].copy()
    m["datetime"] = pd.to_datetime(m["datetime"])
    m = m.sort_values("datetime").drop_duplicates()
    # Keep a copy of the maintenance datetime as a marker column because
    # merge_asof consumes the ``on`` column for matching.
    m["maint_marker"] = m["datetime"]

    merged = pd.merge_asof(
        df,
        m[["datetime", "machineID", "maint_marker"]],
        on="datetime",
        by="machineID",
        direction="backward",
    )
    merged["days_since_maint"] = (
        (merged["datetime"] - merged["maint_marker"]).dt.total_seconds() / 86400.0
    )
    # Machines with no prior maintenance record get NaN — fill with a large sentinel.
    max_days = merged["days_since_maint"].max()
    fill_value = max_days if pd.notna(max_days) else 365.0
    merged["days_since_maint"] = merged["days_since_maint"].fillna(fill_value)
    merged = merged.drop(columns=["maint_marker"])
    logger.info("Maintenance feature (days_since_maint) added.")
    return merged


def _add_target(
    telemetry: pd.DataFrame,
    failures: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """
    Add binary ``target``: 1 if the machine fails within the next *window* hours.

    Uses ``pd.merge_asof(direction='forward')`` with a ``Timedelta(window hours)``
    tolerance so only future failures within the window trigger target=1.
    """
    df = telemetry.sort_values("datetime").copy()

    f = failures[["datetime", "machineID"]].drop_duplicates().copy()
    f["datetime"] = pd.to_datetime(f["datetime"])
    f = f.sort_values("datetime")
    # Keep a copy of the failure datetime as a marker column because
    # merge_asof consumes the ``on`` column for matching.
    f["failure_marker"] = f["datetime"]

    merged = pd.merge_asof(
        df,
        f[["datetime", "machineID", "failure_marker"]],
        on="datetime",
        by="machineID",
        direction="forward",
        tolerance=pd.Timedelta(hours=window),
    )
    merged["target"] = merged["failure_marker"].notna().astype(int)
    merged = merged.drop(columns=["failure_marker"])

    n_pos = int(merged["target"].sum())
    logger.info(
        "Target created (window=%dh): %d positive / %d total (%.4f%% positive).",
        window,
        n_pos,
        len(merged),
        100.0 * n_pos / len(merged) if len(merged) else 0.0,
    )
    return merged


def build_modeling_dataset(
    dataframes: dict[str, pd.DataFrame],
    window_hours: int = 24,
    drop_raw_sensors: bool = False,
) -> pd.DataFrame:
    """
    Build the complete modelling dataset from the five raw tables.

    Parameters
    ----------
    dataframes : dict[str, pd.DataFrame]
        Output of :func:`load_raw_data`.
    window_hours : int
        Rolling / prediction window in hours (default 24).
    drop_raw_sensors : bool
        If True, drop the raw instantaneous sensor columns (volt, rotate,
        pressure, vibration), keeping only the rolling statistics.

    Returns
    -------
    pd.DataFrame
        The modelling dataset with features and a binary ``target`` column.

    Raises
    ------
    ValidationException
        If the telemetry DataFrame is empty after feature engineering.
    """
    logger.info("Building modelling dataset (window=%dh)…", window_hours)

    telemetry = dataframes["telemetry"].copy()
    errors = dataframes["errors"]
    failures = dataframes["failures"]
    machines = dataframes["machines"]
    maint = dataframes["maint"]

    # Ensure datetime is parsed.
    telemetry["datetime"] = pd.to_datetime(telemetry["datetime"])

    sensors = ["volt", "rotate", "pressure", "vibration"]

    # 1. Rolling telemetry statistics.
    df = _add_rolling_features(telemetry, sensors, window_hours)

    # 2. Error count in the preceding window.
    df = _add_error_count(df, errors, window_hours)

    # 3. Days since last maintenance.
    df = _add_maintenance_feature(df, maint)

    # 4. Join machine metadata (model, age).
    df = df.merge(machines[["machineID", "model", "age"]], on="machineID", how="left")

    # 5. Binary target: failure within the next *window* hours.
    df = _add_target(df, failures, window_hours)

    # 6. Drop rows with NaN from rolling windows (first *window* rows per machine).
    rolling_cols = [c for c in df.columns if c.endswith(f"_{window_hours}h")]
    before = len(df)
    df = df.dropna(subset=rolling_cols).reset_index(drop=True)
    logger.info("Dropped %d rows with NaN rolling features (remaining: %d).", before - len(df), len(df))

    # 7. Optionally drop raw sensor columns.
    if drop_raw_sensors:
        df = df.drop(columns=sensors)
        logger.info("Dropped raw sensor columns: %s", sensors)

    if df.empty:
        raise ValidationException(
            "Modelling dataset is empty after feature engineering.",
            details={"window_hours": window_hours},
        )

    logger.info("Modelling dataset built: %s — columns: %s", df.shape, list(df.columns))
    return df


# ── Feature / target separation ───────────────────────────────────────────────

def encode_categorical(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    drop_first: bool = False,
) -> pd.DataFrame:
    """
    One-hot encode categorical columns in *df*.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str] | None
        Columns to encode.  If None, all object/category columns are encoded.
    drop_first : bool
        Whether to drop the first level to avoid multicollinearity.

    Returns
    -------
    pd.DataFrame
        A copy with categorical columns replaced by one-hot columns.
    """
    if columns is None:
        columns = list(df.select_dtypes(include=["object", "category"]).columns)

    if not columns:
        logger.debug("No categorical columns to encode.")
        return df.copy()

    result = pd.get_dummies(df, columns=columns, drop_first=drop_first, dtype=int)
    logger.info("Encoded categorical columns: %s", columns)
    return result


def separate_features_target(
    df: pd.DataFrame,
    target_col: str = "target",
    id_cols: list[str] | None = None,
    datetime_col: str = "datetime",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate a DataFrame into feature matrix X and target vector y.

    Parameters
    ----------
    df : pd.DataFrame
        The modelling dataset.
    target_col : str
        Name of the target column (default ``"target"``).
    id_cols : list[str] | None
        Identifier columns to exclude from features (e.g. ``["machineID"]``).
    datetime_col : str
        Datetime column to exclude from features (default ``"datetime"``).

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y) where X excludes target, id, and datetime columns.

    Raises
    ------
    ValidationException
        If *target_col* is not present in *df*.
    """
    if target_col not in df.columns:
        raise ValidationException(
            f"Target column '{target_col}' not found in DataFrame.",
            details={"target_col": target_col, "columns": list(df.columns)},
        )

    drop_cols = {target_col, datetime_col}
    if id_cols:
        drop_cols.update(id_cols)

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    logger.info("Separated features (%d) and target (%s).", len(feature_cols), y.shape)
    return X, y
