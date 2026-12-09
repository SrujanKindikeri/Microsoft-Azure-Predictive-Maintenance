"""
prediction_service.py
---------------------
Loads artifacts/module_5/best_model.pkl once and performs single-machine
and fleet-wide predictions without ever applying preprocessing twice or
exposing future/target columns.
"""

from __future__ import annotations

import json
from threading import RLock
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from schemas.dashboard import PredictionInput
from services.data_service import DataService, data_service
from utils.config import (
    BEST_MODEL_META_PATH,
    BEST_MODEL_PATH,
    DISCLAIMER_TEXT,
    FEATURE_METADATA_PATH,
    classify_risk_level,
    get_backend_logger,
    recommended_action_for_risk,
)

logger = get_backend_logger("services.prediction_service")

DEFAULT_FEATURE_ORDER: list[str] = [
    "volt",
    "rotate",
    "pressure",
    "vibration",
    "volt_mean_24h",
    "volt_std_24h",
    "rotate_mean_24h",
    "rotate_std_24h",
    "pressure_mean_24h",
    "pressure_std_24h",
    "vibration_mean_24h",
    "vibration_std_24h",
    "error_count_24h",
    "days_since_maint",
    "model",
    "age",
]


class ModelUnavailableError(RuntimeError):
    """Raised when Module V's best_model.pkl is missing or incompatible."""


class PredictionService:
    """Thread-safe lazy loader and inference service for Module V best_model.pkl."""

    def __init__(self, ds: DataService | None = None) -> None:
        self._lock = RLock()
        self._data_service = ds or data_service
        self._model: Pipeline | None = None
        self._model_name: str = "Random Forest"
        self._expected_columns: list[str] = list(DEFAULT_FEATURE_ORDER)
        self._load_error: str | None = None
        self._loaded_attempted: bool = False
        self._fleet_cache: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._model = None
            self._load_error = None
            self._loaded_attempted = False
            self._fleet_cache.clear()

    def ensure_loaded(self) -> tuple[bool, str | None]:
        with self._lock:
            if self._model is not None:
                return True, None
            if self._loaded_attempted and self._load_error is not None:
                return False, self._load_error

            self._loaded_attempted = True
            if not BEST_MODEL_PATH.is_file():
                self._load_error = "Trained Module V model artifact is unavailable."
                logger.error("Model artifact missing at %s", BEST_MODEL_PATH)
                return False, self._load_error

            try:
                if FEATURE_METADATA_PATH.is_file():
                    fmeta = json.loads(FEATURE_METADATA_PATH.read_text(encoding="utf-8"))
                    cols = fmeta.get("expected_input_columns")
                    if isinstance(cols, list) and cols:
                        self._expected_columns = [str(c) for c in cols]

                if BEST_MODEL_META_PATH.is_file():
                    bmeta = json.loads(BEST_MODEL_META_PATH.read_text(encoding="utf-8"))
                    self._model_name = str(bmeta.get("best_model_name", "Random Forest"))

                loaded = joblib.load(BEST_MODEL_PATH)
                if (
                    not isinstance(loaded, Pipeline)
                    or "preprocessor" not in loaded.named_steps
                    or "classifier" not in loaded.named_steps
                    or not hasattr(loaded.named_steps["preprocessor"], "transformers_")
                ):
                    self._load_error = "Saved model artifact is not a valid fitted Pipeline."
                    logger.error("Invalid model pipeline structure in %s", BEST_MODEL_PATH)
                    return False, self._load_error

                self._model = loaded
                self._load_error = None
                logger.info(
                    "Loaded Module V pipeline (%s) with %d expected features.",
                    self._model_name,
                    len(self._expected_columns),
                )
                return True, None
            except Exception as exc:
                self._load_error = "Failed to load trained Module V model artifact."
                logger.exception("Error loading model artifact: %s", exc)
                return False, self._load_error

    def get_model_status(self) -> dict[str, Any]:
        ok, err = self.ensure_loaded()
        return {
            "model_loaded": ok,
            "model_name": self._model_name if ok else None,
            "model_error": err,
            "expected_columns": list(self._expected_columns),
        }

    def predict_single(self, payload: PredictionInput) -> dict[str, Any]:
        ok, err = self.ensure_loaded()
        if not ok or self._model is None:
            raise ModelUnavailableError(err or "Model is unavailable.")

        raw_dict = payload.model_dump()
        ordered_df = pd.DataFrame(
            [{col: raw_dict[col] for col in self._expected_columns}],
            columns=self._expected_columns,
        )

        pred_class = int(self._model.predict(ordered_df)[0])
        supports_proba = hasattr(self._model, "predict_proba")
        failure_prob: float | None = None
        normal_prob: float | None = None

        if supports_proba:
            probs = self._model.predict_proba(ordered_df)[0]
            normal_prob = round(float(probs[0]), 6)
            failure_prob = round(float(probs[1]), 6)

        risk_level = (
            classify_risk_level(failure_prob)
            if failure_prob is not None
            else ("Critical" if pred_class == 1 else "Low")
        )
        status_label = (
            "Failure predicted within 24 hours"
            if pred_class == 1
            else "No failure predicted within 24 hours"
        )
        action = recommended_action_for_risk(
            risk_level=risk_level,
            error_count_24h=payload.error_count_24h,
            days_since_maint=payload.days_since_maint,
        )

        logger.info(
            "Single prediction: model=%s class=%d prob=%s risk=%s",
            payload.model,
            pred_class,
            failure_prob,
            risk_level,
        )
        return {
            "predicted_class": pred_class,
            "status_label": status_label,
            "failure_probability": failure_prob,
            "normal_probability": normal_prob,
            "risk_level": risk_level,
            "recommended_action": action,
            "model_name": self._model_name,
            "supports_probabilities": supports_proba,
            "feature_order_used": list(self._expected_columns),
            "disclaimer": DISCLAIMER_TEXT,
        }

    def _build_warmup_snapshot(self, target_ts: pd.Timestamp) -> pd.DataFrame:
        """
        Build a strictly causal feature snapshot for warm-up timestamps prior to
        ``modeling_dataset.csv`` start (2015-01-02 05:00:00), using only records <= ``target_ts``.
        """
        telem = self._data_service.get_telemetry_df()
        errors = self._data_service.get_errors_df()
        maint = self._data_service.get_maint_df()
        machines = self._data_service.get_machines_df()

        cutoff_24h = target_ts - pd.Timedelta(hours=24)
        telem_win = telem[
            (telem["datetime"] > cutoff_24h) & (telem["datetime"] <= target_ts)
        ].sort_values(["machineID", "datetime"])
        current_telem = telem[telem["datetime"] == target_ts].copy()
        if current_telem.empty:
            prior_telem = telem[telem["datetime"] <= target_ts]
            if prior_telem.empty:
                return pd.DataFrame()
            snap_ts = prior_telem["datetime"].max()
            current_telem = prior_telem[prior_telem["datetime"] == snap_ts].copy()
            telem_win = telem[
                (telem["datetime"] > snap_ts - pd.Timedelta(hours=24))
                & (telem["datetime"] <= snap_ts)
            ].sort_values(["machineID", "datetime"])
            target_ts = snap_ts
            cutoff_24h = target_ts - pd.Timedelta(hours=24)

        sensors = ["volt", "rotate", "pressure", "vibration"]
        agg_stats = (
            telem_win.groupby("machineID")[sensors]
            .agg(["mean", "std"])
        )
        agg_stats.columns = [f"{col}_{stat}_24h" for col, stat in agg_stats.columns]
        agg_stats = agg_stats.reset_index()

        err_win = errors[(errors["datetime"] > cutoff_24h) & (errors["datetime"] <= target_ts)]
        err_counts = err_win.groupby("machineID").size().rename("error_count_24h").reset_index()

        maint_prior = maint[maint["datetime"] <= target_ts]
        if maint_prior.empty:
            last_maint = pd.DataFrame(columns=["machineID", "last_maint"])
        else:
            last_maint = (
                maint_prior.groupby("machineID")["datetime"]
                .max()
                .rename("last_maint")
                .reset_index()
            )

        snap_df = (
            current_telem.merge(agg_stats, on="machineID", how="left")
            .merge(err_counts, on="machineID", how="left")
            .merge(last_maint, on="machineID", how="left")
            .merge(machines[["machineID", "model", "age"]], on="machineID", how="left")
        )
        snap_df["error_count_24h"] = snap_df["error_count_24h"].fillna(0).astype(float)
        if "last_maint" in snap_df.columns:
            snap_df["days_since_maint"] = (
                (target_ts - pd.to_datetime(snap_df["last_maint"])).dt.total_seconds() / 86400.0
            ).fillna(365.0)
            snap_df = snap_df.drop(columns=["last_maint"])
        else:
            snap_df["days_since_maint"] = 365.0
        return snap_df

    def predict_fleet_snapshot(self, as_of: str | None = None) -> dict[str, Any]:
        """
        Run batch predictions on a historical snapshot of the 100 machines.

        Strictly drops ``target``, ``datetime``, and ``machineID`` before
        passing only ``expected_columns`` into the fitted Pipeline.
        """
        modeling = self._data_service.get_modeling_df()
        telem = self._data_service.get_telemetry_df()
        latest_ts = max(modeling["datetime"].max(), telem["datetime"].max())
        target_ts = pd.to_datetime(as_of) if as_of else latest_ts

        # Expose notable timestamps strictly <= target_ts so simulation never previews future peaks.
        test_window = modeling[
            (modeling["datetime"] >= pd.Timestamp("2015-10-20 12:00:00"))
            & (modeling["datetime"] <= target_ts)
        ]
        notable_snapshots: list[dict[str, Any]] = [
            {
                "timestamp": str(target_ts if as_of else latest_ts),
                "label": (
                    f"Simulated Time ({target_ts})"
                    if as_of
                    else f"Latest Available ({latest_ts})"
                ),
            }
        ]
        if not test_window.empty:
            peak_ts = test_window.groupby("datetime")["target"].sum().idxmax()
            if peak_ts != target_ts:
                notable_snapshots.append(
                    {"timestamp": str(peak_ts), "label": f"Peak Test Activity ({peak_ts})"}
                )
            mid_ts = test_window["datetime"].quantile(0.5)
            mid_ts_exact = test_window.loc[(test_window["datetime"] - mid_ts).abs().idxmin(), "datetime"]
            if mid_ts_exact not in (target_ts, peak_ts):
                notable_snapshots.append(
                    {"timestamp": str(mid_ts_exact), "label": f"Mid Test Period ({mid_ts_exact})"}
                )

        cache_key = f"{str(target_ts)}|sim={bool(as_of)}"
        with self._lock:
            if cache_key in self._fleet_cache:
                return self._fleet_cache[cache_key]

        ok, err = self.ensure_loaded()
        if not ok or self._model is None:
            return {
                "model_available": False,
                "model_name": None,
                "model_error": err or "Model artifact unavailable.",
                "snapshot_timestamp": str(target_ts),
                "available_snapshots": notable_snapshots,
                "summary": {},
                "predictions": [],
                "disclaimer": DISCLAIMER_TEXT,
            }

        snap_df = modeling[modeling["datetime"] == target_ts].copy()
        if snap_df.empty:
            if target_ts < modeling["datetime"].min():
                # Strictly causal warm-up window before first full 24h window.
                snap_df = self._build_warmup_snapshot(target_ts)
                if not snap_df.empty:
                    target_ts = pd.to_datetime(snap_df["datetime"].max())
            else:
                # Snap to closest prior available timestamp (never future).
                prior = modeling[modeling["datetime"] <= target_ts]
                target_ts = prior["datetime"].max()
                snap_df = modeling[modeling["datetime"] == target_ts].copy()

        # Strictly select ONLY model input features (no target, datetime, or machineID).
        missing_cols = [c for c in self._expected_columns if c not in snap_df.columns]
        if missing_cols:
            return {
                "model_available": False,
                "model_name": self._model_name,
                "model_error": f"Dataset is missing expected model features: {missing_cols}",
                "snapshot_timestamp": str(target_ts),
                "available_snapshots": notable_snapshots,
                "summary": {},
                "predictions": [],
                "disclaimer": DISCLAIMER_TEXT,
            }

        X_batch = snap_df[self._expected_columns].copy()
        preds = self._model.predict(X_batch)
        supports_proba = hasattr(self._model, "predict_proba")
        probs = self._model.predict_proba(X_batch) if supports_proba else None

        items: list[dict[str, Any]] = []
        risk_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}

        for idx, (_, row) in enumerate(snap_df.iterrows()):
            pred_cls = int(preds[idx])
            fail_p = round(float(probs[idx, 1]), 6) if probs is not None else None
            norm_p = round(float(probs[idx, 0]), 6) if probs is not None else None
            risk = (
                classify_risk_level(fail_p)
                if fail_p is not None
                else ("Critical" if pred_cls == 1 else "Low")
            )
            risk_counts[risk] += 1
            health = (
                "Critical"
                if risk == "Critical"
                else ("At Risk" if risk in ("High", "Medium") else "Healthy")
            )
            items.append(
                {
                    "machine_id": int(row["machineID"]),
                    "model": str(row["model"]),
                    "age": int(row["age"]),
                    "snapshot_timestamp": str(target_ts),
                    "volt": round(float(row["volt"]), 2),
                    "rotate": round(float(row["rotate"]), 2),
                    "pressure": round(float(row["pressure"]), 2),
                    "vibration": round(float(row["vibration"]), 2),
                    "error_count_24h": float(row["error_count_24h"]),
                    "days_since_maint": round(float(row["days_since_maint"]), 2),
                    "predicted_class": pred_cls,
                    "failure_probability": fail_p,
                    "normal_probability": norm_p,
                    "risk_level": risk,
                    "health_status": health,
                    "recommended_action": recommended_action_for_risk(
                        risk,
                        error_count_24h=float(row["error_count_24h"]),
                        days_since_maint=float(row["days_since_maint"]),
                    ),
                }
            )

        items.sort(
            key=lambda x: (
                x["failure_probability"] if x["failure_probability"] is not None else float(x["predicted_class"]),
                x["error_count_24h"],
            ),
            reverse=True,
        )

        result = {
            "model_available": True,
            "model_name": self._model_name,
            "model_error": None,
            "snapshot_timestamp": str(target_ts),
            "available_snapshots": notable_snapshots,
            "summary": {
                "total": len(items),
                "predicted_failing": sum(1 for x in items if x["predicted_class"] == 1),
                "low": risk_counts["Low"],
                "medium": risk_counts["Medium"],
                "high": risk_counts["High"],
                "critical": risk_counts["Critical"],
            },
            "predictions": items,
            "disclaimer": DISCLAIMER_TEXT,
        }

        with self._lock:
            if len(self._fleet_cache) >= 256:
                self._fleet_cache.clear()
            self._fleet_cache[cache_key] = result
        return result


prediction_service = PredictionService()
