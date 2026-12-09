"""
data_service.py
---------------
Cached CSV loader and analytics queries for Overview and Machine Monitoring.

All timestamps and sensor values come directly from the project's historical
Azure PdM datasets (2015-01-01 to 2016-01-01). No synthetic telemetry or
invented sensor columns (temperature/torque/tool_wear) are ever fabricated.
"""

from __future__ import annotations

from threading import RLock
from typing import Any

import pandas as pd

from utils.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, get_backend_logger

logger = get_backend_logger("services.data_service")


class DataNotAvailableError(FileNotFoundError):
    """Raised when required dataset CSV files are missing or unreadable."""


class MachineNotFoundError(LookupError):
    """Raised when a requested machineID does not exist in PdM_machines.csv."""


class DataService:
    """Singleton-style cached dataset loader and query provider."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._raw_cache: dict[str, pd.DataFrame] = {}
        self._modeling_df: pd.DataFrame | None = None

    def clear_cache(self) -> None:
        with self._lock:
            self._raw_cache.clear()
            self._modeling_df = None

    def _load_raw_table(self, key: str, filename: str) -> pd.DataFrame:
        with self._lock:
            if key in self._raw_cache:
                return self._raw_cache[key]

            path = DATA_RAW_DIR / filename
            if not path.is_file():
                raise DataNotAvailableError(f"Required dataset file missing: {filename}")

            df = pd.read_csv(path)
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"])
            self._raw_cache[key] = df
            logger.info("Cached raw dataset %-16s shape=%s", filename, df.shape)
            return df

    def get_machines_df(self) -> pd.DataFrame:
        return self._load_raw_table("machines", "PdM_machines.csv")

    def get_errors_df(self) -> pd.DataFrame:
        return self._load_raw_table("errors", "PdM_errors.csv")

    def get_failures_df(self) -> pd.DataFrame:
        return self._load_raw_table("failures", "PdM_failures.csv")

    def get_maint_df(self) -> pd.DataFrame:
        return self._load_raw_table("maint", "PdM_maint.csv")

    def get_telemetry_df(self) -> pd.DataFrame:
        return self._load_raw_table("telemetry", "PdM_telemetry.csv")

    def get_modeling_df(self) -> pd.DataFrame:
        with self._lock:
            if self._modeling_df is not None:
                return self._modeling_df
            path = DATA_PROCESSED_DIR / "modeling_dataset.csv"
            if not path.is_file():
                raise DataNotAvailableError("Prepared modeling_dataset.csv is missing.")
            df = pd.read_csv(path)
            df["datetime"] = pd.to_datetime(df["datetime"])
            self._modeling_df = df
            logger.info("Cached modeling_dataset.csv shape=%s", df.shape)
            return df

    def is_dataset_loaded(self) -> bool:
        try:
            self.get_machines_df()
            return True
        except Exception:
            return False

    def get_machine_ids(self) -> set[int]:
        return set(self.get_machines_df()["machineID"].astype(int).tolist())

    def get_machines_summary(
        self,
        predictions_by_machine: dict[int, dict[str, Any]] | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        machines = self.get_machines_df()
        errors = self.get_errors_df()
        failures = self.get_failures_df()
        maint = self.get_maint_df()
        telem = self.get_telemetry_df()
        modeling = self.get_modeling_df()

        as_of_ts = pd.to_datetime(as_of) if as_of else None
        if as_of_ts is not None:
            telem = telem[telem["datetime"] <= as_of_ts]
            errors = errors[errors["datetime"] <= as_of_ts]
            failures = failures[failures["datetime"] <= as_of_ts]
            maint = maint[maint["datetime"] <= as_of_ts]
            modeling = modeling[modeling["datetime"] <= as_of_ts]

        latest_ts = telem["datetime"].max() if not telem.empty else pd.NaT
        latest_telem = (
            telem[telem["datetime"] == latest_ts].set_index("machineID")
            if pd.notna(latest_ts)
            else pd.DataFrame()
        )
        latest_modeling = (
            modeling[modeling["datetime"] == latest_ts].set_index("machineID")
            if (not modeling.empty and pd.notna(latest_ts))
            else pd.DataFrame()
        )

        err_counts = errors.groupby("machineID").size().to_dict()
        fail_counts = failures.groupby("machineID").size().to_dict()
        maint_counts = maint.groupby("machineID").size().to_dict()

        items: list[dict[str, Any]] = []
        for _, row in machines.sort_values("machineID").iterrows():
            mid = int(row["machineID"])
            t_snap = latest_telem.loc[mid] if mid in latest_telem.index else None
            m_snap = latest_modeling.loc[mid] if mid in latest_modeling.index else None
            pred = predictions_by_machine.get(mid) if predictions_by_machine else None

            err_24h = (
                float(pred["error_count_24h"])
                if pred and pred.get("error_count_24h") is not None
                else (float(m_snap["error_count_24h"]) if m_snap is not None else 0.0)
            )
            days_maint = (
                round(float(pred["days_since_maint"]), 2)
                if pred and pred.get("days_since_maint") is not None
                else (round(float(m_snap["days_since_maint"]), 2) if m_snap is not None else 365.0)
            )

            items.append(
                {
                    "machine_id": mid,
                    "model": str(row["model"]),
                    "age": int(row["age"]),
                    "latest_timestamp": str(latest_ts) if pd.notna(latest_ts) else "",
                    "volt": round(float(t_snap["volt"]), 3) if t_snap is not None else 0.0,
                    "rotate": round(float(t_snap["rotate"]), 3) if t_snap is not None else 0.0,
                    "pressure": round(float(t_snap["pressure"]), 3) if t_snap is not None else 0.0,
                    "vibration": round(float(t_snap["vibration"]), 3) if t_snap is not None else 0.0,
                    "error_count_24h": err_24h,
                    "days_since_maint": days_maint,
                    "historical_failures": int(fail_counts.get(mid, 0)),
                    "historical_errors": int(err_counts.get(mid, 0)),
                    "historical_maint_events": int(maint_counts.get(mid, 0)),
                    "predicted_class": pred["predicted_class"] if pred else None,
                    "failure_probability": pred["failure_probability"] if pred else None,
                    "risk_level": pred["risk_level"] if pred else "Unknown",
                    "health_status": pred["health_status"] if pred else "Unknown",
                }
            )

        min_range = str(telem["datetime"].min()) if not telem.empty else ""
        max_range = str(latest_ts) if pd.notna(latest_ts) else ""
        return {
            "total": len(items),
            "data_scope": "historical_simulation_replay" if as_of else "historical_azure_pdm",
            "date_range": [min_range, max_range],
            "machines": items,
        }

    def get_machine_detail(
        self,
        machine_id: int,
        predictions_by_machine: dict[int, dict[str, Any]] | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        if machine_id not in self.get_machine_ids():
            raise MachineNotFoundError(f"Machine ID {machine_id} not found.")

        summary_resp = self.get_machines_summary(predictions_by_machine, as_of=as_of)
        machine_item = next(m for m in summary_resp["machines"] if m["machine_id"] == machine_id)

        errors = self.get_errors_df()
        failures = self.get_failures_df()
        maint = self.get_maint_df()

        if as_of:
            as_of_ts = pd.to_datetime(as_of)
            errors = errors[errors["datetime"] <= as_of_ts]
            failures = failures[failures["datetime"] <= as_of_ts]
            maint = maint[maint["datetime"] <= as_of_ts]

        m_err = (
            errors[errors["machineID"] == machine_id]
            .sort_values("datetime", ascending=False)
            .head(20)
        )
        m_fail = (
            failures[failures["machineID"] == machine_id]
            .sort_values("datetime", ascending=False)
            .head(20)
        )
        m_maint = (
            maint[maint["machineID"] == machine_id]
            .sort_values("datetime", ascending=False)
            .head(20)
        )

        return {
            "machine": machine_item,
            "sensor_availability": {},
            "recent_errors": [
                {"datetime": str(r["datetime"]), "error_id": str(r["errorID"])}
                for _, r in m_err.iterrows()
            ],
            "recent_failures": [
                {"datetime": str(r["datetime"]), "failure": str(r["failure"])}
                for _, r in m_fail.iterrows()
            ],
            "recent_maintenance": [
                {"datetime": str(r["datetime"]), "comp": str(r["comp"])}
                for _, r in m_maint.iterrows()
            ],
        }

    def get_machine_sensors(
        self,
        machine_id: int,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        if machine_id not in self.get_machine_ids():
            raise MachineNotFoundError(f"Machine ID {machine_id} not found.")

        machines = self.get_machines_df()
        model_name = str(machines.loc[machines["machineID"] == machine_id, "model"].iloc[0])

        telem = self.get_telemetry_df()
        m_telem = telem[telem["machineID"] == machine_id].sort_values("datetime")
        if as_of:
            as_of_ts = pd.to_datetime(as_of)
            filtered = m_telem[m_telem["datetime"] <= as_of_ts]
            if not filtered.empty:
                m_telem = filtered
            else:
                m_telem = m_telem.head(1)

        min_dt = m_telem["datetime"].min()
        max_dt = m_telem["datetime"].max()

        start_ts = pd.to_datetime(start_date) if start_date else max(min_dt, max_dt - pd.Timedelta(days=14))
        end_ts = min(pd.to_datetime(end_date), max_dt) if end_date else max_dt
        if start_ts > end_ts:
            if as_of:
                start_ts = max(min_dt, max_dt - pd.Timedelta(days=14))
                end_ts = max_dt
            else:
                raise ValueError("start_date must be earlier than or equal to end_date.")

        window = m_telem[(m_telem["datetime"] >= start_ts) & (m_telem["datetime"] <= end_ts)]
        if window.empty:
            window = m_telem.tail(168)

        # Downsample cleanly when large windows are selected so charts remain responsive.
        span_hours = (window["datetime"].max() - window["datetime"].min()).total_seconds() / 3600.0
        if span_hours > 24 * 60:
            resolution = "daily_mean"
            chart_df = (
                window.set_index("datetime")[["volt", "rotate", "pressure", "vibration"]]
                .resample("1D")
                .mean()
                .dropna()
                .reset_index()
            )
        elif span_hours > 24 * 14:
            resolution = "6h_mean"
            chart_df = (
                window.set_index("datetime")[["volt", "rotate", "pressure", "vibration"]]
                .resample("6h")
                .mean()
                .dropna()
                .reset_index()
            )
        else:
            resolution = "hourly"
            chart_df = window[["datetime", "volt", "rotate", "pressure", "vibration"]].copy()

        summary_stats: dict[str, dict[str, float]] = {}
        for col in ("volt", "rotate", "pressure", "vibration"):
            s = window[col]
            summary_stats[col] = {
                "mean": round(float(s.mean()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "std": round(float(s.std()) if len(s) > 1 else 0.0, 2),
            }

        series = [
            {
                "datetime": str(r["datetime"]),
                "volt": round(float(r["volt"]), 2),
                "rotate": round(float(r["rotate"]), 2),
                "pressure": round(float(r["pressure"]), 2),
                "vibration": round(float(r["vibration"]), 2),
            }
            for _, r in chart_df.iterrows()
        ]

        return {
            "machine_id": machine_id,
            "model": model_name,
            "start_date": str(window["datetime"].min()),
            "end_date": str(window["datetime"].max()),
            "min_available_date": str(min_dt),
            "max_available_date": str(max_dt),
            "resolution": resolution,
            "point_count": len(series),
            "sensor_availability": {},
            "summary_stats": summary_stats,
            "series": series,
        }

    def get_overview_data(
        self,
        prediction_snapshot: dict[str, Any],
        as_of: str | None = None,
    ) -> dict[str, Any]:
        machines = self.get_machines_df()
        failures = self.get_failures_df()
        errors = self.get_errors_df()
        maint = self.get_maint_df()
        telem = self.get_telemetry_df()
        modeling = self.get_modeling_df()

        as_of_ts = pd.to_datetime(as_of) if as_of else None
        if as_of_ts is not None:
            failures = failures[failures["datetime"] <= as_of_ts]
            errors = errors[errors["datetime"] <= as_of_ts]
            maint = maint[maint["datetime"] <= as_of_ts]
            telem = telem[telem["datetime"] <= as_of_ts]
            # Only targets whose full 24h outcome window has elapsed are observable at as_of_ts.
            completed_modeling = modeling[
                modeling["datetime"] <= (as_of_ts - pd.Timedelta(hours=24))
            ]
        else:
            completed_modeling = modeling

        total_machines = int(len(machines))
        preds = prediction_snapshot.get("predictions", [])
        model_available = bool(prediction_snapshot.get("model_available", False))

        failing_pred = sum(1 for p in preds if p["predicted_class"] == 1)
        healthy_pred = sum(1 for p in preds if p["predicted_class"] == 0)
        high_critical_alerts = [
            p for p in preds if p["risk_level"] in ("Critical", "High", "Medium")
        ]

        # Historical failure rate over completed observation windows (never leaking future target).
        hist_failure_events = int(len(failures))
        hist_pos_hours = int(completed_modeling["target"].sum()) if not completed_modeling.empty else 0
        hist_total_hours = int(len(completed_modeling))
        hist_failure_rate_pct = round(100.0 * hist_pos_hours / hist_total_hours, 2) if hist_total_hours else 0.0

        # Health distribution from current model predictions.
        tier_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        for p in preds:
            tier = p["risk_level"]
            if tier in tier_counts:
                tier_counts[tier] += 1
        health_distribution = [
            {"tier": tier, "count": count} for tier, count in tier_counts.items()
        ]

        # Monthly historical failure & error trends.
        fail_monthly = (
            failures.assign(month=failures["datetime"].dt.to_period("M").astype(str))
            .groupby("month")
            .size()
            .rename("failures")
        )
        err_monthly = (
            errors.assign(month=errors["datetime"].dt.to_period("M").astype(str))
            .groupby("month")
            .size()
            .rename("errors")
        )
        trend_df = pd.concat([fail_monthly, err_monthly], axis=1).fillna(0).sort_index()
        failure_trends_over_time = [
            {
                "month": str(idx),
                "failures": int(r["failures"]),
                "errors": int(r["errors"]),
            }
            for idx, r in trend_df.iterrows()
        ]

        # Machine model comparison (fleet + historical failures + predicted at-risk).
        fail_by_machine = failures.groupby("machineID").size().rename("hist_failures")
        m_merged = machines.merge(fail_by_machine, on="machineID", how="left").fillna(
            {"hist_failures": 0}
        )
        pred_by_mid = {p["machine_id"]: p for p in preds}
        m_merged["pred_at_risk"] = m_merged["machineID"].map(
            lambda mid: 1
            if pred_by_mid.get(int(mid), {}).get("risk_level") in ("High", "Critical")
            else 0
        )

        model_comparison_fleet = []
        for model_name, grp in m_merged.groupby("model"):
            model_comparison_fleet.append(
                {
                    "model": str(model_name),
                    "machine_count": int(len(grp)),
                    "avg_age": round(float(grp["age"].mean()), 1),
                    "historical_failures": int(grp["hist_failures"].sum()),
                    "current_high_risk": int(grp["pred_at_risk"].sum()),
                }
            )
        model_comparison_fleet.sort(key=lambda x: x["model"])

        # Recent maintenance activity.
        recent_maint = (
            maint.sort_values("datetime", ascending=False)
            .head(12)
            .merge(machines[["machineID", "model"]], on="machineID", how="left")
        )
        recent_maintenance_activity = [
            {
                "datetime": str(r["datetime"]),
                "machine_id": int(r["machineID"]),
                "model": str(r["model"]),
                "component": str(r["comp"]),
            }
            for _, r in recent_maint.iterrows()
        ]

        maintenance_alerts = [
            {
                "machine_id": p["machine_id"],
                "model": p["model"],
                "risk_level": p["risk_level"],
                "failure_probability": p["failure_probability"],
                "error_count_24h": p["error_count_24h"],
                "days_since_maint": p["days_since_maint"],
                "recommended_action": p["recommended_action"],
            }
            for p in high_critical_alerts[:10]
        ]

        min_dt = str(telem["datetime"].min()) if not telem.empty else str(modeling["datetime"].min())
        max_dt = str(as_of_ts) if as_of_ts is not None else str(modeling["datetime"].max())
        return {
            "data_scope": "historical_simulation_replay" if as_of else "historical_azure_pdm",
            "dataset_date_range": [min_dt, max_dt],
            "latest_snapshot_timestamp": prediction_snapshot.get("snapshot_timestamp") or max_dt,
            "model_available": model_available,
            "model_error": prediction_snapshot.get("model_error"),
            "kpis": {
                "total_machines": total_machines,
                "predicted_healthy_machines": healthy_pred,
                "predicted_failing_machines": failing_pred,
                "historical_failure_events": hist_failure_events,
                "historical_failure_window_rate_pct": hist_failure_rate_pct,
                "active_maintenance_alerts": len(high_critical_alerts),
                "total_historical_errors": int(len(errors)),
            },
            "health_distribution": health_distribution,
            "failure_trends_over_time": failure_trends_over_time,
            "model_comparison_fleet": model_comparison_fleet,
            "recent_maintenance_activity": recent_maintenance_activity,
            "maintenance_alerts": maintenance_alerts,
        }


data_service = DataService()
