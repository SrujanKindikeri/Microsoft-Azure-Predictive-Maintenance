"""
maintenance_service.py
----------------------
Historical failure, error-type, and maintenance log analytics paired with
transparent rule-based inspection recommendations.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from services.data_service import DataService, data_service
from services.prediction_service import PredictionService, prediction_service
from utils.config import get_backend_logger

logger = get_backend_logger("services.maintenance_service")


class MaintenanceService:
    """Computes historical maintenance insights and rule-based inspection alerts."""

    def __init__(
        self,
        ds: DataService | None = None,
        ps: PredictionService | None = None,
    ) -> None:
        self._data_service = ds or data_service
        self._prediction_service = ps or prediction_service

    def get_maintenance_insights(self, as_of: str | None = None) -> dict[str, Any]:
        machines = self._data_service.get_machines_df()
        failures = self._data_service.get_failures_df()
        errors = self._data_service.get_errors_df()
        maint = self._data_service.get_maint_df()

        if as_of:
            as_of_ts = pd.to_datetime(as_of)
            failures = failures[failures["datetime"] <= as_of_ts]
            errors = errors[errors["datetime"] <= as_of_ts]
            maint = maint[maint["datetime"] <= as_of_ts]

        fleet_preds = self._prediction_service.predict_fleet_snapshot(as_of=as_of)
        pred_map = {p["machine_id"]: p for p in fleet_preds.get("predictions", [])}

        # Failures by component.
        comp_counts = failures["failure"].value_counts().reset_index()
        comp_counts.columns = ["component", "count"]
        failures_by_component = [
            {"component": str(r["component"]), "count": int(r["count"])}
            for _, r in comp_counts.iterrows()
        ]

        # Monthly failure counts.
        fail_monthly = (
            failures.assign(month=failures["datetime"].dt.to_period("M").astype(str))
            .groupby("month")
            .size()
            .sort_index()
        )
        failure_trends = [
            {"month": str(idx), "failures": int(val)} for idx, val in fail_monthly.items()
        ]

        # Error totals and monthly trends pivoted by errorID.
        err_totals_df = errors["errorID"].value_counts().reset_index()
        err_totals_df.columns = ["error_id", "count"]
        error_totals = [
            {"error_id": str(r["error_id"]), "count": int(r["count"])}
            for _, r in err_totals_df.iterrows()
        ]

        err_piv = (
            errors.assign(month=errors["datetime"].dt.to_period("M").astype(str))
            .pivot_table(index="month", columns="errorID", aggfunc="size", fill_value=0)
            .sort_index()
        )
        error_type_trends: list[dict[str, Any]] = []
        for idx, r in err_piv.iterrows():
            entry: dict[str, Any] = {"month": str(idx)}
            for col in err_piv.columns:
                entry[str(col)] = int(r[col])
            error_type_trends.append(entry)

        # Recent maintenance history.
        recent_m = (
            maint.sort_values("datetime", ascending=False)
            .head(30)
            .merge(machines[["machineID", "model", "age"]], on="machineID", how="left")
        )
        recent_maintenance_history = [
            {
                "datetime": str(r["datetime"]),
                "machine_id": int(r["machineID"]),
                "model": str(r["model"]),
                "age": int(r["age"]),
                "component": str(r["comp"]),
            }
            for _, r in recent_m.iterrows()
        ]

        # Machine-wise failure history.
        fail_by_mid = (
            failures.groupby("machineID")
            .agg(
                failure_count=("failure", "count"),
                last_failure=("datetime", "max"),
                components=("failure", lambda s: ", ".join(sorted(set(s.astype(str))))),
            )
            .reset_index()
        )
        err_by_mid = errors.groupby("machineID").size().rename("error_count")
        maint_by_mid = (
            maint.groupby("machineID")
            .agg(maint_count=("comp", "count"), last_maint=("datetime", "max"))
            .reset_index()
        )

        m_hist = (
            machines.merge(fail_by_mid, on="machineID", how="left")
            .merge(err_by_mid, on="machineID", how="left")
            .merge(maint_by_mid, on="machineID", how="left")
            .fillna({"failure_count": 0, "error_count": 0, "maint_count": 0, "components": "None"})
            .sort_values(["failure_count", "error_count"], ascending=[False, False])
        )

        machine_failure_history = []
        for _, r in m_hist.iterrows():
            mid = int(r["machineID"])
            pred = pred_map.get(mid)
            machine_failure_history.append(
                {
                    "machine_id": mid,
                    "model": str(r["model"]),
                    "age": int(r["age"]),
                    "failure_count": int(r["failure_count"]),
                    "error_count": int(r["error_count"]),
                    "maint_count": int(r["maint_count"]),
                    "components_failed": str(r["components"]),
                    "last_failure": str(r["last_failure"]) if pd.notna(r.get("last_failure")) else "None",
                    "last_maintenance": str(r["last_maint"]) if pd.notna(r.get("last_maint")) else "None",
                    "current_risk_level": pred["risk_level"] if pred else "Unknown",
                    "current_failure_probability": pred["failure_probability"] if pred else None,
                }
            )

        # Deterministic rule-based inspection recommendations (not an optimization solver).
        recommendations: list[dict[str, Any]] = []
        for item in machine_failure_history:
            mid = item["machine_id"]
            pred = pred_map.get(mid, {})
            prob = pred.get("failure_probability")
            risk = pred.get("risk_level", "Unknown")
            days_maint = float(pred.get("days_since_maint", 0.0)) if pred else 0.0
            err_24h = float(pred.get("error_count_24h", 0.0)) if pred else 0.0

            reasons: list[str] = []
            priority = "Low"
            if risk in ("Critical", "High"):
                reasons.append(f"Model risk tier is {risk} ({prob * 100:.1f}% score)")
                priority = risk
            elif risk == "Medium":
                reasons.append(f"Elevated model risk tier ({prob * 100:.1f}% score)")
                priority = "Medium"

            if err_24h >= 2:
                reasons.append(f"{int(err_24h)} errors recorded in trailing 24h")
                if priority == "Low":
                    priority = "Medium"

            if days_maint >= 75:
                reasons.append(f"{days_maint:.1f} days since last recorded maintenance")
                if priority == "Low":
                    priority = "Medium"

            if item["failure_count"] >= 12 and priority == "Low":
                reasons.append(f"High historical failure count ({item['failure_count']} total)")
                priority = "Monitor"

            if reasons:
                recommendations.append(
                    {
                        "machine_id": mid,
                        "model": item["model"],
                        "priority": priority,
                        "failure_probability": prob,
                        "historical_failures": item["failure_count"],
                        "days_since_maint": round(days_maint, 1),
                        "reasons": reasons,
                        "recommended_action": pred.get(
                            "recommended_action",
                            "Review maintenance logs and schedule routine inspection.",
                        ),
                    }
                )

        priority_rank = {"Critical": 0, "High": 1, "Medium": 2, "Monitor": 3, "Low": 4}
        recommendations.sort(
            key=lambda x: (
                priority_rank.get(x["priority"], 9),
                -(x["failure_probability"] or 0.0),
                -x["historical_failures"],
            )
        )

        return {
            "data_scope": "historical_simulation_replay" if as_of else "historical_azure_pdm",
            "historical_failures_summary": {
                "total_failures": int(len(failures)),
                "total_errors": int(len(errors)),
                "total_maintenance_events": int(len(maint)),
                "machines_with_failures": int(failures["machineID"].nunique()) if not failures.empty else 0,
            },
            "failures_by_component": failures_by_component,
            "failure_trends": failure_trends,
            "error_type_trends": error_type_trends,
            "error_totals": error_totals,
            "recent_maintenance_history": recent_maintenance_history,
            "machine_failure_history": machine_failure_history,
            "inspection_recommendations": recommendations[:25],
            "methodology_note": (
                "Inspection recommendations are generated from deterministic rules combining "
                "trained Module V model risk scores, trailing 24h error counts, days since last "
                "maintenance, and historical failure counts. They are decision-support alerts "
                "rather than a mathematically optimized maintenance schedule."
            ),
        }


maintenance_service = MaintenanceService()
