"""
dashboard.py
------------
Pydantic request and response models for the Predictive Maintenance FastAPI API.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_error: str | None = None
    dataset_loaded: bool
    data_scope: str
    timestamp_utc: str


class PredictionInput(BaseModel):
    """Exact 16 raw input features expected by artifacts/module_5/best_model.pkl."""

    volt: float = Field(..., description="Instantaneous voltage reading (V)")
    rotate: float = Field(..., description="Rotational speed (RPM)")
    pressure: float = Field(..., description="Sensor pressure reading")
    vibration: float = Field(..., description="Vibration measurement")
    volt_mean_24h: float = Field(..., description="Trailing 24h mean voltage")
    volt_std_24h: float = Field(..., ge=0.0, description="Trailing 24h voltage std dev")
    rotate_mean_24h: float = Field(..., description="Trailing 24h mean rotation")
    rotate_std_24h: float = Field(..., ge=0.0, description="Trailing 24h rotation std dev")
    pressure_mean_24h: float = Field(..., description="Trailing 24h mean pressure")
    pressure_std_24h: float = Field(..., ge=0.0, description="Trailing 24h pressure std dev")
    vibration_mean_24h: float = Field(..., description="Trailing 24h mean vibration")
    vibration_std_24h: float = Field(..., ge=0.0, description="Trailing 24h vibration std dev")
    error_count_24h: float = Field(..., ge=0.0, description="Errors recorded in trailing 24h")
    days_since_maint: float = Field(..., ge=0.0, description="Days elapsed since last maintenance")
    model: Literal["model1", "model2", "model3", "model4"] = Field(
        ..., description="Machine model identifier"
    )
    age: float = Field(..., ge=0.0, le=100.0, description="Machine age in years")

    @field_validator(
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
        "age",
    )
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Value must be finite (not NaN or infinity).")
        return float(v)


class PredictionOutput(BaseModel):
    predicted_class: int
    status_label: str
    failure_probability: float | None
    normal_probability: float | None
    risk_level: str
    recommended_action: str
    model_name: str
    supports_probabilities: bool
    feature_order_used: list[str]
    disclaimer: str


class MachinePredictionItem(BaseModel):
    machine_id: int
    model: str
    age: int
    snapshot_timestamp: str
    volt: float
    rotate: float
    pressure: float
    vibration: float
    error_count_24h: float
    days_since_maint: float
    predicted_class: int
    failure_probability: float | None
    normal_probability: float | None
    risk_level: str
    health_status: str
    recommended_action: str


class PredictionsResponse(BaseModel):
    model_available: bool
    model_name: str | None = None
    model_error: str | None = None
    snapshot_timestamp: str | None = None
    available_snapshots: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)
    predictions: list[MachinePredictionItem] = Field(default_factory=list)
    disclaimer: str


class MachineSummary(BaseModel):
    machine_id: int
    model: str
    age: int
    latest_timestamp: str
    volt: float
    rotate: float
    pressure: float
    vibration: float
    error_count_24h: float
    days_since_maint: float
    historical_failures: int
    historical_errors: int
    historical_maint_events: int
    predicted_class: int | None = None
    failure_probability: float | None = None
    risk_level: str = "Unknown"
    health_status: str = "Unknown"


class MachinesListResponse(BaseModel):
    total: int
    data_scope: str
    date_range: list[str]
    machines: list[MachineSummary]


class SensorAvailability(BaseModel):
    volt: bool = True
    rotate: bool = True
    pressure: bool = True
    vibration: bool = True
    temperature: bool = False
    torque: bool = False
    tool_wear: bool = False
    note: str = (
        "Azure PdM telemetry contains volt, rotate, pressure, and vibration. "
        "Temperature, torque, and tool wear are not present in this dataset."
    )


class MachineDetailResponse(BaseModel):
    machine: MachineSummary
    sensor_availability: SensorAvailability
    recent_errors: list[dict[str, Any]]
    recent_failures: list[dict[str, Any]]
    recent_maintenance: list[dict[str, Any]]


class SensorPoint(BaseModel):
    datetime: str
    volt: float
    rotate: float
    pressure: float
    vibration: float


class MachineSensorsResponse(BaseModel):
    machine_id: int
    model: str
    start_date: str
    end_date: str
    min_available_date: str
    max_available_date: str
    resolution: str
    point_count: int
    sensor_availability: SensorAvailability
    summary_stats: dict[str, dict[str, float]]
    series: list[SensorPoint]


class OverviewResponse(BaseModel):
    data_scope: str
    dataset_date_range: list[str]
    latest_snapshot_timestamp: str
    model_available: bool
    model_error: str | None = None
    kpis: dict[str, Any]
    health_distribution: list[dict[str, Any]]
    failure_trends_over_time: list[dict[str, Any]]
    model_comparison_fleet: list[dict[str, Any]]
    recent_maintenance_activity: list[dict[str, Any]]
    maintenance_alerts: list[dict[str, Any]]


class ModelPerformanceResponse(BaseModel):
    best_model_name: str
    best_hyperparameters: dict[str, Any]
    selection_rationale: str
    validation_strategy: dict[str, Any]
    comparison: list[dict[str, Any]]
    confusion_matrices: dict[str, Any]
    tuning_summary: list[dict[str, Any]]
    curves_available: bool
    roc_curves: dict[str, list[dict[str, float]]] = Field(default_factory=dict)
    pr_curves: dict[str, list[dict[str, float]]] = Field(default_factory=dict)


class MaintenanceResponse(BaseModel):
    data_scope: str
    historical_failures_summary: dict[str, Any]
    failures_by_component: list[dict[str, Any]]
    failure_trends: list[dict[str, Any]]
    error_type_trends: list[dict[str, Any]]
    error_totals: list[dict[str, Any]]
    recent_maintenance_history: list[dict[str, Any]]
    machine_failure_history: list[dict[str, Any]]
    inspection_recommendations: list[dict[str, Any]]
    methodology_note: str


class SimulationStatusResponse(BaseModel):
    active: bool
    status: Literal["idle", "running", "paused", "completed"]
    current_timestamp: str
    current_date: str
    current_month: str
    speed: Literal[1, 5, 10, 30]
    step_index: int
    total_steps: int
    progress_pct: float
    min_timestamp: str
    max_timestamp: str
    available_months: list[str]
    model_warmed_up: bool
    data_scope: str = "historical_simulation_replay"


class SimulationSpeedRequest(BaseModel):
    speed: Literal[1, 5, 10, 30]


class SimulationSeekRequest(BaseModel):
    timestamp: str | None = None
    month: str | None = None
    step: int | None = None


class SimulationDataResponse(BaseModel):
    simulation: SimulationStatusResponse
    events_up_to_time: dict[str, Any]
    predictions: PredictionsResponse
    telemetry_sample: list[dict[str, Any]]

