"""Machine monitoring API router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from schemas.dashboard import (
    MachineDetailResponse,
    MachineSensorsResponse,
    MachinesListResponse,
    SensorAvailability,
)
from services.data_service import (
    DataNotAvailableError,
    MachineNotFoundError,
    data_service,
)
from services.prediction_service import prediction_service
from services.simulation_service import simulation_service

router = APIRouter(prefix="/api", tags=["machines"])


def _prediction_lookup(as_of: str | None = None) -> dict[int, dict]:
    snap = prediction_service.predict_fleet_snapshot(as_of=as_of)
    return {p["machine_id"]: p for p in snap.get("predictions", [])}


@router.get("/machines", response_model=MachinesListResponse)
def list_machines(as_of: str | None = Query(default=None, description="Optional snapshot timestamp")):
    """Return all 100 monitored machines with metadata, latest sensors, and model risk status."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        preds = _prediction_lookup(as_of=effective_as_of)
        return data_service.get_machines_summary(predictions_by_machine=preds, as_of=effective_as_of)
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to load machine list.") from exc


@router.get("/machines/{machine_id}", response_model=MachineDetailResponse)
def get_machine_detail(
    machine_id: int,
    as_of: str | None = Query(default=None, description="Optional snapshot timestamp"),
):
    """Return detailed metadata and recent activity logs for a single machine."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        preds = _prediction_lookup(as_of=effective_as_of)
        detail = data_service.get_machine_detail(
            machine_id,
            predictions_by_machine=preds,
            as_of=effective_as_of,
        )
        detail["sensor_availability"] = SensorAvailability()
        return detail
    except MachineNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to load machine details.") from exc


@router.get("/machines/{machine_id}/sensors", response_model=MachineSensorsResponse)
def get_machine_sensors(
    machine_id: int,
    start_date: str | None = Query(default=None, description="ISO start date/time"),
    end_date: str | None = Query(default=None, description="ISO end date/time"),
    as_of: str | None = Query(default=None, description="Optional snapshot timestamp"),
):
    """Return date-filtered sensor trends and summary stats for a machine."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        data = data_service.get_machine_sensors(
            machine_id=machine_id,
            start_date=start_date,
            end_date=end_date,
            as_of=effective_as_of,
        )
        data["sensor_availability"] = SensorAvailability()
        return data
    except MachineNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to load sensor telemetry.") from exc
