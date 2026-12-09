"""Maintenance insights API router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from schemas.dashboard import MaintenanceResponse
from services.data_service import DataNotAvailableError
from services.maintenance_service import maintenance_service
from services.simulation_service import simulation_service

router = APIRouter(prefix="/api", tags=["maintenance"])


@router.get("/maintenance", response_model=MaintenanceResponse)
def get_maintenance_insights(
    as_of: str | None = Query(default=None, description="Optional snapshot timestamp"),
):
    """Return historical failures, error trends, maintenance logs, and rule-based alerts."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        return maintenance_service.get_maintenance_insights(as_of=effective_as_of)
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to load maintenance insights.") from exc
