"""Overview dashboard API router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from schemas.dashboard import OverviewResponse
from services.data_service import DataNotAvailableError, data_service
from services.prediction_service import prediction_service
from services.simulation_service import simulation_service

router = APIRouter(prefix="/api", tags=["overview"])


@router.get("/overview", response_model=OverviewResponse)
def get_overview(as_of: str | None = Query(default=None, description="Optional snapshot timestamp")):
    """Return overview KPIs, model health distribution, historical failure trends, and alerts."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        pred_snapshot = prediction_service.predict_fleet_snapshot(as_of=effective_as_of)
        return data_service.get_overview_data(pred_snapshot, as_of=effective_as_of)
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to compute overview metrics.") from exc
