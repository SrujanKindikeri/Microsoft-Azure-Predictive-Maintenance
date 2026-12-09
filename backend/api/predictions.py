"""Failure prediction API router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from schemas.dashboard import PredictionInput, PredictionOutput, PredictionsResponse
from services.data_service import DataNotAvailableError
from services.prediction_service import ModelUnavailableError, prediction_service
from services.simulation_service import simulation_service

router = APIRouter(prefix="/api", tags=["predictions"])


@router.post("/predict", response_model=PredictionOutput)
def predict_single_machine(payload: PredictionInput):
    """Run real inference using Module V best_model.pkl for a 16-feature payload."""
    try:
        return prediction_service.predict_single(payload)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction execution failed.") from exc


@router.get("/predictions", response_model=PredictionsResponse)
def get_fleet_predictions(
    as_of: str | None = Query(default=None, description="Historical snapshot timestamp"),
):
    """Return machine-wise predictions across all 100 machines without target/future leakage."""
    try:
        effective_as_of = as_of or simulation_service.get_active_timestamp_str()
        return prediction_service.predict_fleet_snapshot(as_of=effective_as_of)
    except DataNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to compute fleet predictions.") from exc
