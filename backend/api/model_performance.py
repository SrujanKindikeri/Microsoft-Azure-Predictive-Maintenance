"""Model performance API router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from schemas.dashboard import ModelPerformanceResponse
from services.model_service import model_service

router = APIRouter(prefix="/api", tags=["model-performance"])


@router.get("/model-performance", response_model=ModelPerformanceResponse)
def get_model_performance():
    """Return Module V evaluation metrics, confusion matrices, and real ROC/PR curves."""
    try:
        return model_service.get_model_performance()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Unable to load Module V evaluation results.") from exc
