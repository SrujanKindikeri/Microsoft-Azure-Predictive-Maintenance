"""
main.py
-------
FastAPI entry point for the Microsoft Azure Predictive Maintenance Dashboard.

Run from backend/:
    python -m uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
for _p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from api import machines, maintenance, model_performance, overview, predictions, simulation
from schemas.dashboard import HealthResponse
from services.data_service import data_service
from services.prediction_service import prediction_service
from utils.config import get_backend_logger

logger = get_backend_logger("main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up model status check on startup without crashing if artifact is absent."""
    status = prediction_service.get_model_status()
    logger.info(
        "Dashboard backend started — model_loaded=%s, model_name=%s",
        status["model_loaded"],
        status["model_name"],
    )
    yield


app = FastAPI(
    title="Microsoft Azure Predictive Maintenance API",
    description="REST API powering the Apple-style Predictive Maintenance Dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_env_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys([*_default_origins, *_env_origins])),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Ensure internal tracebacks or filesystem paths are never leaked to clients."""
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Report API, trained model, and dataset readiness."""
    model_status = prediction_service.get_model_status()
    ds_loaded = data_service.is_dataset_loaded()
    overall = "ok" if (model_status["model_loaded"] and ds_loaded) else "degraded"
    return HealthResponse(
        status=overall,
        model_loaded=model_status["model_loaded"],
        model_name=model_status["model_name"],
        model_error=model_status["model_error"],
        dataset_loaded=ds_loaded,
        data_scope="historical_azure_pdm",
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


app.include_router(overview.router)
app.include_router(machines.router)
app.include_router(predictions.router)
app.include_router(model_performance.router)
app.include_router(maintenance.router)
app.include_router(simulation.router)
