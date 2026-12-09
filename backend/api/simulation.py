"""
simulation.py
-------------
API routes controlling and querying the shared Historical Simulation engine.
"""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from schemas.dashboard import (
    SimulationDataResponse,
    SimulationSeekRequest,
    SimulationSpeedRequest,
    SimulationStatusResponse,
)
from services.simulation_service import simulation_service

router = APIRouter(prefix="/api/simulation", tags=["Simulation"])


class SimulationStartRequest(BaseModel):
    timestamp: str | None = None
    month: str | None = None


class SimulationResetRequest(BaseModel):
    exit_simulation: bool = False


@router.get("/status", response_model=SimulationStatusResponse)
def get_simulation_status():
    """Return current historical simulation clock status, speed, progress, and dataset bounds."""
    try:
        return simulation_service.get_status()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read simulation status: {exc}") from exc


@router.post("/start", response_model=SimulationStatusResponse)
def start_simulation(payload: SimulationStartRequest | None = Body(default=None)):
    """Start (or restart) historical simulation playback."""
    try:
        ts = payload.timestamp if payload else None
        month = payload.month if payload else None
        return simulation_service.start(timestamp=ts, month=month)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start simulation: {exc}") from exc


@router.post("/pause", response_model=SimulationStatusResponse)
def pause_simulation():
    """Pause the running simulation clock without losing the current simulated timestamp."""
    try:
        return simulation_service.pause()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to pause simulation: {exc}") from exc


@router.post("/resume", response_model=SimulationStatusResponse)
def resume_simulation():
    """Resume playback from the current paused simulated timestamp."""
    try:
        return simulation_service.resume()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to resume simulation: {exc}") from exc


@router.post("/reset", response_model=SimulationStatusResponse)
def reset_simulation(payload: SimulationResetRequest | None = Body(default=None)):
    """Reset simulation clock back to warm start, or exit simulation mode if exit_simulation=true."""
    try:
        exit_sim = bool(payload.exit_simulation) if payload else False
        return simulation_service.reset(exit_simulation=exit_sim)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to reset simulation: {exc}") from exc


@router.post("/speed", response_model=SimulationStatusResponse)
def set_simulation_speed(payload: SimulationSpeedRequest):
    """Update simulation playback speed (1x, 5x, 10x, or 30x simulated hours per real second)."""
    try:
        return simulation_service.set_speed(payload.speed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to update simulation speed: {exc}") from exc


@router.post("/seek", response_model=SimulationStatusResponse)
def seek_simulation(payload: SimulationSeekRequest):
    """Seek the simulation clock to a specific timestamp, month start, or relative +/- hour step."""
    try:
        return simulation_service.seek(
            timestamp=payload.timestamp,
            month=payload.month,
            step=payload.step,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to seek simulation: {exc}") from exc


@router.get("/data", response_model=SimulationDataResponse)
def get_simulation_data():
    """Return telemetry, historical events recorded up to t, and Module V predictions at simulated time t."""
    try:
        return simulation_service.get_simulation_data()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to compute simulation snapshot: {exc}") from exc
