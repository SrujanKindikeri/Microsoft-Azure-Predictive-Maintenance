"""
config.py
---------
Path resolution, logging setup, and operational risk rules for the FastAPI backend.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
BACKEND_DIR: Path = Path(__file__).resolve().parents[1]

DATA_RAW_DIR: Path = Path(os.getenv("DATA_RAW_DIR", str(PROJECT_ROOT / "data" / "raw")))
DATA_PROCESSED_DIR: Path = Path(
    os.getenv("DATA_PROCESSED_DIR", str(PROJECT_ROOT / "data" / "processed"))
)
DATA_INTERIM_DIR: Path = Path(
    os.getenv("DATA_INTERIM_DIR", str(PROJECT_ROOT / "data" / "interim"))
)
ARTIFACTS_M5_DIR: Path = Path(
    os.getenv("ARTIFACTS_M5_DIR", str(PROJECT_ROOT / "artifacts" / "module_5"))
)

BEST_MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_M5_DIR / "best_model.pkl")))
BEST_MODEL_META_PATH: Path = ARTIFACTS_M5_DIR / "best_model_metadata.json"
FEATURE_METADATA_PATH: Path = ARTIFACTS_M5_DIR / "feature_metadata.json"
M5_RESULTS_DIR: Path = ARTIFACTS_M5_DIR / "results"
M5_MODELS_DIR: Path = ARTIFACTS_M5_DIR / "models"

LOG_DIR: Path = PROJECT_ROOT / "logs" / "dashboard"

ALLOWED_MACHINE_MODELS: tuple[str, ...] = ("model1", "model2", "model3", "model4")

DISCLAIMER_TEXT: str = (
    "Model probabilities reflect statistical scores from the trained Random Forest "
    "pipeline on historical Azure PdM features and are not calibrated physical failure guarantees."
)


def get_backend_logger(name: str = "dashboard") -> logging.Logger:
    """Configure and return a rotating logger under ``dashboard``."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("dashboard")
    root_logger.setLevel(logging.INFO)
    if not root_logger.handlers:
        root_logger.propagate = False
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_h = logging.StreamHandler()
        stream_h.setLevel(logging.INFO)
        stream_h.setFormatter(fmt)
        file_h = RotatingFileHandler(
            LOG_DIR / "dashboard.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_h.setLevel(logging.INFO)
        file_h.setFormatter(fmt)
        root_logger.addHandler(stream_h)
        root_logger.addHandler(file_h)

    short = name.replace("backend.", "")
    if short == "dashboard":
        return root_logger
    return logging.getLogger(f"dashboard.{short}")


def classify_risk_level(probability: float) -> str:
    """
    Map failure probability [0.0, 1.0] to operational dashboard risk tiers:
    - Low: < 30%
    - Medium: 30% - 59.99%
    - High: 60% - 79.99%
    - Critical: >= 80%
    """
    pct = probability * 100.0
    if pct >= 80.0:
        return "Critical"
    if pct >= 60.0:
        return "High"
    if pct >= 30.0:
        return "Medium"
    return "Low"


def recommended_action_for_risk(
    risk_level: str,
    error_count_24h: float = 0.0,
    days_since_maint: float = 0.0,
) -> str:
    """Return a concise, deterministic operational recommendation."""
    if risk_level == "Critical":
        return "Immediate shutdown inspection recommended; check vibration, pressure, and active error logs."
    if risk_level == "High":
        return "Schedule priority inspection within 12 hours and prepare replacement components."
    if risk_level == "Medium":
        if error_count_24h >= 1:
            return "Increase monitoring cadence and review recent 24h error codes during next shift."
        return "Monitor sensor trends closely and plan preventive check at next maintenance window."
    if days_since_maint >= 60:
        return "Routine operation; verify upcoming scheduled preventive maintenance interval."
    return "Continue normal operation under standard telemetry monitoring."
