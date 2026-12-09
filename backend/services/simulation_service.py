"""
simulation_service.py
---------------------
Shared Historical Time-Based Simulation Engine.

Replays the actual Azure PdM timeline (hourly timestamps from
``PdM_telemetry.csv``, 2015-01-01 06:00:00 -> 2016-01-01 06:00:00) using an
independent simulated clock that advances by ``speed`` hours per real second
(1x, 5x, 10x, 30x) while running.

Guarantees:
- Never generates synthetic telemetry or events.
- Exposes a single shared state so all dashboard endpoints/pages render the
  exact same simulated timestamp.
- Never leaks future telemetry, future errors, future failures, future
  maintenance records, or target labels.
"""

from __future__ import annotations

import time
from threading import RLock
from typing import Any

import pandas as pd

from services.data_service import DataService, data_service
from services.prediction_service import PredictionService, prediction_service
from utils.config import get_backend_logger

logger = get_backend_logger("services.simulation_service")

VALID_SPEEDS: tuple[int, ...] = (1, 5, 10, 30)
DEFAULT_WARM_START_OFFSET: int = 23  # 2015-01-02 05:00:00 (first full 24h rolling window)


class SimulationService:
    """Thread-safe shared historical simulation clock and replay service."""

    def __init__(
        self,
        ds: DataService | None = None,
        ps: PredictionService | None = None,
    ) -> None:
        self._lock = RLock()
        self._data_service = ds or data_service
        self._prediction_service = ps or prediction_service

        self._timeline: list[pd.Timestamp] = []
        self._months: list[str] = []
        self._active: bool = False
        self._status: str = "idle"
        self._step_index: int = 0
        self._speed: int = 1
        self._last_tick_mono: float | None = None
        self._fractional_hours: float = 0.0

    def _ensure_timeline(self) -> None:
        with self._lock:
            if self._timeline:
                return
            telem = self._data_service.get_telemetry_df()
            unique_ts = sorted(pd.to_datetime(telem["datetime"]).unique())
            if not unique_ts:
                raise RuntimeError("Telemetry timeline is empty.")
            self._timeline = [pd.Timestamp(ts) for ts in unique_ts]
            self._months = sorted(
                pd.Series(self._timeline).dt.to_period("M").astype(str).unique().tolist()
            )
            self._step_index = min(DEFAULT_WARM_START_OFFSET, len(self._timeline) - 1)
            logger.info(
                "Simulation timeline initialized: %d hourly steps (%s -> %s)",
                len(self._timeline),
                self._timeline[0],
                self._timeline[-1],
            )

    def reset_internal(self) -> None:
        """Reset timeline cache (used in tests)."""
        with self._lock:
            self._timeline = []
            self._months = []
            self._active = False
            self._status = "idle"
            self._step_index = 0
            self._speed = 1
            self._last_tick_mono = None
            self._fractional_hours = 0.0

    def _advance_clock_locked(self) -> None:
        """Advance simulated index based on elapsed monotonic time when running."""
        if self._status != "running" or self._last_tick_mono is None:
            return
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_tick_mono)
        self._last_tick_mono = now
        self._fractional_hours += elapsed * float(self._speed)
        whole_steps = int(self._fractional_hours)
        if whole_steps > 0:
            self._fractional_hours -= whole_steps
            new_idx = self._step_index + whole_steps
            if new_idx >= len(self._timeline) - 1:
                self._step_index = len(self._timeline) - 1
                self._status = "completed"
                self._last_tick_mono = None
                self._fractional_hours = 0.0
            else:
                self._step_index = new_idx

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def get_active_timestamp_str(self) -> str | None:
        """Return current simulated timestamp if simulation mode is active, else None."""
        with self._lock:
            if not self._active:
                return None
            self._ensure_timeline()
            self._advance_clock_locked()
            return str(self._timeline[self._step_index])

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            self._advance_clock_locked()
            ts = self._timeline[self._step_index]
            total = len(self._timeline)
            progress = round(100.0 * self._step_index / max(1, total - 1), 2)
            warm_ts = self._timeline[min(DEFAULT_WARM_START_OFFSET, total - 1)]
            return {
                "active": self._active,
                "status": self._status,
                "current_timestamp": str(ts),
                "current_date": ts.strftime("%Y-%m-%d"),
                "current_month": ts.strftime("%Y-%m"),
                "speed": self._speed,
                "step_index": self._step_index,
                "total_steps": total,
                "progress_pct": progress,
                "min_timestamp": str(self._timeline[0]),
                "max_timestamp": str(self._timeline[-1]),
                "available_months": list(self._months),
                "model_warmed_up": ts >= warm_ts,
                "data_scope": "historical_simulation_replay",
            }

    def start(self, timestamp: str | None = None, month: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            if timestamp or month:
                self._seek_locked(timestamp=timestamp, month=month, step=None)
            elif self._step_index >= len(self._timeline) - 1:
                self._step_index = min(DEFAULT_WARM_START_OFFSET, len(self._timeline) - 1)
            self._active = True
            self._status = "running"
            self._fractional_hours = 0.0
            self._last_tick_mono = time.monotonic()
            logger.info(
                "Simulation started at %s (speed=%dx)",
                self._timeline[self._step_index],
                self._speed,
            )
            return self.get_status()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            self._advance_clock_locked()
            if self._status == "running":
                self._status = "paused"
            self._last_tick_mono = None
            self._fractional_hours = 0.0
            logger.info("Simulation paused at %s", self._timeline[self._step_index])
            return self.get_status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            self._active = True
            if self._step_index >= len(self._timeline) - 1:
                self._step_index = min(DEFAULT_WARM_START_OFFSET, len(self._timeline) - 1)
            self._status = "running"
            self._fractional_hours = 0.0
            self._last_tick_mono = time.monotonic()
            logger.info("Simulation resumed at %s (speed=%dx)", self._timeline[self._step_index], self._speed)
            return self.get_status()

    def reset(self, exit_simulation: bool = False) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            self._step_index = min(DEFAULT_WARM_START_OFFSET, len(self._timeline) - 1)
            self._fractional_hours = 0.0
            self._last_tick_mono = None
            if exit_simulation:
                self._active = False
                self._status = "idle"
                logger.info("Simulation exited back to full dataset view.")
            else:
                self._active = True
                self._status = "paused"
                logger.info("Simulation reset to %s (paused).", self._timeline[self._step_index])
            return self.get_status()

    def set_speed(self, speed: int) -> dict[str, Any]:
        if speed not in VALID_SPEEDS:
            raise ValueError(f"Unsupported simulation speed '{speed}'. Expected one of {VALID_SPEEDS}.")
        with self._lock:
            self._ensure_timeline()
            self._advance_clock_locked()
            self._speed = int(speed)
            logger.info("Simulation speed set to %dx", self._speed)
            return self.get_status()

    def _seek_locked(
        self,
        timestamp: str | None = None,
        month: str | None = None,
        step: int | None = None,
    ) -> None:
        total = len(self._timeline)
        if step is not None:
            self._step_index = max(0, min(total - 1, self._step_index + int(step)))
        elif month is not None:
            if month not in self._months:
                raise ValueError(f"Month '{month}' is outside dataset range ({self._months[0]} to {self._months[-1]}).")
            target_ts = next(
                (i for i, ts in enumerate(self._timeline) if ts.strftime("%Y-%m") == month),
                0,
            )
            # If jumping to the first month (2015-01), start at hour 23 (first full 24h window) unless explicit timestamp given.
            if month == self._months[0] and target_ts < DEFAULT_WARM_START_OFFSET:
                target_ts = min(DEFAULT_WARM_START_OFFSET, total - 1)
            self._step_index = target_ts
        elif timestamp is not None:
            parsed = pd.to_datetime(timestamp, errors="coerce")
            if pd.isna(parsed):
                raise ValueError(f"Invalid timestamp '{timestamp}'.")
            if parsed < self._timeline[0] or parsed > self._timeline[-1]:
                raise ValueError(
                    f"Timestamp '{parsed}' is outside dataset range "
                    f"[{self._timeline[0]} -> {self._timeline[-1]}]."
                )
            # Snap to closest timestamp <= parsed.
            idx = 0
            for i, ts in enumerate(self._timeline):
                if ts <= parsed:
                    idx = i
                else:
                    break
            self._step_index = idx
        else:
            raise ValueError("Must provide 'timestamp', 'month', or 'step' when seeking.")

        self._fractional_hours = 0.0
        if self._status == "running":
            self._last_tick_mono = time.monotonic()
            if self._step_index >= total - 1:
                self._status = "completed"
                self._last_tick_mono = None
        elif self._status in ("idle", "completed"):
            self._status = "paused"

    def seek(
        self,
        timestamp: str | None = None,
        month: str | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_timeline()
            self._active = True
            self._seek_locked(timestamp=timestamp, month=month, step=step)
            logger.info("Simulation sought to %s (step=%d)", self._timeline[self._step_index], self._step_index)
            return self.get_status()

    def get_simulation_data(self) -> dict[str, Any]:
        """
        Return the complete historical replay snapshot at the current simulated time:
        telemetry up to ``t``, error/failure/maintenance counts up to ``t``,
        and Module V model predictions at ``t`` (without future leakage).
        """
        status = self.get_status()
        sim_ts = pd.Timestamp(status["current_timestamp"])

        telem = self._data_service.get_telemetry_df()
        errors = self._data_service.get_errors_df()
        failures = self._data_service.get_failures_df()
        maint = self._data_service.get_maint_df()

        telem_up_to = telem[telem["datetime"] <= sim_ts]
        err_up_to = errors[errors["datetime"] <= sim_ts]
        fail_up_to = failures[failures["datetime"] <= sim_ts]
        maint_up_to = maint[maint["datetime"] <= sim_ts]

        current_telem = telem[telem["datetime"] == sim_ts].sort_values("machineID")
        telemetry_sample = [
            {
                "machine_id": int(r["machineID"]),
                "datetime": str(r["datetime"]),
                "volt": round(float(r["volt"]), 2),
                "rotate": round(float(r["rotate"]), 2),
                "pressure": round(float(r["pressure"]), 2),
                "vibration": round(float(r["vibration"]), 2),
            }
            for _, r in current_telem.head(20).iterrows()
        ]

        recent_errors = [
            {
                "datetime": str(r["datetime"]),
                "machine_id": int(r["machineID"]),
                "error_id": str(r["errorID"]),
            }
            for _, r in err_up_to.sort_values("datetime", ascending=False).head(10).iterrows()
        ]
        recent_failures = [
            {
                "datetime": str(r["datetime"]),
                "machine_id": int(r["machineID"]),
                "failure": str(r["failure"]),
            }
            for _, r in fail_up_to.sort_values("datetime", ascending=False).head(10).iterrows()
        ]
        recent_maint = [
            {
                "datetime": str(r["datetime"]),
                "machine_id": int(r["machineID"]),
                "comp": str(r["comp"]),
            }
            for _, r in maint_up_to.sort_values("datetime", ascending=False).head(10).iterrows()
        ]

        predictions = self._prediction_service.predict_fleet_snapshot(as_of=str(sim_ts))

        return {
            "simulation": status,
            "events_up_to_time": {
                "telemetry_rows_processed": int(len(telem_up_to)),
                "errors_recorded": int(len(err_up_to)),
                "failures_recorded": int(len(fail_up_to)),
                "maintenance_events_recorded": int(len(maint_up_to)),
                "recent_errors": recent_errors,
                "recent_failures": recent_failures,
                "recent_maintenance": recent_maint,
            },
            "predictions": predictions,
            "telemetry_sample": telemetry_sample,
        }


simulation_service = SimulationService()
