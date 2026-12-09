"""
test_simulation.py
------------------
Comprehensive test suite for the Historical Time-Based Simulation Mode:
- Timeline initialization & bounds (PdM_telemetry.csv: 2015-01-01 06:00 -> 2016-01-01 06:00)
- Start, Pause, Resume, Reset, Exit, Speed (1x/5x/10x/30x), Month/Date Seek, Step (-1h/+1h)
- Independent simulated clock progression proportional to playback speed
- Historical event ordering (telemetry, errors, failures, maintenance recorded <= t)
- Machine monitoring sensor clamping & updates at simulated timestamps
- Strict zero future-data leakage (mutating rows > t leaves predictions & KPIs identical)
- Shared clock synchronization across Overview, Machines, Predictions, and Maintenance
- Static preservation of Model Performance benchmark metrics
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.main import app
from services.data_service import data_service
from services.prediction_service import prediction_service
from services.simulation_service import simulation_service


@pytest.fixture(autouse=True)
def reset_simulation_state():
    """Ensure simulation clock starts clean and exits back to idle after each test."""
    simulation_service.reset_internal()
    yield
    simulation_service.reset_internal()
    data_service.clear_cache()
    prediction_service.reset()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


class TestSimulationControlsAndClock:
    def test_initial_status_and_dataset_bounds(self, client):
        resp = client.get("/api/simulation/status")
        assert resp.status_code == 200
        body = resp.json()

        assert body["active"] is False
        assert body["status"] == "idle"
        assert body["speed"] == 1
        assert body["total_steps"] == 8761
        assert body["min_timestamp"] == "2015-01-01 06:00:00"
        assert body["max_timestamp"] == "2016-01-01 06:00:00"
        assert body["current_timestamp"] == "2015-01-02 05:00:00"
        assert body["available_months"][0] == "2015-01"
        assert body["available_months"][-1] == "2016-01"
        assert len(body["available_months"]) == 13

    def test_start_pause_resume_reset_exit_lifecycle(self, client):
        # Start simulation
        s_resp = client.post("/api/simulation/start", json={})
        assert s_resp.status_code == 200
        s_body = s_resp.json()
        assert s_body["active"] is True
        assert s_body["status"] == "running"

        # Pause
        p_resp = client.post("/api/simulation/pause")
        assert p_resp.status_code == 200
        p_body = p_resp.json()
        assert p_body["active"] is True
        assert p_body["status"] == "paused"

        # Step forward +3 hours while paused
        step_resp = client.post("/api/simulation/seek", json={"step": 3})
        assert step_resp.status_code == 200
        assert step_resp.json()["current_timestamp"] == "2015-01-02 08:00:00"

        # Step backward -1 hour
        back_resp = client.post("/api/simulation/seek", json={"step": -1})
        assert back_resp.status_code == 200
        assert back_resp.json()["current_timestamp"] == "2015-01-02 07:00:00"

        # Resume
        r_resp = client.post("/api/simulation/resume")
        assert r_resp.status_code == 200
        assert r_resp.json()["status"] == "running"

        # Reset (stays active at warm start, paused)
        rst_resp = client.post("/api/simulation/reset", json={"exit_simulation": False})
        assert rst_resp.status_code == 200
        rst_body = rst_resp.json()
        assert rst_body["active"] is True
        assert rst_body["status"] == "paused"
        assert rst_body["current_timestamp"] == "2015-01-02 05:00:00"

        # Exit simulation back to full dataset mode
        exit_resp = client.post("/api/simulation/reset", json={"exit_simulation": True})
        assert exit_resp.status_code == 200
        exit_body = exit_resp.json()
        assert exit_body["active"] is False
        assert exit_body["status"] == "idle"

    def test_speed_progression_deterministic_clock(self, client, monkeypatch):
        fake_now = [1000.0]

        def fake_monotonic():
            return fake_now[0]

        monkeypatch.setattr("services.simulation_service.time.monotonic", fake_monotonic)

        start = client.post(
            "/api/simulation/start",
            json={"timestamp": "2015-02-01 00:00:00"},
        ).json()
        base_step = start["step_index"]

        # Advance 2.0 real seconds at 1x => +2 simulated hours
        fake_now[0] += 2.0
        st1 = client.get("/api/simulation/status").json()
        assert st1["step_index"] == base_step + 2

        # Switch to 30x and advance 1.0 real second => +30 simulated hours
        client.post("/api/simulation/speed", json={"speed": 30})
        fake_now[0] += 1.0
        st2 = client.get("/api/simulation/status").json()
        assert st2["speed"] == 30
        assert st2["step_index"] == base_step + 32

        # Unsupported speed fails cleanly
        bad_spd = client.post("/api/simulation/speed", json={"speed": 99})
        assert bad_spd.status_code == 422

    def test_month_and_date_selection_and_validation(self, client):
        m_resp = client.post("/api/simulation/seek", json={"month": "2015-07"})
        assert m_resp.status_code == 200
        m_body = m_resp.json()
        assert m_body["active"] is True
        assert m_body["current_month"] == "2015-07"
        assert m_body["current_timestamp"] == "2015-07-01 00:00:00"

        d_resp = client.post("/api/simulation/seek", json={"timestamp": "2015-10-15 14:00:00"})
        assert d_resp.status_code == 200
        assert d_resp.json()["current_timestamp"] == "2015-10-15 14:00:00"

        oob = client.post("/api/simulation/seek", json={"month": "2014-12"})
        assert oob.status_code == 400

        oob_ts = client.post("/api/simulation/seek", json={"timestamp": "2020-01-01 00:00:00"})
        assert oob_ts.status_code == 400


class TestHistoricalReplayAndSharedClock:
    def test_historical_event_ordering_and_monotonic_counts(self, client):
        timestamps = [
            "2015-01-02 05:00:00",
            "2015-04-15 12:00:00",
            "2015-09-01 06:00:00",
        ]
        prev_counts = (-1, -1, -1, -1)

        for ts in timestamps:
            client.post("/api/simulation/seek", json={"timestamp": ts})
            snap = client.get("/api/simulation/data").json()
            ev = snap["events_up_to_time"]

            cur_counts = (
                ev["telemetry_rows_processed"],
                ev["errors_recorded"],
                ev["failures_recorded"],
                ev["maintenance_events_recorded"],
            )
            assert all(c >= p for c, p in zip(cur_counts, prev_counts))
            prev_counts = cur_counts

            # Every returned historical event must have timestamp <= simulated time.
            for err in ev["recent_errors"]:
                assert err["datetime"] <= ts
            for fail in ev["recent_failures"]:
                assert fail["datetime"] <= ts
            for m in ev["recent_maintenance"]:
                assert m["datetime"] <= ts

            # Predictions must cover all 100 machines without target/leakage
            assert len(snap["predictions"]["predictions"]) == 100
            assert snap["predictions"]["snapshot_timestamp"] == ts

    def test_shared_clock_synchronizes_all_dashboard_pages(self, client):
        sim_ts = "2015-06-15 10:00:00"
        client.post("/api/simulation/seek", json={"timestamp": sim_ts})

        # Model performance stays static benchmark regardless of replay state.
        perf_idle_check = client.get("/api/model-performance").json()["best_model_name"]

        ov = client.get("/api/overview").json()
        mach = client.get("/api/machines").json()
        m1 = client.get("/api/machines/1").json()
        m1_sens = client.get("/api/machines/1/sensors").json()
        preds = client.get("/api/predictions").json()
        maint = client.get("/api/maintenance").json()

        assert ov["latest_snapshot_timestamp"] == sim_ts
        assert ov["dataset_date_range"][1] == sim_ts
        assert ov["data_scope"] == "historical_simulation_replay"

        assert mach["data_scope"] == "historical_simulation_replay"
        assert mach["date_range"][1] == sim_ts
        assert mach["machines"][0]["latest_timestamp"] == sim_ts

        assert m1["machine"]["latest_timestamp"] == sim_ts
        assert m1_sens["max_available_date"] == sim_ts
        assert all(pt["datetime"] <= sim_ts for pt in m1_sens["series"])

        assert preds["snapshot_timestamp"] == sim_ts
        assert len(preds["predictions"]) == 100
        assert all(s["timestamp"] <= sim_ts for s in preds["available_snapshots"])

        assert maint["data_scope"] == "historical_simulation_replay"
        assert perf_idle_check == "Random Forest"

    def test_zero_future_data_leakage_at_warmup_and_midyear(self, client):
        """
        Mutate all dataset rows with datetime > t to extreme garbage / 1-targets / fake events.
        Verify predictions, overview KPIs, and maintenance metrics at t remain IDENTICAL.
        """
        for test_ts in ("2015-01-01 06:00:00", "2015-05-10 08:00:00"):
            data_service.clear_cache()
            prediction_service.reset()
            client.post("/api/simulation/seek", json={"timestamp": test_ts})

            base_preds = client.get("/api/predictions").json()["predictions"]
            base_ov = client.get("/api/overview").json()["kpis"]
            base_maint = client.get("/api/maintenance").json()["historical_failures_summary"]

            # Corrupt all strictly future rows (> test_ts) in memory.
            cutoff = pd.Timestamp(test_ts)
            telem = data_service.get_telemetry_df()
            errors = data_service.get_errors_df()
            failures = data_service.get_failures_df()
            maint = data_service.get_maint_df()
            modeling = data_service.get_modeling_df()

            telem.loc[telem["datetime"] > cutoff, ["volt", "rotate", "pressure", "vibration"]] = 9999.0
            modeling.loc[modeling["datetime"] > cutoff, "target"] = 1
            modeling.loc[modeling["datetime"] > cutoff, "volt"] = 9999.0
            errors.loc[errors["datetime"] > cutoff, "errorID"] = "error5"
            failures.loc[failures["datetime"] > cutoff, "failure"] = "comp4"
            maint.loc[maint["datetime"] > cutoff, "comp"] = "comp4"

            prediction_service.reset()

            after_preds = client.get("/api/predictions").json()["predictions"]
            after_ov = client.get("/api/overview").json()["kpis"]
            after_maint = client.get("/api/maintenance").json()["historical_failures_summary"]

            assert after_preds == base_preds
            assert after_ov == base_ov
            assert after_maint == base_maint
