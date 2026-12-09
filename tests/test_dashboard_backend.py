"""
test_dashboard_backend.py
-------------------------
Integration and unit tests for the FastAPI dashboard backend:
- Health check endpoint
- Dataset loading & machine selection & sensor availability
- Prediction pipeline integration & real Module V best_model.pkl loading
- Missing & invalid inputs and API error handling
- Model performance & maintenance endpoints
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
from services.prediction_service import prediction_service


@pytest.fixture(scope="module")
def api_client():
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def valid_test_sample():
    """Load one real row from data/interim/test.csv without target."""
    test_csv = PROJECT_ROOT / "data" / "interim" / "test.csv"
    df = pd.read_csv(test_csv, nrows=50)
    row = df.iloc[0].drop(labels=["target"]).to_dict()
    return row


class TestHealthAndModelLoading:
    def test_health_endpoint_ok(self, api_client):
        resp = api_client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_name"] == "Random Forest"
        assert body["dataset_loaded"] is True

    def test_missing_model_artifact_handled_gracefully(self, api_client, monkeypatch, valid_test_sample):
        ps_mod = sys.modules[prediction_service.__class__.__module__]

        monkeypatch.setattr(ps_mod, "BEST_MODEL_PATH", PROJECT_ROOT / "artifacts" / "does_not_exist.pkl")
        prediction_service.reset()
        try:
            health = api_client.get("/api/health").json()
            assert health["model_loaded"] is False
            assert health["status"] == "degraded"

            pred_resp = api_client.post("/api/predict", json=valid_test_sample)
            assert pred_resp.status_code == 503
            assert "unavailable" in pred_resp.json()["detail"].lower()

            fleet_resp = api_client.get("/api/predictions")
            assert fleet_resp.status_code == 200
            assert fleet_resp.json()["model_available"] is False
            assert fleet_resp.json()["predictions"] == []
        finally:
            prediction_service.reset()


class TestMachinesAndOverview:
    def test_overview_endpoint(self, api_client):
        resp = api_client.get("/api/overview")
        assert resp.status_code == 200
        body = resp.json()
        assert body["kpis"]["total_machines"] == 100
        assert body["model_available"] is True
        assert len(body["failure_trends_over_time"]) > 0
        assert len(body["model_comparison_fleet"]) == 4

    def test_machines_list_and_selection(self, api_client):
        list_resp = api_client.get("/api/machines")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 100

        detail_resp = api_client.get("/api/machines/1")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["machine"]["machine_id"] == 1
        assert detail["sensor_availability"]["temperature"] is False
        assert detail["sensor_availability"]["torque"] is False
        assert detail["sensor_availability"]["tool_wear"] is False
        assert detail["sensor_availability"]["volt"] is True

    def test_invalid_machine_id_returns_404(self, api_client):
        resp = api_client.get("/api/machines/99999")
        assert resp.status_code == 404

    def test_machine_sensors_date_filtering(self, api_client):
        resp = api_client.get(
            "/api/machines/1/sensors",
            params={"start_date": "2015-12-25", "end_date": "2015-12-31"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["machine_id"] == 1
        assert body["point_count"] > 0
        assert "volt" in body["summary_stats"]

    def test_invalid_date_range_returns_400(self, api_client):
        resp = api_client.get(
            "/api/machines/1/sensors",
            params={"start_date": "2016-01-01", "end_date": "2015-01-01"},
        )
        assert resp.status_code == 400


class TestPredictionsEndpoints:
    def test_predict_single_real_sample(self, api_client, valid_test_sample):
        resp = api_client.post("/api/predict", json=valid_test_sample)
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_class"] in (0, 1)
        assert 0.0 <= body["failure_probability"] <= 1.0
        assert 0.0 <= body["normal_probability"] <= 1.0
        assert body["risk_level"] in ("Low", "Medium", "High", "Critical")
        assert len(body["feature_order_used"]) == 16

    def test_predict_invalid_inputs_rejected(self, api_client, valid_test_sample):
        bad_model = dict(valid_test_sample)
        bad_model["model"] = "unknown_model"
        assert api_client.post("/api/predict", json=bad_model).status_code == 422

        missing_field = dict(valid_test_sample)
        missing_field.pop("volt")
        assert api_client.post("/api/predict", json=missing_field).status_code == 422

        negative_std = dict(valid_test_sample)
        negative_std["volt_std_24h"] = -5.0
        assert api_client.post("/api/predict", json=negative_std).status_code == 422

    def test_fleet_predictions_endpoint(self, api_client):
        resp = api_client.get("/api/predictions")
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_available"] is True
        assert body["summary"]["total"] == 100
        assert len(body["predictions"]) == 100


class TestPerformanceAndMaintenance:
    def test_model_performance_endpoint(self, api_client):
        resp = api_client.get("/api/model-performance")
        assert resp.status_code == 200
        body = resp.json()
        assert body["best_model_name"] == "Random Forest"
        assert len(body["comparison"]) == 8
        assert body["curves_available"] is True
        assert "Random Forest" in body["roc_curves"]
        assert "Random Forest" in body["pr_curves"]

    def test_maintenance_endpoint(self, api_client):
        resp = api_client.get("/api/maintenance")
        assert resp.status_code == 200
        body = resp.json()
        assert body["historical_failures_summary"]["total_failures"] > 0
        assert len(body["failures_by_component"]) > 0
        assert len(body["machine_failure_history"]) == 100
