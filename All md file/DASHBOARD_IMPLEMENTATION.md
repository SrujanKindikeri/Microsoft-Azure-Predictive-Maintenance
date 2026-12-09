# Apple-Style Predictive Maintenance Dashboard — Implementation Guide

## 1. Architecture
The application separates data/ML inference from presentation across two decoupled tiers:
- **Backend (`backend/`)**: Python FastAPI REST API serving historical Azure PdM telemetry analytics, Module V model evaluation metrics/curves, and real-time inference using the serialized Module V `Pipeline` (`artifacts/module_5/best_model.pkl`).
- **Frontend (`frontend/`)**: Single-page React + TypeScript application built with Vite and Tailwind CSS following Apple's clean light-canvas design system (`#F5F5F7` canvas, `#FFFFFF` rounded cards, `#1D1D1F` / `#86868B` typography, `#0071E3` accents, subtle Liquid Glass header).

```text
React + TypeScript (Vite :5173)
        │  Axios (/api/*)
        ▼
FastAPI Backend (Uvicorn :8000)
  ├── DataService        ──▶ data/raw/*.csv & data/processed/modeling_dataset.csv (cached)
  ├── PredictionService  ──▶ artifacts/module_5/best_model.pkl (Pipeline loaded once)
  ├── ModelService       ──▶ artifacts/module_5/results/* & models/*.pkl + data/interim/test.csv
  └── MaintenanceService ──▶ Historical failures/errors/maint + rule-based inspection alerts
```

---

## 2. Technology Stack

- **Frontend:** React 18, TypeScript, Vite 6, Tailwind CSS 3, Recharts, Lucide React, Framer Motion, Axios.
- **Backend:** FastAPI, Uvicorn, Pydantic v2, Pandas, NumPy, Scikit-learn, Joblib.

---

## 3. Folder Structure

```text
backend/
├── main.py
├── api/
│   ├── overview.py
│   ├── machines.py
│   ├── predictions.py
│   ├── model_performance.py
│   └── maintenance.py
├── services/
│   ├── data_service.py
│   ├── prediction_service.py
│   ├── model_service.py
│   └── maintenance_service.py
├── schemas/
│   └── dashboard.py
└── utils/
    └── config.py

frontend/
├── index.html
├── package.json
├── tailwind.config.js
├── tsconfig.json
├── vite.config.ts
└── src/
    ├── App.tsx
    ├── main.tsx
    ├── index.css
    ├── components/
    │   ├── KpiCard.tsx
    │   ├── SectionCard.tsx
    │   ├── StateViews.tsx
    │   └── StatusBadge.tsx
    ├── layouts/
    │   └── DashboardLayout.tsx
    ├── pages/
    │   ├── Overview.tsx
    │   ├── MachineMonitoring.tsx
    │   ├── FailurePrediction.tsx
    │   ├── ModelPerformance.tsx
    │   └── MaintenanceInsights.tsx
    ├── services/
    │   └── api.ts
    ├── types/
    │   └── dashboard.ts
    └── utils/
```

---

## 4. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | API, model load status, and dataset readiness |
| `GET` | `/api/overview` | Fleet KPIs, health tier distribution, monthly failure/error trends, model comparison, alerts, and recent maintenance |
| `GET` | `/api/machines` | Summary of all 100 monitored machines |
| `GET` | `/api/machines/{machine_id}` | Machine metadata, sensor availability, recent errors/failures/maintenance |
| `GET` | `/api/machines/{machine_id}/sensors` | Date-filtered sensor time series (`start_date`, `end_date`) with automatic resolution downsampling |
| `GET` | `/api/predictions` | Batch fleet predictions (`as_of` snapshot selector) with zero target/future leakage |
| `POST` | `/api/predict` | Single-machine inference against the 16 expected features |
| `GET` | `/api/model-performance` | Module V comparison table, confusion matrices, rationale, and real ROC / PR curves |
| `GET` | `/api/maintenance` | Historical failure/error/maintenance analytics and rule-based inspection recommendations |

---

## 5. Dataset Integration

- **Raw CSVs (`data/raw/`):** `PdM_telemetry.csv` (`datetime`, `machineID`, `volt`, `rotate`, `pressure`, `vibration` — 876,100 rows), `PdM_errors.csv`, `PdM_failures.csv`, `PdM_machines.csv`, `PdM_maint.csv`.
- **Prepared Dataset (`data/processed/modeling_dataset.csv`):** 873,800 machine-hour rows (`2015-01-02 05:00:00` → `2016-01-01 06:00:00`) engineered without future leakage.
- **Sensor Availability Fidelity:** Temperature, Torque, and Tool Wear do not exist in the Azure PdM dataset; the backend and Machine Monitoring UI explicitly mark them as **Unavailable** without aliasing voltage or pressure.
- **Historical Scope:** All telemetry and failure logs are clearly labeled as historical Azure PdM records (2015–2016), not live IoT streams.

---

## 6. Model Integration

- **Artifact:** `artifacts/module_5/best_model.pkl` (13.32 MB), a complete fitted `sklearn.pipeline.Pipeline(['preprocessor', 'classifier'])` containing Module IV's `ColumnTransformer` and the tuned `RandomForestClassifier` (`n_estimators=100, max_depth=15, class_weight='balanced'`).
- **Single-Pass Preprocessing:** `PredictionService` loads `best_model.pkl` once at startup/first call and passes raw DataFrames with the exact 16 columns from `artifacts/module_5/feature_metadata.json` (`volt`, `rotate`, `pressure`, `vibration`, 8 rolling 24h mean/std features, `error_count_24h`, `days_since_maint`, `model`, `age`), never applying `preprocessor.pkl` separately and never passing `target`, `datetime`, or `machineID`.
- **Operational Risk Thresholds:** `Low` (`< 30%`), `Medium` (`30–59%`), `High` (`60–79%`), `Critical` (`>= 80%`) — dashboard operational thresholds, not claims of calibrated physical probabilities.

---

## 7. Dashboard Pages

1. **Overview (`Overview.tsx`):** Distinguishes current model predictions (healthy/failing counts, risk distribution, alerts) from historical failure/maintenance activity.
2. **Machine Monitoring (`MachineMonitoring.tsx`):** Machine selector (1–100), date-range presets & pickers, interactive dual-axis Recharts sensor charts, unavailable-sensor notices (Temperature, Torque, Tool Wear), and machine error/failure/maintenance logs.
3. **Failure Prediction (`FailurePrediction.tsx`):** Snapshot fleet predictions, risk-tier filtering, highlighted High/Critical machines, recommended actions, and an interactive 16-feature `POST /api/predict` inference form.
4. **Model Performance (`ModelPerformance.tsx`):** Actual Module V metrics (`Random Forest`, `Gradient Boosting`, `Decision Tree`, `Logistic Regression`), confusion matrices, real ROC & Precision-Recall curves computed on `data/interim/test.csv`, and winner selection rationale.
5. **Maintenance Insights (`MaintenanceInsights.tsx`):** Historical failures by component (`comp1`–`comp4`), error-type trends (`error1`–`error5`), recent maintenance logs, searchable machine failure history, and rule-based inspection alerts.

---

## 8. Setup & Run Commands

### Backend Setup & Start
```powershell
# From project root (using the configured .venv)
.\.venv\Scripts\activate
cd backend
python -m uvicorn main:app --reload --port 8000
```

### Frontend Setup & Start
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser (Vite proxies `/api/*` requests to `http://127.0.0.1:8000`).

---

## 9. Testing & Verification Results

- **Full Pytest Suite (`.\.venv\Scripts\pytest.exe`):** **`218 passed` in `258.33s` (`0` failed, `0` skipped)**, including 12 new dashboard API tests in `tests/test_dashboard_backend.py` covering `/api/health`, missing-artifact handling (`503` / `model_available=false`), `/api/overview`, `/api/machines`, `/api/machines/{id}/sensors` date validation, `/api/predict` real-row inference and invalid-input rejection (`422`), `/api/predictions`, `/api/model-performance`, and `/api/maintenance`, alongside all Modules II–V tests.
- **Frontend Production Build (`cd frontend; npm run build`):** `tsc -b && vite build` succeeded with `0` TypeScript errors (`dist/` built in `27.74s`).
- **Live Server Verification:** Started `uvicorn main:app --port 8000` from `backend/` and verified `GET http://127.0.0.1:8000/api/health` returned HTTP `200` with `model_loaded: true` (`Random Forest`) and `dataset_loaded: true`.
