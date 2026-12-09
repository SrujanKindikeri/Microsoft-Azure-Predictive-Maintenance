# Network Error Investigation & Fix Report

**Date:** 2026-12-02  
**Symptom:** `"Unable to Load Data – Network Error"` displayed across all five pages of the React + FastAPI Predictive Maintenance Dashboard.

---

## 1. Root Cause Analysis

Inspection of the running ports, backend logs, Python interpreters, Axios client, and Vite configuration identified the following actual root causes:

1. **Backend not running / Python environment mismatch:**
   - `netstat -ano` showed neither port `8000` nor port `5173` listening when the issue was reported.
   - Running `python -m uvicorn` from the global system Python (`AppData\Local\Programs\Python\Python311\python.exe`) fails because `fastapi` is not installed globally and the global environment has the Phase 1 `numpy 2.4.6` / `pandas 2.1.0` binary incompatibility; the backend must run from the project `.venv` interpreter (`.\.venv\Scripts\python.exe` or `.venv\Scripts\activate`).
2. **Opaque Vite proxy & Axios error reporting:**
   - When the FastAPI backend was unreachable on `http://127.0.0.1:8000`, Vite's `/api` proxy had no `error` handler and emitted raw HTTP `500` plain text, while Axios's `extractErrorMessage()` returned raw `"Network Error"` (`ERR_NETWORK`) when no HTTP response existed—causing `ErrorState` to display `"Unable to Load Data"` with `"Network Error"` instead of distinguishing backend connectivity failures, timeouts, and HTTP errors.
3. **Preview proxy & `VITE_API_BASE_URL` configuration gaps:**
   - `frontend/vite.config.ts` configured `/api` proxying only for `server` (dev) and not `preview` (`vite preview` on port `4173`), and no `frontend/.env.example` existed to document `VITE_API_BASE_URL` vs. proxy usage (or IPv4 `127.0.0.1:8000` vs. Windows IPv6 `localhost` resolution).
4. **Defensive array indexing in `Overview.tsx`:**
   - `data.dataset_date_range[0].slice(0, 10)` assumed a non-empty 2-element tuple without optional chaining.

---

## 2. Files Changed

- [backend/main.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/main.py)
- [frontend/vite.config.ts](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/vite.config.ts)
- [frontend/src/services/api.ts](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/services/api.ts)
- [frontend/src/pages/Overview.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/Overview.tsx)
- [frontend/.env.example](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/.env.example) *(created)*

---

## 3. Fixes Implemented

1. **CORS Configuration (`backend/main.py`):**
   - Maintained explicit origin allowlisting for `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, and `http://127.0.0.1:4173` (without wildcard `*`), plus optional `CORS_ORIGINS` environment variable extension.
2. **Vite Proxy Resilience & Structured `503` Fallback (`frontend/vite.config.ts`):**
   - Added `/api` proxy `error` handler returning structured JSON `503` (`"Backend API is unreachable on http://127.0.0.1:8000..."`) instead of opaque plain-text `500` errors.
   - Applied proxy config to both `server` (`5173`) and `preview` (`4173`).
3. **Axios Error Differentiation (`frontend/src/services/api.ts`):**
   - Distinguished request timeouts (`ECONNABORTED`), backend connection failures (`!err.response` or `ERR_NETWORK`), Pydantic validation arrays (`422`), and HTTP status errors (`HTTP <status>: <detail>`).
4. **Environment Documentation & Null Safety (`frontend/.env.example`, `frontend/src/pages/Overview.tsx`):**
   - Documented `VITE_API_BASE_URL` proxy vs. direct-URL behavior in `frontend/.env.example`.
   - Added optional chaining on `data.dataset_date_range?.[0]?.slice(0, 10)` in `Overview.tsx`.

---

## 4. API Endpoint Test Results

Tested against live `uvicorn` (`127.0.0.1:8000`) directly and via the Vite proxy (`127.0.0.1:5173`):

### CORS Preflight Verification
- `OPTIONS http://127.0.0.1:8000/api/overview` (`Origin: http://localhost:5173`) → `200`, `Access-Control-Allow-Origin: http://localhost:5173`
- `OPTIONS http://127.0.0.1:8000/api/overview` (`Origin: http://127.0.0.1:5173`) → `200`, `Access-Control-Allow-Origin: http://127.0.0.1:5173`

### Direct & Proxied Endpoint Results

| Method | Endpoint | Direct (`127.0.0.1:8000`) | Via Vite Proxy (`127.0.0.1:5173`) |
|---|---|---|---|
| `GET` | `/api/health` | `200` (86 ms) | `200` (183 bytes) |
| `GET` | `/api/overview` | `200` (3625 ms cold) | `200` (3222 bytes) |
| `GET` | `/api/machines` | `200` (102 ms) | `200` (36999 bytes) |
| `GET` | `/api/machines/1` | `200` (84 ms) | `200` (3190 bytes) |
| `GET` | `/api/machines/1/sensors?start_date=2015-12-18&end_date=2016-01-01` | `200` (1057 ms) | `200` (34516 bytes) |
| `GET` | `/api/predictions` | `200` (78 ms) | `200` (41233 bytes) |
| `GET` | `/api/model-performance` | `200` (2347 ms cold) | `200` (19058 bytes) |
| `GET` | `/api/maintenance` | `200` (282 ms) | `200` (37359 bytes) |
| `POST` | `/api/predict` | `200` (94 ms) | `200` (`No failure predicted within 24 hours`, `Low`) |

### Backend Automated Test Suite
- `.\.venv\Scripts\pytest.exe tests\test_dashboard_backend.py`: **`12 passed` in `17.95s`** (`0` failed, `0` skipped).

---

## 5. Frontend Verification Results

- **Production Build (`cd frontend; npm run build`):** `tsc -b && vite build` passed with `0` TypeScript errors (`10.11s`).
- **Live Browser Walkthrough (`http://127.0.0.1:5173/`):**
  - **Browser Console Errors:** `0`
  - **Failed Network Requests:** `0` (all API requests returned HTTP `200`)
  - **Page 1 — Overview:** Loaded 100 monitored machines, 99 predicted healthy / 1 predicted failing, 2% historical failure rate (761 events), 2 maintenance alerts, charts, model comparison, and recent maintenance.
  - **Page 2 — Machine Monitoring:** Loaded Machine #1 telemetry (337 hourly points), Voltage/Rotation & Pressure/Vibration charts, and explicitly showed `Temperature: Unavailable`, `Torque: Unavailable`, `Tool Wear: Unavailable`.
  - **Page 3 — Failure Prediction:** Loaded 100 machine predictions and successfully submitted `POST /api/predict` via `Predict Failure Risk` (`No failure predicted within 24 hours`, `Low`, `0.00%` failure probability).
  - **Page 4 — Model Performance:** Loaded Random Forest winner metrics (`99.91%` accuracy, `96.00%` precision, `99.36%` recall, `0.9765` F1, `0.9998` ROC-AUC), ROC/PR curves, confusion matrix (`TN=171,308`, `FP=135`, `FN=21`, `TP=3,236`), and 8-row comparison table.
  - **Page 5 — Maintenance Insights:** Loaded 761 historical failures, 3,919 errors, 3,286 maintenance events, 16 flagged inspection recommendations, component failure chart (`comp1`–`comp4`), and error trends (`error1`–`error5`).

---

## 6. Commands to Start Both Applications

Run from the project root in **two separate terminals**:

**Terminal 1 — FastAPI Backend (must use `.venv`):**
```powershell
.\.venv\Scripts\activate
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend:**
```powershell
cd frontend
npm run dev
```

Then open **`http://localhost:5173`** (or **`http://127.0.0.1:5173`**) in your browser.
