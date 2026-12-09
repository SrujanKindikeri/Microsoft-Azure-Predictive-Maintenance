# Historical Time-Based Simulation Mode — Implementation & Verification Report

**Project:** Microsoft Azure Predictive Maintenance (React + Vite + TypeScript + FastAPI)  
**Model Reused:** Module V Production Pipeline ([artifacts/module_5/best_model.pkl](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/artifacts/module_5/best_model.pkl) — `Random Forest`)

---

## 1. Dataset Timeline Verification

Inspected the actual repository datasets (`data/raw/*.csv` and `data/processed/modeling_dataset.csv`) rather than generating any synthetic telemetry or events:

| Dataset Artifact | Verified Timeline & Scope |
|---|---|
| `PdM_telemetry.csv` | **8,761** unique hourly timestamps from **`2015-01-01 06:00:00`** to **`2016-01-01 06:00:00`** across **100 machines** (`1`–`100`), spanning **13 months** (`2015-01` through `2016-01`) with sensors `volt`, `rotate`, `pressure`, `vibration`. |
| `modeling_dataset.csv` | **8,738** timestamps from **`2015-01-02 05:00:00`** to **`2016-01-01 06:00:00`** (873,800 rows). The initial 23 hours (`2015-01-01 06:00:00` → `2015-01-02 04:00:00`) form the 24-hour rolling-window warm-up period. |
| `PdM_errors.csv`, `PdM_failures.csv`, `PdM_maint.csv`, `PdM_machines.csv` | Real event timestamps (`error1`–`error5`, `comp1`–`comp4` failures & maintenance replacements, machine `model` & `age`). |

---

## 2. Backend Simulation Architecture

### 2.1 Thread-Safe Simulation Engine ([backend/services/simulation_service.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/services/simulation_service.py))
- Maintains a single shared chronological timeline loaded from `PdM_telemetry.csv` (`8,761` hourly steps) protected by `RLock`.
- Uses an **independent monotonic clock** (`time.monotonic()`) decoupled from wall-clock date/time, advancing `speed` simulated hours per real second (`1x`, `5x`, `10x`, `30x`).
- Supports `start(timestamp, month)`, `pause()`, `resume()`, `reset(exit_simulation)`, `set_speed(speed)`, `seek(timestamp, month, step)`, `get_status()`, `get_active_timestamp_str()`, and `get_simulation_data()`.
- Defaults to warm start (`step_index = 23` → `2015-01-02 05:00:00`) while still supporting causal playback during the warm-up hours (`2015-01-01 06:00:00` → `2015-01-02 04:00:00`).

### 2.2 Simulation API Endpoints ([backend/api/simulation.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/api/simulation.py) & [backend/schemas/dashboard.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/schemas/dashboard.py))
Registered under `/api/simulation` in [backend/main.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/main.py):
- `GET /api/simulation/status` — Clock state (`idle`, `running`, `paused`, `completed`), `active`, `current_timestamp`, `current_date`, `current_month`, `speed`, `step_index`, `total_steps`, `progress_pct`, dataset bounds, and `available_months`.
- `POST /api/simulation/start` — Starts replay from current/specified timestamp or month.
- `POST /api/simulation/pause` — Pauses clock while retaining current simulated position.
- `POST /api/simulation/resume` — Resumes clock from paused position.
- `POST /api/simulation/reset` — Resets to warm start (paused), or exits simulation mode back to full dataset view when `exit_simulation=true`.
- `POST /api/simulation/speed` — Sets playback speed (`1`, `5`, `10`, `30`).
- `POST /api/simulation/seek` — Jumps to an explicit `timestamp`, start of a selected `month` (`YYYY-MM`), or relative hour `step` (`-1` / `+1`).
- `GET /api/simulation/data` — Returns processed event counts and recent error/failure/maintenance records `<= t`, telemetry sample at `t`, and 100-machine predictions at `t`.

### 2.3 Zero Future-Data Leakage & Shared Clock Filtering
All operational dashboard routers resolve `effective_as_of = as_of or simulation_service.get_active_timestamp_str()` so every page automatically stays synchronized to the same simulated timestamp:
- [backend/services/prediction_service.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/services/prediction_service.py):
  - Strictly excludes `target`, `datetime`, and `machineID`, passing only the 16 schema features (`DEFAULT_FEATURE_ORDER`) into the fitted Module V `best_model.pkl` pipeline.
  - Filters `available_snapshots <= target_ts` so simulation never exposes future test-window peak dates.
  - Includes `_build_warmup_snapshot(target_ts)` for timestamps `< 2015-01-02 05:00:00` computed solely from raw rows `<= target_ts` (rolling 24h sensor aggregates, trailing 24h error counts, backward `days_since_maint` with `365.0` fallback), rather than snapping forward to future rows.
- [backend/services/data_service.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/services/data_service.py):
  - Filters telemetry, errors, failures, and maintenance records by `datetime <= as_of_ts` across `get_machines_summary`, `get_machine_detail`, `get_machine_sensors`, and `get_overview_data`.
  - In `get_overview_data`, historical failure-window rate counts only completed 24h windows (`datetime <= as_of_ts - 24h`), preventing target leakage from future failure horizons.
- [backend/services/maintenance_service.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/services/maintenance_service.py):
  - Filters failures, errors, and maintenance logs by `datetime <= as_of_ts` and fetches fleet risk scores `as_of=as_of`.
- **Model Performance** ([backend/api/model_performance.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/backend/api/model_performance.py)): Remains static using the saved Module V chronological test-split evaluation artifacts.

---

## 3. Frontend Simulation Controls & Page Synchronization

- **Shared Simulation Context ([frontend/src/context/SimulationContext.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/context/SimulationContext.tsx))**: Polls `/api/simulation/status` every `1000ms` while `status === "running"` and broadcasts `activeTimestamp` and control actions (`start`, `pause`, `resume`, `reset`, `setSpeed`, `seekMonth`, `seekDate`, `stepHours`) across the entire React tree.
- **Persistent Apple-Inspired Control Bar ([frontend/src/components/SimulationControlPanel.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/components/SimulationControlPanel.tsx))**: Mounted once in [frontend/src/layouts/DashboardLayout.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/layouts/DashboardLayout.tsx) inside `SimulationProvider` ([frontend/src/App.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/App.tsx)) so playback state never resets across navigation. Clearly displays `"Historical Replay Running"` / `"Historical Replay Paused"` / `"Full Dataset View"`, current simulated timestamp, current month badge, step progress bar, playback buttons, `-1h` / `+1h` stepping, `1x / 5x / 10x / 30x` speed toggles, month selector, date picker, Reset, and Exit.
- **Smooth Page Refresh**:
  - [Overview.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/Overview.tsx), [MachineMonitoring.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/MachineMonitoring.tsx), [FailurePrediction.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/FailurePrediction.tsx), and [MaintenanceInsights.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/MaintenanceInsights.tsx) refresh in-place on `activeTimestamp` updates without flashing full-page loading skeletons.
  - [ModelPerformance.tsx](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/frontend/src/pages/ModelPerformance.tsx) remains static on Module V benchmark metrics and surfaces a contextual note during active simulation replay.

---

## 4. Verification Results

### 4.1 Frontend Build (`tsc -b && vite build`)
- Command: `cd frontend; npm run build`
- Result: **Passed** (`tsc -b` type-checked cleanly and Vite built 2,420 modules in `16.64s`, exit code `0`).

### 4.2 Automated Test Suite (`pytest`)
- Command: `.\.venv\Scripts\python.exe -m pytest -v`
- Result: **225 passed, 1 warning in 69.99s** (exit code `0`), including all 7 tests in [tests/test_simulation.py](file:///c:/Users/kindi/Downloads/Microsoft-Azure-Predictive-Maintenance-main/tests/test_simulation.py):
  - `test_initial_status_and_dataset_bounds`
  - `test_start_pause_resume_reset_exit_lifecycle`
  - `test_speed_progression_deterministic_clock` (`1x` and `30x`)
  - `test_month_and_date_selection_and_validation`
  - `test_historical_event_ordering_and_monotonic_counts`
  - `test_shared_clock_synchronizes_all_dashboard_pages`
  - `test_zero_future_data_leakage_at_warmup_and_midyear` (corrupting all rows `> t` produced byte-for-byte identical predictions, overview KPIs, and maintenance summaries at both `2015-01-01 06:00:00` and `2015-05-10 08:00:00`).

### 4.3 Live Browser End-to-End Verification
Verified in a live Chromium browser against the running FastAPI + Vite dev server (`http://127.0.0.1:5173/`):
- **0 console errors** and **0 failed HTTP 4xx/5xx responses** across all 5 dashboard pages.
- Month jump (`2015-05` -> `2015-05-01 00:00:00`), `10x` playback progression, `Pause` (`2015-05-24 16:00:00`), and `+1h` stepping (`2015-05-24 17:00:00`, `Step 3444 / 8761`) all updated cleanly without full-page loading flashes.
- **All 5 pages verified** while holding the shared simulated timestamp `2015-05-24 17:00:00`:
  - **Overview**: KPIs & alerts updated cleanly to `2015-05-24 17:00:00`.
  - **Machine Monitoring**: Sensor Trends clamped cleanly to `2015-05-10 17:00:00` → `2015-05-24 17:00:00` (`337 points (hourly)`).
  - **Failure Prediction**: Active snapshot synchronized to `2015-05-24 17:00:00` with 100 machine risk predictions.
  - **Model Performance**: Static Module V benchmark curves & metrics displayed alongside the Simulation Note.
  - **Maintenance Insights**: Historical counters capped cleanly at `2015-05-24 17:00:00` (`325` failures, `1,576` errors, `1,496` maintenance events) and restored to full-dataset totals (`761` failures, `3,919` errors, `3,286` maintenance events) after clicking `Reset` and `Exit`.
