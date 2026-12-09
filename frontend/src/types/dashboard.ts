export type PageId =
  | "overview"
  | "monitoring"
  | "prediction"
  | "performance"
  | "maintenance";

export type RiskLevel = "Low" | "Medium" | "High" | "Critical" | "Unknown";

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  model_error: string | null;
  dataset_loaded: boolean;
  data_scope: string;
  timestamp_utc: string;
}

export interface OverviewResponse {
  data_scope: string;
  dataset_date_range: [string, string];
  latest_snapshot_timestamp: string;
  model_available: boolean;
  model_error: string | null;
  kpis: {
    total_machines: number;
    predicted_healthy_machines: number;
    predicted_failing_machines: number;
    historical_failure_events: number;
    historical_failure_window_rate_pct: number;
    active_maintenance_alerts: number;
    total_historical_errors: number;
  };
  health_distribution: { tier: RiskLevel; count: number }[];
  failure_trends_over_time: { month: string; failures: number; errors: number }[];
  model_comparison_fleet: {
    model: string;
    machine_count: number;
    avg_age: number;
    historical_failures: number;
    current_high_risk: number;
  }[];
  recent_maintenance_activity: {
    datetime: string;
    machine_id: number;
    model: string;
    component: string;
  }[];
  maintenance_alerts: {
    machine_id: number;
    model: string;
    risk_level: RiskLevel;
    failure_probability: number | null;
    error_count_24h: number;
    days_since_maint: number;
    recommended_action: string;
  }[];
}

export interface MachineSummary {
  machine_id: number;
  model: string;
  age: number;
  latest_timestamp: string;
  volt: number;
  rotate: number;
  pressure: number;
  vibration: number;
  error_count_24h: number;
  days_since_maint: number;
  historical_failures: number;
  historical_errors: number;
  historical_maint_events: number;
  predicted_class: number | null;
  failure_probability: number | null;
  risk_level: RiskLevel;
  health_status: string;
}

export interface MachinesListResponse {
  total: number;
  data_scope: string;
  date_range: [string, string];
  machines: MachineSummary[];
}

export interface SensorAvailability {
  volt: boolean;
  rotate: boolean;
  pressure: boolean;
  vibration: boolean;
  temperature: boolean;
  torque: boolean;
  tool_wear: boolean;
  note: string;
}

export interface MachineDetailResponse {
  machine: MachineSummary;
  sensor_availability: SensorAvailability;
  recent_errors: { datetime: string; error_id: string }[];
  recent_failures: { datetime: string; failure: string }[];
  recent_maintenance: { datetime: string; comp: string }[];
}

export interface SensorPoint {
  datetime: string;
  volt: number;
  rotate: number;
  pressure: number;
  vibration: number;
}

export interface MachineSensorsResponse {
  machine_id: number;
  model: string;
  start_date: string;
  end_date: string;
  min_available_date: string;
  max_available_date: string;
  resolution: string;
  point_count: number;
  sensor_availability: SensorAvailability;
  summary_stats: Record<
    string,
    { mean: number; min: number; max: number; std: number }
  >;
  series: SensorPoint[];
}

export interface PredictionInput {
  volt: number;
  rotate: number;
  pressure: number;
  vibration: number;
  volt_mean_24h: number;
  volt_std_24h: number;
  rotate_mean_24h: number;
  rotate_std_24h: number;
  pressure_mean_24h: number;
  pressure_std_24h: number;
  vibration_mean_24h: number;
  vibration_std_24h: number;
  error_count_24h: number;
  days_since_maint: number;
  model: "model1" | "model2" | "model3" | "model4";
  age: number;
}

export interface PredictionOutput {
  predicted_class: number;
  status_label: string;
  failure_probability: number | null;
  normal_probability: number | null;
  risk_level: RiskLevel;
  recommended_action: string;
  model_name: string;
  supports_probabilities: boolean;
  feature_order_used: string[];
  disclaimer: string;
}

export interface MachinePredictionItem {
  machine_id: number;
  model: string;
  age: number;
  snapshot_timestamp: string;
  volt: number;
  rotate: number;
  pressure: number;
  vibration: number;
  error_count_24h: number;
  days_since_maint: number;
  predicted_class: number;
  failure_probability: number | null;
  normal_probability: number | null;
  risk_level: RiskLevel;
  health_status: string;
  recommended_action: string;
}

export interface PredictionsResponse {
  model_available: boolean;
  model_name: string | null;
  model_error: string | null;
  snapshot_timestamp: string | null;
  available_snapshots: { timestamp: string; label: string }[];
  summary: Record<string, number>;
  predictions: MachinePredictionItem[];
  disclaimer: string;
}

export interface ModelComparisonRow {
  model_name: string;
  stage: string;
  cv_score: number | null;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  average_precision: number | null;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ConfusionMatrixPayload {
  model_name: string;
  stage: string;
  confusion_matrix: [[number, number], [number, number]];
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelPerformanceResponse {
  best_model_name: string;
  best_hyperparameters: Record<string, unknown>;
  selection_rationale: string;
  validation_strategy: Record<string, unknown>;
  comparison: ModelComparisonRow[];
  confusion_matrices: Record<string, ConfusionMatrixPayload>;
  tuning_summary: Record<string, unknown>[];
  curves_available: boolean;
  roc_curves: Record<string, { fpr: number; tpr: number }[]>;
  pr_curves: Record<string, { recall: number; precision: number }[]>;
}

export interface MaintenanceResponse {
  data_scope: string;
  historical_failures_summary: {
    total_failures: number;
    total_errors: number;
    total_maintenance_events: number;
    machines_with_failures: number;
  };
  failures_by_component: { component: string; count: number }[];
  failure_trends: { month: string; failures: number }[];
  error_type_trends: Record<string, string | number>[];
  error_totals: { error_id: string; count: number }[];
  recent_maintenance_history: {
    datetime: string;
    machine_id: number;
    model: string;
    age: number;
    component: string;
  }[];
  machine_failure_history: {
    machine_id: number;
    model: string;
    age: number;
    failure_count: number;
    error_count: number;
    maint_count: number;
    components_failed: string;
    last_failure: string;
    last_maintenance: string;
    current_risk_level: RiskLevel;
    current_failure_probability: number | null;
  }[];
  inspection_recommendations: {
    machine_id: number;
    model: string;
    priority: string;
    failure_probability: number | null;
    historical_failures: number;
    days_since_maint: number;
    reasons: string[];
    recommended_action: string;
  }[];
  methodology_note: string;
}

export type SimulationSpeed = 1 | 5 | 10 | 30;
export type SimulationPlayState = "idle" | "running" | "paused" | "completed";

export interface SimulationStatus {
  active: boolean;
  status: SimulationPlayState;
  current_timestamp: string;
  current_date: string;
  current_month: string;
  speed: SimulationSpeed;
  step_index: number;
  total_steps: number;
  progress_pct: number;
  min_timestamp: string;
  max_timestamp: string;
  available_months: string[];
  model_warmed_up: boolean;
  data_scope: string;
}

export interface SimulationDataPayload {
  simulation: SimulationStatus;
  events_up_to_time: {
    telemetry_rows_processed: number;
    errors_recorded: number;
    failures_recorded: number;
    maintenance_events_recorded: number;
    recent_errors: { datetime: string; machine_id: number; error_id: string }[];
    recent_failures: { datetime: string; machine_id: number; failure: string }[];
    recent_maintenance: { datetime: string; machine_id: number; comp: string }[];
  };
  predictions: PredictionsResponse;
  telemetry_sample: {
    machine_id: number;
    datetime: string;
    volt: number;
    rotate: number;
    pressure: number;
    vibration: number;
  }[];
}
