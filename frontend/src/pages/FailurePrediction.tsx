import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Play, ShieldAlert } from "lucide-react";
import { SectionCard } from "../components/SectionCard";
import { ErrorState, LoadingState } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { useSimulation } from "../context/SimulationContext";
import { dashboardApi, extractErrorMessage } from "../services/api";
import type {
  PredictionInput,
  PredictionOutput,
  PredictionsResponse,
  RiskLevel,
} from "../types/dashboard";

const INITIAL_FORM: PredictionInput = {
  volt: 170.0,
  rotate: 445.0,
  pressure: 100.0,
  vibration: 40.0,
  volt_mean_24h: 170.0,
  volt_std_24h: 14.0,
  rotate_mean_24h: 445.0,
  rotate_std_24h: 45.0,
  pressure_mean_24h: 100.0,
  pressure_std_24h: 10.0,
  vibration_mean_24h: 40.0,
  vibration_std_24h: 5.0,
  error_count_24h: 0,
  days_since_maint: 15.0,
  model: "model3",
  age: 12,
};

const FIELD_META: {
  key: keyof Omit<PredictionInput, "model">;
  label: string;
  unit: string;
  step: string;
  min?: number;
}[] = [
  { key: "volt", label: "Voltage", unit: "V", step: "0.01" },
  { key: "rotate", label: "Rotational Speed", unit: "RPM", step: "0.01" },
  { key: "pressure", label: "Pressure", unit: "units", step: "0.01" },
  { key: "vibration", label: "Vibration", unit: "units", step: "0.01" },
  { key: "volt_mean_24h", label: "Voltage 24h Mean", unit: "V", step: "0.01" },
  { key: "volt_std_24h", label: "Voltage 24h Std", unit: "V", step: "0.01", min: 0 },
  { key: "rotate_mean_24h", label: "Rotation 24h Mean", unit: "RPM", step: "0.01" },
  { key: "rotate_std_24h", label: "Rotation 24h Std", unit: "RPM", step: "0.01", min: 0 },
  { key: "pressure_mean_24h", label: "Pressure 24h Mean", unit: "units", step: "0.01" },
  { key: "pressure_std_24h", label: "Pressure 24h Std", unit: "units", step: "0.01", min: 0 },
  { key: "vibration_mean_24h", label: "Vibration 24h Mean", unit: "units", step: "0.01" },
  { key: "vibration_std_24h", label: "Vibration 24h Std", unit: "units", step: "0.01", min: 0 },
  { key: "error_count_24h", label: "Errors (24h)", unit: "count", step: "1", min: 0 },
  { key: "days_since_maint", label: "Days Since Maintenance", unit: "days", step: "0.1", min: 0 },
  { key: "age", label: "Machine Age", unit: "years", step: "1", min: 0 },
];

export function FailurePrediction() {
  const { activeTimestamp } = useSimulation();
  const [fleet, setFleet] = useState<PredictionsResponse | null>(null);
  const [selectedSnapshot, setSelectedSnapshot] = useState<string>("");
  const [riskFilter, setRiskFilter] = useState<"All" | RiskLevel>("All");
  const [form, setForm] = useState<PredictionInput>(INITIAL_FORM);
  const [singleResult, setSingleResult] = useState<PredictionOutput | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const loadPredictions = useCallback(async (asOf?: string) => {
    setError(null);
    try {
      const res = await dashboardApi.getPredictions(asOf || undefined);
      setFleet(res);
      if (res.snapshot_timestamp) {
        setSelectedSnapshot(res.snapshot_timestamp);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadPredictions(activeTimestamp);
  }, [loadPredictions, activeTimestamp]);

  const filteredPredictions = useMemo(() => {
    if (!fleet) return [];
    if (riskFilter === "All") return fleet.predictions;
    return fleet.predictions.filter((p) => p.risk_level === riskFilter);
  }, [fleet, riskFilter]);

  const highRiskMachines = useMemo(() => {
    if (!fleet) return [];
    return fleet.predictions.filter(
      (p) => p.risk_level === "Critical" || p.risk_level === "High"
    );
  }, [fleet]);

  const handlePredictSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setFormError(null);
    try {
      const res = await dashboardApi.predictSingle(form);
      setSingleResult(res);
    } catch (err) {
      setFormError(extractErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  if (loading && !fleet) return <LoadingState message="Running Module V model predictions..." />;
  if (error && !fleet) return <ErrorState message={error} onRetry={() => loadPredictions()} />;

  return (
    <div className="space-y-6">
      {fleet && !fleet.model_available && (
        <div className="apple-card border-[#FF3B30]/30 bg-[#FF3B30]/[0.06] p-5 text-[13.5px] text-[#C91C15]">
          <strong>Trained Model Unavailable:</strong>{" "}
          {fleet.model_error || "artifacts/module_5/best_model.pkl could not be loaded."}
        </div>
      )}

      {/* Summary & Controls */}
      {fleet && fleet.model_available && (
        <div className="apple-card p-5 flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-[12px] text-[#86868B]">
              Active Pipeline: <strong className="text-[#1D1D1F]">{fleet.model_name}</strong> ·
              Snapshot: <code className="text-[11.5px]">{fleet.snapshot_timestamp}</code>
            </div>
            <div className="mt-2 flex flex-wrap gap-2 text-[12px]">
              <span className="rounded-full bg-[#FF3B30]/12 px-3 py-1 font-medium text-[#C91C15]">
                Critical (&ge;80%): {fleet.summary.critical ?? 0}
              </span>
              <span className="rounded-full bg-[#FF6B00]/12 px-3 py-1 font-medium text-[#B83E00]">
                High (60–79%): {fleet.summary.high ?? 0}
              </span>
              <span className="rounded-full bg-[#FF9F0A]/14 px-3 py-1 font-medium text-[#A85B00]">
                Medium (30–59%): {fleet.summary.medium ?? 0}
              </span>
              <span className="rounded-full bg-[#28CD41]/14 px-3 py-1 font-medium text-[#1B7A2B]">
                Low (&lt;30%): {fleet.summary.low ?? 0}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              value={selectedSnapshot}
              onChange={(e) => {
                setSelectedSnapshot(e.target.value);
                void loadPredictions(e.target.value);
              }}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[12.5px] font-medium text-[#1D1D1F]"
            >
              {fleet.available_snapshots.map((s) => (
                <option key={s.timestamp} value={s.timestamp}>
                  {s.label}
                </option>
              ))}
            </select>

            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value as "All" | RiskLevel)}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[12.5px] font-medium text-[#1D1D1F]"
            >
              <option value="All">All Risk Tiers</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>
        </div>
      )}

      {/* High-Risk Highlight Cards */}
      {highRiskMachines.length > 0 && (
        <SectionCard
          title="Highlighted High-Risk & Critical Machines"
          subtitle="Machines scoring >= 60% failure risk in the selected snapshot (operational dashboard thresholds)"
        >
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
            {highRiskMachines.map((item) => (
              <div
                key={item.machine_id}
                className="rounded-2xl border border-[#FF3B30]/25 bg-[#FF3B30]/[0.04] p-4"
              >
                <div className="flex items-center justify-between">
                  <span className="text-[14px] font-semibold text-[#1D1D1F]">
                    Machine #{item.machine_id} ({item.model})
                  </span>
                  <StatusBadge label={item.risk_level} />
                </div>
                <div className="mt-2 text-[22px] font-semibold text-[#C91C15] tabular-nums">
                  {item.failure_probability !== null
                    ? `${(item.failure_probability * 100).toFixed(1)}%`
                    : "N/A"}
                </div>
                <div className="mt-1 text-[12px] text-[#86868B]">
                  24h Errors: {item.error_count_24h} · Days Since Maint: {item.days_since_maint}
                </div>
                <p className="mt-2 text-[12px] text-[#1D1D1F]">{item.recommended_action}</p>
              </div>
            ))}
          </div>
        </SectionCard>
      )}

      {/* Custom Feature Inference Simulator + Result */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <SectionCard
          title="Run Single-Machine Prediction"
          subtitle="Submits all 16 exact model features to POST /api/predict (no target or datetime leakage)"
          className="lg:col-span-2"
        >
          <form onSubmit={handlePredictSubmit} className="space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div>
                <label className="block text-[11.5px] font-medium text-[#86868B] mb-1">
                  Machine Model
                </label>
                <select
                  value={form.model}
                  onChange={(e) =>
                    setForm((prev) => ({
                      ...prev,
                      model: e.target.value as PredictionInput["model"],
                    }))
                  }
                  className="w-full rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[13px] text-[#1D1D1F]"
                >
                  <option value="model1">model1</option>
                  <option value="model2">model2</option>
                  <option value="model3">model3</option>
                  <option value="model4">model4</option>
                </select>
              </div>

              {FIELD_META.map((f) => (
                <div key={f.key}>
                  <label className="block text-[11.5px] font-medium text-[#86868B] mb-1">
                    {f.label} <span className="text-[10.5px]">({f.unit})</span>
                  </label>
                  <input
                    type="number"
                    step={f.step}
                    min={f.min}
                    required
                    value={form[f.key]}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        [f.key]: Number(e.target.value),
                      }))
                    }
                    className="w-full rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[13px] tabular-nums text-[#1D1D1F] focus:border-[#0071E3] focus:outline-none"
                  />
                </div>
              ))}
            </div>

            {formError && (
              <div className="rounded-xl border border-[#FF3B30]/30 bg-[#FF3B30]/10 px-3.5 py-2.5 text-[12.5px] text-[#C91C15]">
                {formError}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <span className="text-[11.5px] text-[#86868B]">
                Uses saved Module V Pipeline directly (`artifacts/module_5/best_model.pkl`).
              </span>
              <button
                type="submit"
                disabled={submitting}
                className="inline-flex items-center gap-2 rounded-full bg-[#0071E3] px-5 py-2.5 text-[13px] font-medium text-white transition hover:bg-[#0062C4] disabled:opacity-60"
              >
                <Play className="h-3.5 w-3.5" />
                {submitting ? "Predicting..." : "Predict Failure Risk"}
              </button>
            </div>
          </form>
        </SectionCard>

        <SectionCard
          title="Prediction Output"
          subtitle="Real-time inference response from Module V pipeline"
        >
          {!singleResult ? (
            <div className="rounded-2xl bg-[#F5F5F7] p-6 text-center text-[13px] text-[#86868B]">
              Submit machine readings on the left to run a live model prediction.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-[#1D1D1F]">
                  {singleResult.predicted_class === 1 ? (
                    <ShieldAlert className="h-5 w-5 text-[#FF3B30]" />
                  ) : (
                    <CheckCircle2 className="h-5 w-5 text-[#28CD41]" />
                  )}
                  {singleResult.status_label}
                </span>
                <StatusBadge label={singleResult.risk_level} />
              </div>

              {singleResult.failure_probability !== null && (
                <div>
                  <div className="flex justify-between text-[12.5px] mb-1.5 tabular-nums">
                    <span className="text-[#86868B]">Failure Probability</span>
                    <strong className="text-[#1D1D1F]">
                      {(singleResult.failure_probability * 100).toFixed(2)}%
                    </strong>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#F5F5F7]">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${Math.min(100, singleResult.failure_probability * 100)}%`,
                        backgroundColor:
                          singleResult.failure_probability >= 0.8
                            ? "#FF3B30"
                            : singleResult.failure_probability >= 0.6
                            ? "#FF6B00"
                            : singleResult.failure_probability >= 0.3
                            ? "#FF9F0A"
                            : "#28CD41",
                      }}
                    />
                  </div>
                  <div className="mt-1.5 flex justify-between text-[11.5px] text-[#86868B] tabular-nums">
                    <span>
                      Normal:{" "}
                      {singleResult.normal_probability !== null
                        ? `${(singleResult.normal_probability * 100).toFixed(2)}%`
                        : "N/A"}
                    </span>
                    <span>Class: {singleResult.predicted_class}</span>
                  </div>
                </div>
              )}

              <div className="rounded-xl bg-[#F5F5F7] p-3 text-[12.5px] text-[#1D1D1F]">
                <strong>Recommended Action:</strong> {singleResult.recommended_action}
              </div>

              <div className="flex items-start gap-2 text-[11px] text-[#86868B] leading-relaxed">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-[#FF9F0A]" />
                <span>{singleResult.disclaimer}</span>
              </div>
            </div>
          )}
        </SectionCard>
      </div>

      {/* Machine-Wise Fleet Table */}
      {fleet && fleet.model_available && (
        <SectionCard
          title={`Machine-Wise Failure Risk (${filteredPredictions.length} machines)`}
          subtitle={fleet.disclaimer}
        >
          <div className="max-h-[460px] overflow-auto">
            <table className="w-full text-left text-[12.5px]">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-black/[0.06] text-[#86868B]">
                  <th className="py-2 font-medium">Machine</th>
                  <th className="py-2 font-medium">Model</th>
                  <th className="py-2 font-medium">Risk Tier</th>
                  <th className="py-2 font-medium text-right">Failure Prob.</th>
                  <th className="py-2 font-medium text-right">Volt</th>
                  <th className="py-2 font-medium text-right">Rotate</th>
                  <th className="py-2 font-medium text-right">Errors 24h</th>
                  <th className="py-2 font-medium text-right">Maint (d)</th>
                  <th className="py-2 font-medium pl-4">Recommended Inspection Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredPredictions.map((p) => (
                  <tr
                    key={p.machine_id}
                    className="border-b border-black/[0.04] last:border-0 hover:bg-[#F5F5F7]/60"
                  >
                    <td className="py-2.5 font-semibold">#{p.machine_id}</td>
                    <td className="py-2.5 text-[#86868B]">{p.model}</td>
                    <td className="py-2.5">
                      <StatusBadge label={p.risk_level} />
                    </td>
                    <td className="py-2.5 text-right tabular-nums font-semibold">
                      {p.failure_probability !== null
                        ? `${(p.failure_probability * 100).toFixed(2)}%`
                        : "N/A"}
                    </td>
                    <td className="py-2.5 text-right tabular-nums">{p.volt}</td>
                    <td className="py-2.5 text-right tabular-nums">{p.rotate}</td>
                    <td className="py-2.5 text-right tabular-nums">{p.error_count_24h}</td>
                    <td className="py-2.5 text-right tabular-nums">{p.days_since_maint}</td>
                    <td className="py-2.5 pl-4 text-[#86868B]">{p.recommended_action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}
    </div>
  );
}
