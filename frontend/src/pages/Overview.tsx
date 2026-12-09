import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  History,
  ShieldAlert,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { SectionCard } from "../components/SectionCard";
import { ErrorState, LoadingState } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { useSimulation } from "../context/SimulationContext";
import { dashboardApi, extractErrorMessage } from "../services/api";
import type { OverviewResponse } from "../types/dashboard";

const TIER_COLORS: Record<string, string> = {
  Low: "#28CD41",
  Medium: "#FF9F0A",
  High: "#FF6B00",
  Critical: "#FF3B30",
};

export function Overview() {
  const { activeTimestamp } = useSimulation();
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (asOf?: string) => {
    setLoading((prev) => prev && !data);
    setError(null);
    try {
      const res = await dashboardApi.getOverview(asOf);
      setData(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [data]);

  useEffect(() => {
    void load(activeTimestamp);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTimestamp]);

  if (loading && !data) return <LoadingState message="Loading fleet overview and model status..." />;
  if (error && !data) return <ErrorState message={error || "No data returned."} onRetry={() => load(activeTimestamp)} />;
  if (!data) return null;

  const { kpis } = data;

  return (
    <div className="space-y-6">
      {/* Scope distinction banner */}
      <div className="apple-card flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 text-[12.5px]">
        <div className="flex items-center gap-2 text-[#1D1D1F]">
          <span className="inline-block h-2 w-2 rounded-full bg-[#0071E3]" />
          <span>
            <strong>Model Predictions</strong> reflect the trained Module V{" "}
            <strong>Random Forest</strong> evaluated on snapshot{" "}
            <code className="rounded bg-[#F5F5F7] px-1.5 py-0.5 text-[11.5px]">
              {data.latest_snapshot_timestamp}
            </code>
            .
          </span>
        </div>
        <span className="text-[#86868B]">
          Historical Failure &amp; Maintenance Records:{" "}
          {data.dataset_date_range?.[0]?.slice(0, 10) || "N/A"} →{" "}
          {data.dataset_date_range?.[1]?.slice(0, 10) || "N/A"}
        </span>
      </div>

      {!data.model_available && (
        <div className="rounded-2xl border border-[#FF9F0A]/40 bg-[#FF9F0A]/10 px-5 py-3.5 text-[13px] text-[#8A4B00]">
          <strong>Model Unavailable:</strong>{" "}
          {data.model_error || "Trained model artifact could not be loaded."} Historical metrics remain available below.
        </div>
      )}

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <KpiCard
          title="Total Machines Monitored"
          value={kpis.total_machines}
          subtitle="Azure PdM fleet (models 1–4)"
          badge="Fleet"
          badgeTone="blue"
          icon={<Cpu className="h-4 w-4" />}
        />
        <KpiCard
          title="Predicted Healthy"
          value={data.model_available ? kpis.predicted_healthy_machines : "N/A"}
          subtitle="Model prediction: No failure (class 0)"
          badge="Model Prediction"
          badgeTone="green"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <KpiCard
          title="Predicted Failing"
          value={data.model_available ? kpis.predicted_failing_machines : "N/A"}
          subtitle="Model prediction: Failure within 24h (class 1)"
          badge="Model Prediction"
          badgeTone={kpis.predicted_failing_machines > 0 ? "red" : "green"}
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <KpiCard
          title="Historical Failure Rate"
          value={`${kpis.historical_failure_window_rate_pct}%`}
          subtitle={`${kpis.historical_failure_events.toLocaleString()} historical failure events (24h window label)`}
          badge="Historical"
          badgeTone="neutral"
          icon={<History className="h-4 w-4" />}
        />
        <KpiCard
          title="Maintenance Alerts"
          value={data.model_available ? kpis.active_maintenance_alerts : "N/A"}
          subtitle="Machines at Medium, High, or Critical risk"
          badge="Alerts"
          badgeTone={kpis.active_maintenance_alerts > 0 ? "orange" : "green"}
          icon={<AlertTriangle className="h-4 w-4" />}
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <SectionCard
          title="Historical Failure & Error Trends"
          subtitle="Monthly recorded failures and non-failure errors (historical dataset)"
          className="lg:col-span-2"
        >
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.failure_trends_over_time}>
                <defs>
                  <linearGradient id="failGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#FF3B30" stopOpacity={0.22} />
                    <stop offset="95%" stopColor="#FF3B30" stopOpacity={0.0} />
                  </linearGradient>
                  <linearGradient id="errGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0071E3" stopOpacity={0.18} />
                    <stop offset="95%" stopColor="#0071E3" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis dataKey="month" tick={{ fontSize: 11, fill: "#86868B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: 12,
                    border: "1px solid rgba(0,0,0,0.08)",
                    boxShadow: "0 4px 16px rgba(0,0,0,0.08)",
                    fontSize: 12,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="errors"
                  name="Historical Errors"
                  stroke="#0071E3"
                  strokeWidth={2}
                  fill="url(#errGrad)"
                />
                <Area
                  type="monotone"
                  dataKey="failures"
                  name="Historical Failures"
                  stroke="#FF3B30"
                  strokeWidth={2}
                  fill="url(#failGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Machine Health Distribution"
          subtitle="Current model prediction risk tiers across 100 machines"
        >
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.health_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis dataKey="tier" tick={{ fontSize: 12, fill: "#86868B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} allowDecimals={false} />
                <Tooltip
                  contentStyle={{
                    borderRadius: 12,
                    border: "1px solid rgba(0,0,0,0.08)",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" name="Machines" radius={[8, 8, 0, 0]}>
                  {data.health_distribution.map((entry) => (
                    <Cell
                      key={entry.tier}
                      fill={TIER_COLORS[entry.tier] || "#0071E3"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      {/* Model comparison & Maintenance alerts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Machine Model Comparison"
          subtitle="Fleet count, average age, historical failures, and predicted high-risk units"
        >
          <div className="h-64 w-full mb-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.model_comparison_fleet}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis dataKey="model" tick={{ fontSize: 12, fill: "#86868B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: 12,
                    border: "1px solid rgba(0,0,0,0.08)",
                    fontSize: 12,
                  }}
                />
                <Bar
                  dataKey="historical_failures"
                  name="Historical Failures"
                  fill="#0071E3"
                  radius={[6, 6, 0, 0]}
                />
                <Bar
                  dataKey="machine_count"
                  name="Fleet Size"
                  fill="#86868B"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12.5px]">
              <thead>
                <tr className="border-b border-black/[0.06] text-[#86868B]">
                  <th className="py-2 font-medium">Model</th>
                  <th className="py-2 font-medium text-right">Machines</th>
                  <th className="py-2 font-medium text-right">Avg Age</th>
                  <th className="py-2 font-medium text-right">Hist. Failures</th>
                  <th className="py-2 font-medium text-right">Predicted High/Crit</th>
                </tr>
              </thead>
              <tbody>
                {data.model_comparison_fleet.map((row) => (
                  <tr key={row.model} className="border-b border-black/[0.04] last:border-0">
                    <td className="py-2.5 font-medium text-[#1D1D1F]">{row.model}</td>
                    <td className="py-2.5 text-right tabular-nums">{row.machine_count}</td>
                    <td className="py-2.5 text-right tabular-nums">{row.avg_age} yr</td>
                    <td className="py-2.5 text-right tabular-nums">{row.historical_failures}</td>
                    <td className="py-2.5 text-right tabular-nums font-medium text-[#0071E3]">
                      {row.current_high_risk}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard
          title="Maintenance Alerts & Recent Activity"
          subtitle="Active model-flagged alerts paired with recent recorded maintenance logs"
          action={
            <span className="inline-flex items-center gap-1 text-[12px] text-[#86868B]">
              <Activity className="h-3.5 w-3.5" />
              Snapshot {data.latest_snapshot_timestamp.slice(0, 16)}
            </span>
          }
        >
          <div className="space-y-2.5">
            {data.maintenance_alerts.length === 0 ? (
              <div className="rounded-xl bg-[#F5F5F7] p-4 text-[13px] text-[#86868B]">
                No Medium, High, or Critical risk alerts at this snapshot.
              </div>
            ) : (
              data.maintenance_alerts.map((alert) => (
                <div
                  key={alert.machine_id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-black/[0.06] bg-[#F5F5F7]/60 px-3.5 py-2.5"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        Machine #{alert.machine_id}
                      </span>
                      <span className="text-[12px] text-[#86868B]">{alert.model}</span>
                      <StatusBadge label={alert.risk_level} />
                    </div>
                    <p className="mt-0.5 text-[12px] text-[#86868B]">
                      {alert.recommended_action}
                    </p>
                  </div>
                  <div className="text-right tabular-nums">
                    <div className="text-[13px] font-semibold text-[#1D1D1F]">
                      {alert.failure_probability !== null
                        ? `${(alert.failure_probability * 100).toFixed(1)}%`
                        : "N/A"}
                    </div>
                    <div className="text-[11px] text-[#86868B]">
                      {alert.error_count_24h} err / 24h
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>

          <h3 className="mt-5 mb-2 text-[13px] font-semibold text-[#1D1D1F]">
            Recent Historical Maintenance Activity
          </h3>
          <div className="max-h-52 overflow-y-auto">
            <table className="w-full text-left text-[12px]">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-black/[0.06] text-[#86868B]">
                  <th className="py-1.5 font-medium">Timestamp</th>
                  <th className="py-1.5 font-medium">Machine</th>
                  <th className="py-1.5 font-medium">Model</th>
                  <th className="py-1.5 font-medium">Component</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_maintenance_activity.map((m, idx) => (
                  <tr
                    key={`${m.machine_id}-${m.datetime}-${idx}`}
                    className="border-b border-black/[0.04] last:border-0"
                  >
                    <td className="py-1.5 tabular-nums text-[#86868B]">{m.datetime}</td>
                    <td className="py-1.5 font-medium">#{m.machine_id}</td>
                    <td className="py-1.5 text-[#86868B]">{m.model}</td>
                    <td className="py-1.5 font-medium text-[#0071E3]">{m.component}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
