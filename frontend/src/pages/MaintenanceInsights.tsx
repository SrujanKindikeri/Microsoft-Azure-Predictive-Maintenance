import { useCallback, useEffect, useMemo, useState } from "react";
import { Info, Search } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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
import type { MaintenanceResponse } from "../types/dashboard";

const ERROR_COLORS = ["#0071E3", "#28CD41", "#FF9F0A", "#FF3B30", "#5856D6"];

export function MaintenanceInsights() {
  const { activeTimestamp } = useSimulation();
  const [data, setData] = useState<MaintenanceResponse | null>(null);
  const [query, setQuery] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (asOf?: string) => {
    setError(null);
    try {
      const res = await dashboardApi.getMaintenance(asOf);
      setData(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(activeTimestamp);
  }, [load, activeTimestamp]);

  const filteredMachines = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    if (!q) return data.machine_failure_history;
    return data.machine_failure_history.filter(
      (m) =>
        String(m.machine_id).includes(q) ||
        m.model.toLowerCase().includes(q) ||
        m.components_failed.toLowerCase().includes(q) ||
        m.current_risk_level.toLowerCase().includes(q)
    );
  }, [data, query]);

  if (loading && !data) return <LoadingState message="Loading maintenance and failure history..." />;
  if ((error || !data) && !data) return <ErrorState message={error || "Maintenance data unavailable."} onRetry={() => load(activeTimestamp)} />;
  if (!data) return null;

  const { historical_failures_summary: sum } = data;
  const errorKeys = data.error_totals.map((e) => e.error_id);

  return (
    <div className="space-y-6">
      {/* KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Historical Failures"
          value={sum.total_failures.toLocaleString()}
          subtitle={`Across ${sum.machines_with_failures} machines`}
          badge="Historical"
        />
        <KpiCard
          title="Recorded Errors"
          value={sum.total_errors.toLocaleString()}
          subtitle="Non-failure error events (error1–error5)"
          badge="Historical"
        />
        <KpiCard
          title="Maintenance Events"
          value={sum.total_maintenance_events.toLocaleString()}
          subtitle="Component replacements in PdM_maint.csv"
          badge="Historical"
        />
        <KpiCard
          title="Machines Flagged for Inspection"
          value={data.inspection_recommendations.length}
          subtitle="Rule-based inspection alerts"
          badge="Decision Support"
          badgeTone={data.inspection_recommendations.length > 0 ? "orange" : "green"}
        />
      </div>

      {/* Methodology Note */}
      <div className="apple-card flex items-start gap-2.5 px-5 py-3.5 text-[12.5px] text-[#86868B]">
        <Info className="h-4 w-4 shrink-0 mt-0.5 text-[#0071E3]" />
        <span>{data.methodology_note}</span>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Historical Failures by Component"
          subtitle="Recorded component failures across comp1–comp4"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.failures_by_component}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis dataKey="component" tick={{ fontSize: 12, fill: "#86868B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} />
                <Tooltip contentStyle={{ borderRadius: 12, fontSize: 12 }} />
                <Bar dataKey="count" name="Failure Count" fill="#FF3B30" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Error-Type Trends Over Time"
          subtitle="Monthly frequency across error1–error5"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.error_type_trends}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis dataKey="month" tick={{ fontSize: 11, fill: "#86868B" }} />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} />
                <Tooltip contentStyle={{ borderRadius: 12, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {errorKeys.map((ek, idx) => (
                  <Line
                    key={ek}
                    type="monotone"
                    dataKey={ek}
                    stroke={ERROR_COLORS[idx % ERROR_COLORS.length]}
                    strokeWidth={2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      {/* Inspection Recommendations & Recent Maint */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Machines Requiring Inspection"
          subtitle="Rule-based prioritization using model risk, 24h errors, maintenance interval, and failure history"
        >
          {data.inspection_recommendations.length === 0 ? (
            <p className="text-[13px] text-[#86868B]">
              No machines meet inspection escalation thresholds.
            </p>
          ) : (
            <div className="max-h-80 overflow-y-auto space-y-2.5">
              {data.inspection_recommendations.map((rec) => (
                <div
                  key={rec.machine_id}
                  className="rounded-2xl border border-black/[0.06] bg-[#F5F5F7]/70 p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-[13.5px] font-semibold text-[#1D1D1F]">
                        Machine #{rec.machine_id}
                      </span>
                      <span className="text-[12px] text-[#86868B]">{rec.model}</span>
                      <StatusBadge label={rec.priority} />
                    </div>
                    <span className="text-[12px] text-[#86868B] tabular-nums">
                      Hist. Failures: {rec.historical_failures} · {rec.days_since_maint}d since maint
                    </span>
                  </div>
                  <div className="mt-1.5 text-[12px] text-[#1D1D1F]">
                    {rec.reasons.join(" · ")}
                  </div>
                  <div className="mt-1 text-[11.5px] text-[#86868B]">
                    {rec.recommended_action}
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Recent Maintenance History"
          subtitle="Latest 30 recorded maintenance events from PdM_maint.csv"
        >
          <div className="max-h-80 overflow-y-auto">
            <table className="w-full text-left text-[12.5px]">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-black/[0.06] text-[#86868B]">
                  <th className="py-2 font-medium">Timestamp</th>
                  <th className="py-2 font-medium">Machine</th>
                  <th className="py-2 font-medium">Model</th>
                  <th className="py-2 font-medium">Component</th>
                </tr>
              </thead>
              <tbody>
                {data.recent_maintenance_history.map((r, idx) => (
                  <tr
                    key={`${r.machine_id}-${r.datetime}-${idx}`}
                    className="border-b border-black/[0.04] last:border-0"
                  >
                    <td className="py-2 tabular-nums text-[#86868B]">{r.datetime}</td>
                    <td className="py-2 font-medium">#{r.machine_id}</td>
                    <td className="py-2 text-[#86868B]">{r.model}</td>
                    <td className="py-2 font-medium text-[#0071E3]">{r.component}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>

      {/* Machine-Wise Failure History */}
      <SectionCard
        title="Machine-Wise Failure History"
        subtitle="Complete fleet breakdown of historical failures, errors, maintenance events, and current model risk"
        action={
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-[#86868B]" />
            <input
              type="text"
              placeholder="Filter machine, model, component..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="rounded-full border border-black/10 bg-[#F5F5F7] pl-8 pr-3.5 py-1.5 text-[12.5px] text-[#1D1D1F] focus:border-[#0071E3] focus:outline-none"
            />
          </div>
        }
      >
        <div className="max-h-96 overflow-auto">
          <table className="w-full text-left text-[12.5px]">
            <thead className="sticky top-0 bg-white">
              <tr className="border-b border-black/[0.06] text-[#86868B]">
                <th className="py-2 font-medium">Machine</th>
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 font-medium text-right">Age</th>
                <th className="py-2 font-medium text-right">Failures</th>
                <th className="py-2 font-medium text-right">Errors</th>
                <th className="py-2 font-medium text-right">Maint.</th>
                <th className="py-2 font-medium pl-3">Components Failed</th>
                <th className="py-2 font-medium">Last Failure</th>
                <th className="py-2 font-medium">Current Risk</th>
              </tr>
            </thead>
            <tbody>
              {filteredMachines.map((m) => (
                <tr
                  key={m.machine_id}
                  className="border-b border-black/[0.04] last:border-0 hover:bg-[#F5F5F7]/60"
                >
                  <td className="py-2 font-semibold">#{m.machine_id}</td>
                  <td className="py-2 text-[#86868B]">{m.model}</td>
                  <td className="py-2 text-right tabular-nums">{m.age}</td>
                  <td className="py-2 text-right tabular-nums font-semibold text-[#C91C15]">
                    {m.failure_count}
                  </td>
                  <td className="py-2 text-right tabular-nums">{m.error_count}</td>
                  <td className="py-2 text-right tabular-nums">{m.maint_count}</td>
                  <td className="py-2 pl-3 text-[#86868B]">{m.components_failed}</td>
                  <td className="py-2 tabular-nums text-[#86868B]">{m.last_failure}</td>
                  <td className="py-2">
                    <StatusBadge label={m.current_risk_level} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
