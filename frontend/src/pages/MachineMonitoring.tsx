import { useCallback, useEffect, useState } from "react";
import { Info } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { SectionCard } from "../components/SectionCard";
import { ErrorState, LoadingState } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { useSimulation } from "../context/SimulationContext";
import { dashboardApi, extractErrorMessage } from "../services/api";
import type {
  MachineDetailResponse,
  MachineSensorsResponse,
  MachineSummary,
} from "../types/dashboard";

const PRESETS = [
  { label: "7 Days", days: 7 },
  { label: "14 Days", days: 14 },
  { label: "30 Days", days: 30 },
  { label: "Full Year", days: 365 },
];

export function MachineMonitoring() {
  const { activeTimestamp } = useSimulation();
  const [machines, setMachines] = useState<MachineSummary[]>([]);
  const [selectedId, setSelectedId] = useState<number>(1);
  const [detail, setDetail] = useState<MachineDetailResponse | null>(null);
  const [sensors, setSensors] = useState<MachineSensorsResponse | null>(null);
  const [startDate, setStartDate] = useState<string>("2015-12-18");
  const [endDate, setEndDate] = useState<string>("2016-01-01");
  const [compareSensors, setCompareSensors] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(true);
  const [sensorLoading, setSensorLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadMachines = useCallback(async (asOf?: string) => {
    setError(null);
    try {
      const listRes = await dashboardApi.getMachines(asOf);
      setMachines(listRes.machines);
      if (listRes.machines.length > 0) {
        setSelectedId((prev) =>
          listRes.machines.some((m) => m.machine_id === prev)
            ? prev
            : listRes.machines[0].machine_id
        );
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const loadSelectedMachine = useCallback(
    async (machineId: number, start?: string, end?: string, asOf?: string) => {
      setSensorLoading((prev) => (asOf ? prev : true));
      setError(null);
      try {
        const effectiveEnd = asOf ? undefined : end;
        const effectiveStart = asOf ? undefined : start;
        const [detailRes, sensorRes] = await Promise.all([
          dashboardApi.getMachineDetail(machineId, asOf),
          dashboardApi.getMachineSensors(machineId, effectiveStart, effectiveEnd, asOf),
        ]);
        setDetail(detailRes);
        setSensors(sensorRes);
      } catch (err) {
        setError(extractErrorMessage(err));
      } finally {
        setSensorLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    void loadMachines(activeTimestamp);
  }, [loadMachines, activeTimestamp]);

  useEffect(() => {
    if (machines.length > 0) {
      void loadSelectedMachine(selectedId, startDate, endDate, activeTimestamp);
    }
  }, [selectedId, startDate, endDate, activeTimestamp, machines.length, loadSelectedMachine]);

  const applyPreset = (days: number) => {
    const anchor = activeTimestamp ? activeTimestamp.replace(" ", "T") : "2016-01-01T06:00:00";
    const end = new Date(anchor);
    const start = new Date(end.getTime() - days * 86400 * 1000);
    const minDate = new Date("2015-01-01T06:00:00");
    const clampedStart = start < minDate ? minDate : start;
    setStartDate(clampedStart.toISOString().slice(0, 10));
    setEndDate(end.toISOString().slice(0, 10));
  };

  if (loading && machines.length === 0) return <LoadingState message="Loading machine inventory..." />;
  if (error && !detail) return <ErrorState message={error} onRetry={() => loadMachines(activeTimestamp)} />;

  const m = detail?.machine;

  return (
    <div className="space-y-6">
      {/* Control Bar */}
      <div className="apple-card p-4 sm:p-5 flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label className="block text-[11.5px] font-medium text-[#86868B] mb-1">
              Select Machine
            </label>
            <select
              value={selectedId}
              onChange={(e) => setSelectedId(Number(e.target.value))}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3.5 py-2 text-[13px] font-medium text-[#1D1D1F] focus:border-[#0071E3] focus:outline-none"
            >
              {machines.map((item) => (
                <option key={item.machine_id} value={item.machine_id}>
                  Machine #{item.machine_id} ({item.model}, Age {item.age}) — {item.risk_level}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-[11.5px] font-medium text-[#86868B] mb-1">
              Start Date
            </label>
            <input
              type="date"
              value={startDate}
              min="2015-01-01"
              max="2016-01-01"
              onChange={(e) => setStartDate(e.target.value)}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[13px] text-[#1D1D1F] focus:border-[#0071E3] focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-[11.5px] font-medium text-[#86868B] mb-1">
              End Date
            </label>
            <input
              type="date"
              value={endDate}
              min="2015-01-01"
              max="2016-01-01"
              onChange={(e) => setEndDate(e.target.value)}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-2 text-[13px] text-[#1D1D1F] focus:border-[#0071E3] focus:outline-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              onClick={() => applyPreset(p.days)}
              className="rounded-full border border-black/10 bg-[#F5F5F7] px-3 py-1.5 text-[12px] font-medium text-[#1D1D1F] transition hover:bg-black/5"
            >
              {p.label}
            </button>
          ))}
          <button
            onClick={() => setCompareSensors((v) => !v)}
            className={`rounded-full px-3.5 py-1.5 text-[12px] font-medium transition ${
              compareSensors
                ? "bg-[#0071E3] text-white"
                : "border border-black/10 bg-white text-[#1D1D1F]"
            }`}
          >
            {compareSensors ? "Sensor Comparison: On" : "Sensor Comparison: Off"}
          </button>
        </div>
      </div>

      {/* Machine Header & Sensor Availability */}
      {m && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="apple-card p-5">
            <div className="text-[12px] text-[#86868B]">Machine Identity</div>
            <div className="mt-1.5 text-[24px] font-semibold text-[#1D1D1F]">
              #{m.machine_id}
            </div>
            <div className="mt-1 text-[13px] text-[#86868B]">
              Model: <strong className="text-[#1D1D1F]">{m.model}</strong> · Age{" "}
              <strong className="text-[#1D1D1F]">{m.age} yr</strong>
            </div>
          </div>

          <div className="apple-card p-5">
            <div className="text-[12px] text-[#86868B]">Current Model Health Status</div>
            <div className="mt-2 flex items-center gap-2">
              <StatusBadge label={m.health_status} />
              <StatusBadge label={m.risk_level} />
            </div>
            <div className="mt-2 text-[12.5px] text-[#86868B] tabular-nums">
              Model Risk Score:{" "}
              <strong className="text-[#1D1D1F]">
                {m.failure_probability !== null
                  ? `${(m.failure_probability * 100).toFixed(2)}%`
                  : "Unavailable"}
              </strong>
            </div>
          </div>

          <div className="apple-card p-5">
            <div className="text-[12px] text-[#86868B]">Available Telemetry Sensors</div>
            <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[12.5px] tabular-nums">
              <div>
                Voltage: <strong>{m.volt} V</strong>
              </div>
              <div>
                Rotation: <strong>{m.rotate} RPM</strong>
              </div>
              <div>
                Pressure: <strong>{m.pressure}</strong>
              </div>
              <div>
                Vibration: <strong>{m.vibration}</strong>
              </div>
            </div>
          </div>

          <div className="apple-card p-5 bg-[#F5F5F7]/70">
            <div className="flex items-center gap-1.5 text-[12px] font-medium text-[#1D1D1F]">
              <Info className="h-3.5 w-3.5 text-[#0071E3]" />
              Sensors Not in Azure PdM Dataset
            </div>
            <div className="mt-2 space-y-1 text-[12px] text-[#86868B]">
              <div>
                Temperature: <span className="font-medium text-[#1D1D1F]">Unavailable</span>
              </div>
              <div>
                Torque: <span className="font-medium text-[#1D1D1F]">Unavailable</span>
              </div>
              <div>
                Tool Wear: <span className="font-medium text-[#1D1D1F]">Unavailable</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-[#FF3B30]/30 bg-[#FF3B30]/10 px-4 py-3 text-[13px] text-[#C91C15]">
          {error}
        </div>
      )}

      {/* Charts */}
      <SectionCard
        title={`Sensor Trends — Machine #${selectedId}`}
        subtitle={
          sensors
            ? `${sensors.point_count} points (${sensors.resolution.replace("_", " ")}) · ${sensors.start_date} to ${sensors.end_date}`
            : "Loading sensor history..."
        }
      >
        {sensorLoading || !sensors ? (
          <div className="h-72 flex items-center justify-center text-[13px] text-[#86868B]">
            Loading telemetry series...
          </div>
        ) : compareSensors ? (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="h-64">
              <div className="mb-2 text-[12.5px] font-medium text-[#1D1D1F]">
                Voltage (V) &amp; Rotational Speed (RPM)
              </div>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sensors.series}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                  <XAxis
                    dataKey="datetime"
                    tickFormatter={(v: string) => v.slice(5, 13)}
                    tick={{ fontSize: 10.5, fill: "#86868B" }}
                  />
                  <YAxis yAxisId="left" tick={{ fontSize: 11, fill: "#0071E3" }} />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    tick={{ fontSize: 11, fill: "#28CD41" }}
                  />
                  <Tooltip
                    contentStyle={{
                      borderRadius: 12,
                      border: "1px solid rgba(0,0,0,0.08)",
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="volt"
                    name="Voltage (V)"
                    stroke="#0071E3"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="rotate"
                    name="Rotation (RPM)"
                    stroke="#28CD41"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="h-64">
              <div className="mb-2 text-[12.5px] font-medium text-[#1D1D1F]">
                Pressure &amp; Vibration
              </div>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sensors.series}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                  <XAxis
                    dataKey="datetime"
                    tickFormatter={(v: string) => v.slice(5, 13)}
                    tick={{ fontSize: 10.5, fill: "#86868B" }}
                  />
                  <YAxis yAxisId="left" tick={{ fontSize: 11, fill: "#FF9F0A" }} />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    tick={{ fontSize: 11, fill: "#FF3B30" }}
                  />
                  <Tooltip
                    contentStyle={{
                      borderRadius: 12,
                      border: "1px solid rgba(0,0,0,0.08)",
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="pressure"
                    name="Pressure"
                    stroke="#FF9F0A"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="vibration"
                    name="Vibration"
                    stroke="#FF3B30"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sensors.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" vertical={false} />
                <XAxis
                  dataKey="datetime"
                  tickFormatter={(v: string) => v.slice(5, 13)}
                  tick={{ fontSize: 11, fill: "#86868B" }}
                />
                <YAxis tick={{ fontSize: 11, fill: "#86868B" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: 12,
                    border: "1px solid rgba(0,0,0,0.08)",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="volt" name="Voltage (V)" stroke="#0071E3" dot={false} />
                <Line type="monotone" dataKey="pressure" name="Pressure" stroke="#FF9F0A" dot={false} />
                <Line type="monotone" dataKey="vibration" name="Vibration" stroke="#FF3B30" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Window Summary Stats */}
        {sensors && (
          <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {(["volt", "rotate", "pressure", "vibration"] as const).map((sensorKey) => {
              const st = sensors.summary_stats[sensorKey];
              if (!st) return null;
              return (
                <div
                  key={sensorKey}
                  className="rounded-xl border border-black/[0.06] bg-[#F5F5F7]/70 p-3 text-[12px]"
                >
                  <div className="font-semibold capitalize text-[#1D1D1F]">{sensorKey}</div>
                  <div className="mt-1 text-[#86868B] tabular-nums">
                    Mean: <strong className="text-[#1D1D1F]">{st.mean}</strong> · Std: {st.std}
                  </div>
                  <div className="text-[#86868B] tabular-nums">
                    Range: {st.min} – {st.max}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </SectionCard>

      {/* Historical Machine Activity */}
      {detail && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <SectionCard title="Recent Failures" subtitle="Historical failure log for this machine">
            {detail.recent_failures.length === 0 ? (
              <p className="text-[13px] text-[#86868B]">No historical failures recorded.</p>
            ) : (
              <ul className="space-y-2 text-[12.5px]">
                {detail.recent_failures.map((f, idx) => (
                  <li
                    key={idx}
                    className="flex items-center justify-between rounded-xl bg-[#FF3B30]/[0.06] px-3 py-2"
                  >
                    <span className="tabular-nums text-[#86868B]">{f.datetime}</span>
                    <span className="font-semibold text-[#C91C15]">{f.failure}</span>
                  </li>
                ))}
              </ul>
            )}
          </SectionCard>

          <SectionCard title="Recent Error Logs" subtitle="Non-failure error codes">
            {detail.recent_errors.length === 0 ? (
              <p className="text-[13px] text-[#86868B]">No recent errors recorded.</p>
            ) : (
              <ul className="max-h-60 overflow-y-auto space-y-2 text-[12.5px]">
                {detail.recent_errors.map((e, idx) => (
                  <li
                    key={idx}
                    className="flex items-center justify-between rounded-xl bg-[#F5F5F7] px-3 py-2"
                  >
                    <span className="tabular-nums text-[#86868B]">{e.datetime}</span>
                    <span className="font-medium text-[#A85B00]">{e.error_id}</span>
                  </li>
                ))}
              </ul>
            )}
          </SectionCard>

          <SectionCard title="Maintenance History" subtitle="Recorded component replacements">
            {detail.recent_maintenance.length === 0 ? (
              <p className="text-[13px] text-[#86868B]">No maintenance records found.</p>
            ) : (
              <ul className="max-h-60 overflow-y-auto space-y-2 text-[12.5px]">
                {detail.recent_maintenance.map((r, idx) => (
                  <li
                    key={idx}
                    className="flex items-center justify-between rounded-xl bg-[#F5F5F7] px-3 py-2"
                  >
                    <span className="tabular-nums text-[#86868B]">{r.datetime}</span>
                    <span className="font-medium text-[#0071E3]">{r.comp}</span>
                  </li>
                ))}
              </ul>
            )}
          </SectionCard>
        </div>
      )}
    </div>
  );
}
