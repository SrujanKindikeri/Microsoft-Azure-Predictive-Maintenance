import {
  Calendar,
  ChevronLeft,
  ChevronRight,
  Clock,
  Pause,
  Play,
  RotateCcw,
  X,
} from "lucide-react";
import { useSimulation } from "../context/SimulationContext";
import type { SimulationSpeed } from "../types/dashboard";

const SPEEDS: SimulationSpeed[] = [1, 5, 10, 30];

const STATUS_BADGE: Record<
  string,
  { label: string; dot: string; pill: string }
> = {
  idle: {
    label: "Full Dataset View",
    dot: "bg-[#86868B]",
    pill: "bg-black/[0.05] text-[#6E6E73]",
  },
  running: {
    label: "Historical Replay Running",
    dot: "bg-[#28CD41] animate-pulse",
    pill: "bg-[#28CD41]/15 text-[#1B7A2B]",
  },
  paused: {
    label: "Historical Replay Paused",
    dot: "bg-[#FF9F0A]",
    pill: "bg-[#FF9F0A]/15 text-[#A85B00]",
  },
  completed: {
    label: "Replay Completed",
    dot: "bg-[#0071E3]",
    pill: "bg-[#0071E3]/12 text-[#0071E3]",
  },
};

export function SimulationControlPanel() {
  const {
    status,
    loading,
    error,
    start,
    pause,
    resume,
    reset,
    setSpeed,
    seekMonth,
    seekDate,
    stepHours,
  } = useSimulation();

  if (!status) {
    return null;
  }

  const badge = STATUS_BADGE[status.status] || STATUS_BADGE.idle;
  const isRunning = status.status === "running";
  const isPaused = status.status === "paused";
  const isActive = status.active;

  return (
    <section
      aria-label="Historical Simulation Controls"
      className="mb-6 rounded-2xl border border-black/[0.07] bg-white/90 p-4 shadow-[0_2px_12px_rgba(0,0,0,0.03)] backdrop-blur-xl"
    >
      <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
        {/* Left: Status Badge + Simulated Clock + Month + Progress */}
        <div className="flex flex-wrap items-center gap-3">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[12px] font-medium ${badge.pill}`}
          >
            <span className={`h-2 w-2 rounded-full ${badge.dot}`} />
            {badge.label}
          </span>

          <div className="flex items-center gap-2 rounded-xl border border-black/[0.06] bg-[#F5F5F7] px-3 py-1.5">
            <Clock className="h-3.5 w-3.5 text-[#0071E3]" />
            <span className="text-[12px] text-[#86868B]">Simulated Time:</span>
            <span
              data-testid="sim-current-timestamp"
              className="font-mono text-[12.5px] font-semibold text-[#1D1D1F]"
            >
              {isActive ? status.current_timestamp : "Off (2016-01-01 End)"}
            </span>
          </div>

          {isActive && (
            <span className="rounded-lg bg-[#0071E3]/10 px-2.5 py-1 text-[11.5px] font-semibold text-[#0071E3]">
              Month: {status.current_month}
            </span>
          )}

          {isActive && (
            <span className="text-[11.5px] text-[#86868B]">
              Step {status.step_index + 1} / {status.total_steps} ({status.progress_pct.toFixed(1)}%)
            </span>
          )}
        </div>

        {/* Right: Playback + Step + Speed + Month/Date Selectors */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Primary Play / Pause / Resume */}
          {isRunning ? (
            <button
              type="button"
              disabled={loading}
              onClick={() => void pause()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#FF9F0A] px-3.5 py-1.5 text-[12.5px] font-medium text-white shadow-sm transition hover:bg-[#e58e09] disabled:opacity-60"
            >
              <Pause className="h-3.5 w-3.5" />
              Pause
            </button>
          ) : isPaused ? (
            <button
              type="button"
              disabled={loading}
              onClick={() => void resume()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#0071E3] px-3.5 py-1.5 text-[12.5px] font-medium text-white shadow-sm transition hover:bg-[#0062c4] disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              Resume
            </button>
          ) : (
            <button
              type="button"
              disabled={loading}
              onClick={() => void start()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#0071E3] px-3.5 py-1.5 text-[12.5px] font-medium text-white shadow-sm transition hover:bg-[#0062c4] disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              Start Replay
            </button>
          )}

          {/* Previous / Next Hour Step */}
          <div className="inline-flex items-center rounded-xl border border-black/[0.07] bg-[#F5F5F7] p-0.5">
            <button
              type="button"
              disabled={loading || (isActive && status.step_index <= 0)}
              onClick={() => void stepHours(-1)}
              title="Previous 1 hour"
              className="inline-flex items-center gap-0.5 rounded-lg px-2 py-1 text-[12px] font-medium text-[#1D1D1F] transition hover:bg-white disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              -1h
            </button>
            <button
              type="button"
              disabled={loading || (isActive && status.step_index >= status.total_steps - 1)}
              onClick={() => void stepHours(1)}
              title="Next 1 hour"
              className="inline-flex items-center gap-0.5 rounded-lg px-2 py-1 text-[12px] font-medium text-[#1D1D1F] transition hover:bg-white disabled:opacity-40"
            >
              +1h
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Speed Selector */}
          <div
            className="inline-flex items-center rounded-xl border border-black/[0.07] bg-[#F5F5F7] p-0.5"
            role="group"
            aria-label="Simulation speed"
          >
            {SPEEDS.map((spd) => {
              const selected = status.speed === spd;
              return (
                <button
                  key={spd}
                  type="button"
                  disabled={loading}
                  onClick={() => void setSpeed(spd)}
                  className={`rounded-lg px-2.5 py-1 text-[12px] font-medium transition ${
                    selected
                      ? "bg-[#0071E3] text-white shadow-sm"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  {spd}x
                </button>
              );
            })}
          </div>

          {/* Month Selector */}
          <select
            aria-label="Jump to month"
            disabled={loading}
            value={status.current_month}
            onChange={(e) => void seekMonth(e.target.value)}
            className="rounded-xl border border-black/[0.08] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#1D1D1F] outline-none transition focus:border-[#0071E3]"
          >
            {status.available_months.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          {/* Date Picker */}
          <label className="inline-flex items-center gap-1.5 rounded-xl border border-black/[0.08] bg-white px-2.5 py-1 text-[12px] text-[#1D1D1F]">
            <Calendar className="h-3.5 w-3.5 text-[#86868B]" />
            <input
              aria-label="Jump to date"
              type="date"
              min="2015-01-01"
              max="2016-01-01"
              value={status.current_date}
              onChange={(e) => void seekDate(e.target.value)}
              className="bg-transparent text-[12px] font-medium text-[#1D1D1F] outline-none"
            />
          </label>

          {/* Reset */}
          <button
            type="button"
            disabled={loading}
            onClick={() => void reset(false)}
            title="Reset simulation clock to 2015-01-02 05:00"
            className="inline-flex items-center gap-1 rounded-xl border border-black/[0.08] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#1D1D1F] transition hover:bg-black/[0.04] disabled:opacity-60"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>

          {/* Exit Simulation */}
          {isActive && (
            <button
              type="button"
              disabled={loading}
              onClick={() => void reset(true)}
              title="Exit simulation and return to full historical dataset view"
              className="inline-flex items-center gap-1 rounded-xl border border-black/[0.08] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#6E6E73] transition hover:bg-black/[0.04] hover:text-[#1D1D1F]"
            >
              <X className="h-3.5 w-3.5" />
              Exit
            </button>
          )}
        </div>
      </div>

      {/* Progress Bar & Scope Clarification */}
      {isActive && (
        <div className="mt-3 flex flex-col gap-1.5">
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-black/[0.06]">
            <div
              className="h-full rounded-full bg-[#0071E3] transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(0.5, status.progress_pct))}%` }}
            />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#86868B]">
            <span>
              Historical Replay Mode ({status.speed}x = {status.speed} simulated{" "}
              {status.speed === 1 ? "hour" : "hours"}/sec). Showing only telemetry, errors, failures,
              and maintenance recorded up to {status.current_timestamp}.
            </span>
            {!status.model_warmed_up && (
              <span className="font-medium text-[#A85B00]">
                24h warm-up window (first full rolling window starts 2015-01-02 05:00:00)
              </span>
            )}
          </div>
        </div>
      )}

      {error && (
        <div className="mt-2 rounded-xl bg-[#FF3B30]/10 px-3 py-1.5 text-[12px] text-[#D70015]">
          Simulation sync error: {error}
        </div>
      )}
    </section>
  );
}
