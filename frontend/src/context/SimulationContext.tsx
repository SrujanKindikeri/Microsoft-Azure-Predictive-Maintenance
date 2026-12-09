import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { dashboardApi, extractErrorMessage } from "../services/api";
import type { SimulationSpeed, SimulationStatus } from "../types/dashboard";

interface SimulationContextValue {
  status: SimulationStatus | null;
  loading: boolean;
  error: string | null;
  /** Non-undefined only when historical simulation replay mode is active. */
  activeTimestamp: string | undefined;
  refreshStatus: () => Promise<SimulationStatus | null>;
  start: (opts?: { timestamp?: string; month?: string }) => Promise<void>;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  reset: (exitSimulation?: boolean) => Promise<void>;
  setSpeed: (speed: SimulationSpeed) => Promise<void>;
  seekMonth: (month: string) => Promise<void>;
  seekDate: (dateStr: string) => Promise<void>;
  stepHours: (deltaHours: number) => Promise<void>;
}

const SimulationContext = createContext<SimulationContextValue | undefined>(undefined);

export function SimulationProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<SimulationStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const busyRef = useRef(false);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await dashboardApi.getSimulationStatus();
      setStatus(next);
      setError(null);
      return next;
    } catch (err) {
      setError(extractErrorMessage(err));
      return null;
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  // Poll the backend simulation clock every second only while actively running.
  useEffect(() => {
    if (status?.status !== "running") return;
    const timer = window.setInterval(() => {
      if (!busyRef.current) {
        void refreshStatus();
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [status?.status, refreshStatus]);

  const runAction = useCallback(async (action: () => Promise<SimulationStatus>) => {
    busyRef.current = true;
    setLoading(true);
    try {
      const next = await action();
      setStatus(next);
      setError(null);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      busyRef.current = false;
      setLoading(false);
    }
  }, []);

  const start = useCallback(
    (opts?: { timestamp?: string; month?: string }) =>
      runAction(() => dashboardApi.startSimulation(opts)),
    [runAction]
  );

  const pause = useCallback(
    () => runAction(() => dashboardApi.pauseSimulation()),
    [runAction]
  );

  const resume = useCallback(
    () => runAction(() => dashboardApi.resumeSimulation()),
    [runAction]
  );

  const reset = useCallback(
    (exitSimulation = false) => runAction(() => dashboardApi.resetSimulation(exitSimulation)),
    [runAction]
  );

  const setSpeed = useCallback(
    (speed: SimulationSpeed) => runAction(() => dashboardApi.setSimulationSpeed(speed)),
    [runAction]
  );

  const seekMonth = useCallback(
    (month: string) => runAction(() => dashboardApi.seekSimulation({ month })),
    [runAction]
  );

  const seekDate = useCallback(
    (dateStr: string) => {
      if (!dateStr) return Promise.resolve();
      // Preserve hour when picking a calendar date; 2015-01-01 starts at 06:00:00 and 2016-01-01 ends at 06:00:00.
      const ts =
        dateStr === "2015-01-01"
          ? "2015-01-01 06:00:00"
          : dateStr === "2016-01-01"
            ? "2016-01-01 06:00:00"
            : `${dateStr} 06:00:00`;
      return runAction(() => dashboardApi.seekSimulation({ timestamp: ts }));
    },
    [runAction]
  );

  const stepHours = useCallback(
    (deltaHours: number) => runAction(() => dashboardApi.seekSimulation({ step: deltaHours })),
    [runAction]
  );

  const value = useMemo<SimulationContextValue>(
    () => ({
      status,
      loading,
      error,
      activeTimestamp: status?.active ? status.current_timestamp : undefined,
      refreshStatus,
      start,
      pause,
      resume,
      reset,
      setSpeed,
      seekMonth,
      seekDate,
      stepHours,
    }),
    [status, loading, error, refreshStatus, start, pause, resume, reset, setSpeed, seekMonth, seekDate, stepHours]
  );

  return <SimulationContext.Provider value={value}>{children}</SimulationContext.Provider>;
}

export function useSimulation(): SimulationContextValue {
  const ctx = useContext(SimulationContext);
  if (!ctx) {
    throw new Error("useSimulation must be used inside a SimulationProvider");
  }
  return ctx;
}
