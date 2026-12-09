import axios from "axios";
import type {
  HealthStatus,
  MachineDetailResponse,
  MachineSensorsResponse,
  MachinesListResponse,
  MaintenanceResponse,
  ModelPerformanceResponse,
  OverviewResponse,
  PredictionInput,
  PredictionOutput,
  PredictionsResponse,
  SimulationDataPayload,
  SimulationSpeed,
  SimulationStatus,
} from "../types/dashboard";

const client = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "",
  timeout: 60000,
});

export function extractErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    if (err.code === "ECONNABORTED") {
      return "Request timed out while waiting for the backend API. Please retry.";
    }
    if (!err.response || err.code === "ERR_NETWORK") {
      return "Cannot connect to the backend API (http://127.0.0.1:8000). Verify the FastAPI server is running.";
    }
    const status = err.response.status;
    const detail = (err.response.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === "string" && detail.trim()) {
      return `HTTP ${status}: ${detail}`;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { loc?: string[]; msg?: string };
      return `Validation error (${first.loc?.slice(1).join(".") || "input"}): ${
        first.msg || "Invalid value"
      }`;
    }
    return `HTTP ${status}: ${err.message || "Backend request failed."}`;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "An unexpected error occurred.";
}

export const dashboardApi = {
  async getHealth(): Promise<HealthStatus> {
    const { data } = await client.get<HealthStatus>("/api/health");
    return data;
  },

  async getOverview(asOf?: string): Promise<OverviewResponse> {
    const { data } = await client.get<OverviewResponse>("/api/overview", {
      params: asOf ? { as_of: asOf } : undefined,
    });
    return data;
  },

  async getMachines(asOf?: string): Promise<MachinesListResponse> {
    const { data } = await client.get<MachinesListResponse>("/api/machines", {
      params: asOf ? { as_of: asOf } : undefined,
    });
    return data;
  },

  async getMachineDetail(machineId: number, asOf?: string): Promise<MachineDetailResponse> {
    const { data } = await client.get<MachineDetailResponse>(`/api/machines/${machineId}`, {
      params: asOf ? { as_of: asOf } : undefined,
    });
    return data;
  },

  async getMachineSensors(
    machineId: number,
    startDate?: string,
    endDate?: string,
    asOf?: string
  ): Promise<MachineSensorsResponse> {
    const { data } = await client.get<MachineSensorsResponse>(
      `/api/machines/${machineId}/sensors`,
      {
        params: {
          ...(startDate ? { start_date: startDate } : {}),
          ...(endDate ? { end_date: endDate } : {}),
          ...(asOf ? { as_of: asOf } : {}),
        },
      }
    );
    return data;
  },

  async getPredictions(asOf?: string): Promise<PredictionsResponse> {
    const { data } = await client.get<PredictionsResponse>("/api/predictions", {
      params: asOf ? { as_of: asOf } : undefined,
    });
    return data;
  },

  async predictSingle(payload: PredictionInput): Promise<PredictionOutput> {
    const { data } = await client.post<PredictionOutput>("/api/predict", payload);
    return data;
  },

  async getModelPerformance(): Promise<ModelPerformanceResponse> {
    const { data } = await client.get<ModelPerformanceResponse>("/api/model-performance");
    return data;
  },

  async getMaintenance(asOf?: string): Promise<MaintenanceResponse> {
    const { data } = await client.get<MaintenanceResponse>("/api/maintenance", {
      params: asOf ? { as_of: asOf } : undefined,
    });
    return data;
  },

  async getSimulationStatus(): Promise<SimulationStatus> {
    const { data } = await client.get<SimulationStatus>("/api/simulation/status");
    return data;
  },

  async startSimulation(payload?: {
    timestamp?: string;
    month?: string;
  }): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/start", payload || {});
    return data;
  },

  async pauseSimulation(): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/pause");
    return data;
  },

  async resumeSimulation(): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/resume");
    return data;
  },

  async resetSimulation(exitSimulation = false): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/reset", {
      exit_simulation: exitSimulation,
    });
    return data;
  },

  async setSimulationSpeed(speed: SimulationSpeed): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/speed", { speed });
    return data;
  },

  async seekSimulation(payload: {
    timestamp?: string;
    month?: string;
    step?: number;
  }): Promise<SimulationStatus> {
    const { data } = await client.post<SimulationStatus>("/api/simulation/seek", payload);
    return data;
  },

  async getSimulationData(): Promise<SimulationDataPayload> {
    const { data } = await client.get<SimulationDataPayload>("/api/simulation/data");
    return data;
  },
};
