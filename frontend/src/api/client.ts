import type {
  BacktestSummary,
  ChapterCoverage,
  DemoRunRequest,
  DemoRunResponse,
  EventRecord,
  EvolutionNode,
  EvolutionTreeResponse,
  ExperienceEntry,
  ExperimentOverviewResponse,
  HealthResponse,
  RagChunkResponse,
  RunManifest,
  UsageSummary,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // Ignore non-JSON error body.
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function listExperiments(): Promise<RunManifest[]> {
  return requestJson<RunManifest[]>("/api/experiments");
}

export function getExperimentOverview(expId: string): Promise<ExperimentOverviewResponse> {
  return requestJson<ExperimentOverviewResponse>(
    `/api/experiments/${encodeURIComponent(expId)}/overview`,
  );
}

export function getEvolutionTree(expId: string): Promise<EvolutionTreeResponse> {
  return requestJson<EvolutionTreeResponse>(
    `/api/experiments/${encodeURIComponent(expId)}/tree`,
  );
}

export function getEvolutionNode(expId: string, nodeId: string): Promise<EvolutionNode> {
  return requestJson<EvolutionNode>(
    `/api/experiments/${encodeURIComponent(expId)}/nodes/${encodeURIComponent(nodeId)}`,
  );
}

export function getBacktests(expId: string): Promise<BacktestSummary[]> {
  return requestJson<BacktestSummary[]>(
    `/api/experiments/${encodeURIComponent(expId)}/backtest`,
  );
}

export function getRagCoverage(expId: string): Promise<ChapterCoverage> {
  return requestJson<ChapterCoverage>(`/api/rag/coverage/${encodeURIComponent(expId)}`);
}

export function getRagChunk(expId: string, chunkId: string): Promise<RagChunkResponse> {
  const query = new URLSearchParams({ exp_id: expId });
  return requestJson<RagChunkResponse>(`/api/rag/chunks/${encodeURIComponent(chunkId)}?${query}`);
}

export function getDemoTask(taskId: string): Promise<DemoRunResponse> {
  return requestJson<DemoRunResponse>(`/api/demo/tasks/${encodeURIComponent(taskId)}`);
}

export function getUsage(expId: string): Promise<UsageSummary> {
  return requestJson<UsageSummary>(`/api/experiments/${encodeURIComponent(expId)}/usage`);
}

export function getMemory(expId: string): Promise<ExperienceEntry[]> {
  return requestJson<ExperienceEntry[]>(
    `/api/experiments/${encodeURIComponent(expId)}/memory`,
  );
}

export function getEvents(expId: string): Promise<EventRecord[]> {
  return requestJson<EventRecord[]>(`/api/experiments/${encodeURIComponent(expId)}/events`);
}

export function startDemoRun(payload: DemoRunRequest): Promise<DemoRunResponse> {
  return requestJson<DemoRunResponse>("/api/demo/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function buildDemoStreamUrl(taskId: string, intervalMs?: number): string {
  const query =
    intervalMs !== undefined ? `?interval_ms=${encodeURIComponent(String(intervalMs))}` : "";
  return `${API_BASE}/api/demo/stream/${encodeURIComponent(taskId)}${query}`;
}
