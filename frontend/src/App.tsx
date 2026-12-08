import { useCallback, useEffect, useState } from "react";

import { getHealth, listExperiments } from "./api/client";
import { HeaderBar, type DashboardTab } from "./components/HeaderBar";
import { ThemeProvider } from "./theme/ThemeContext";
import type { HealthResponse, RunManifest } from "./types/api";
import { DecayDiagnosisView } from "./views/DecayDiagnosisView";
import { EvolutionExplorerView } from "./views/EvolutionExplorerView";
import { LiveDemoView } from "./views/LiveDemoView";
import { OverviewView } from "./views/OverviewView";

function DashboardShell() {
  const [activeTab, setActiveTab] = useState<DashboardTab>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [experiments, setExperiments] = useState<RunManifest[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [refreshToken, setRefreshToken] = useState(0);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [focusedNode, setFocusedNode] = useState<{ expId: string; nodeId: string } | null>(null);
  const [diagPrimaryId, setDiagPrimaryId] = useState<string | null>(null);
  const [diagCompareId, setDiagCompareId] = useState<string | null>(null);

  const fetchInitialData = useCallback(async () => {
    setIsRefreshing(true);
    setLoadError(null);
    try {
      const [h, exps] = await Promise.all([getHealth(), listExperiments()]);
      setHealth(h);
      setExperiments(exps);
      setSelectedExpId((prev) => {
        if (prev && exps.some((e) => e.exp_id === prev)) return prev;
        return exps[0]?.exp_id ?? "";
      });
      setRefreshToken((t) => t + 1);
    } catch (err: unknown) {
      setHealth(null);
      setLoadError(
        err instanceof Error
          ? `无法连接 BookAlpha 后端服务：${err.message}`
          : "无法连接 BookAlpha 后端服务",
      );
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void fetchInitialData();
  }, [fetchInitialData]);

  const handleJumpToDiagnosis = (primaryNodeId: string, compareNodeId?: string | null) => {
    setDiagPrimaryId(primaryNodeId);
    setDiagCompareId(compareNodeId ?? null);
    setActiveTab("diagnosis");
  };

  const handleInspectNodeFromDemo = (expId: string, nodeId: string) => {
    setSelectedExpId(expId);
    setFocusedNode({ expId, nodeId });
    setActiveTab("evolution");
    if (!experiments.some((e) => e.exp_id === expId)) void fetchInitialData();
  };

  return (
    <div className="min-h-screen flex flex-col">
      <HeaderBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        experiments={experiments}
        selectedExpId={selectedExpId}
        onSelectExpId={setSelectedExpId}
        health={health}
        onRefresh={() => void fetchInitialData()}
        isRefreshing={isRefreshing}
      />

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-5 lg:px-6">
        {loadError && (
          <div
            className="mb-4 rounded-xl border px-4 py-3 text-xs"
            style={{
              background: "var(--negative-soft)",
              borderColor: "var(--negative)",
              color: "var(--negative)",
            }}
          >
            {loadError} — 请确认后端已启动：
            <code className="ml-1 font-mono">
              uvicorn backend.app.main:app --reload --port 8000
            </code>
          </div>
        )}

        {activeTab === "overview" && (
          <OverviewView
            experiments={experiments}
            selectedExpId={selectedExpId}
            onSelectExpId={setSelectedExpId}
            refreshToken={refreshToken}
          />
        )}

        {activeTab === "evolution" && (
          <EvolutionExplorerView
            key={selectedExpId}
            expId={selectedExpId}
            initialNodeId={focusedNode?.expId === selectedExpId ? focusedNode.nodeId : null}
            onJumpToDiagnosis={handleJumpToDiagnosis}
            refreshToken={refreshToken}
          />
        )}

        {activeTab === "diagnosis" && (
          <DecayDiagnosisView
            expId={selectedExpId}
            initialPrimaryId={diagPrimaryId}
            initialCompareId={diagCompareId}
            refreshToken={refreshToken}
          />
        )}

        {activeTab === "demo" && (
          <LiveDemoView
            experiments={experiments}
            selectedExpId={selectedExpId}
            onInspectNode={handleInspectNodeFromDemo}
          />
        )}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <DashboardShell />
    </ThemeProvider>
  );
}
