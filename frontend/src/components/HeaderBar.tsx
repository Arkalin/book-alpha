import {
  Activity,
  BarChart3,
  BookOpen,
  GitBranch,
  Moon,
  Radio,
  RefreshCw,
  Sun,
} from "lucide-react";

import { useTheme } from "../theme/ThemeContext";
import type { HealthResponse, RunManifest } from "../types/api";
import { MockBadge } from "./StatusBadge";

export type DashboardTab = "overview" | "evolution" | "diagnosis" | "demo";

interface HeaderBarProps {
  activeTab: DashboardTab;
  onSelectTab: (tab: DashboardTab) => void;
  experiments: RunManifest[];
  selectedExpId: string;
  onSelectExpId: (expId: string) => void;
  health: HealthResponse | null;
  onRefresh: () => void;
  isRefreshing: boolean;
}

const TABS: { id: DashboardTab; label: string; subtitle: string; icon: typeof BarChart3 }[] = [
  { id: "overview", label: "Overview", subtitle: "消融总览", icon: BarChart3 },
  { id: "evolution", label: "Evolution Explorer", subtitle: "进化树谱系", icon: GitBranch },
  { id: "diagnosis", label: "Decay Diagnosis", subtitle: "6 维衰减诊断", icon: Activity },
  { id: "demo", label: "Live Demo", subtitle: "实时进化流", icon: Radio },
];

export function HeaderBar({
  activeTab,
  onSelectTab,
  experiments,
  selectedExpId,
  onSelectExpId,
  health,
  onRefresh,
  isRefreshing,
}: HeaderBarProps) {
  const { theme, toggleTheme } = useTheme();
  const activeExperiment = experiments.find((exp) => exp.exp_id === selectedExpId);

  return (
    <header
      className="sticky top-0 z-30 border-b backdrop-blur-md"
      style={{
        backgroundColor: "color-mix(in srgb, var(--bg-surface) 92%, transparent)",
        borderColor: "var(--border-subtle)",
      }}
    >
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 lg:px-6">
        <div className="flex items-center gap-3">
          <div
            className="flex h-9 w-9 items-center justify-center rounded-xl font-bold"
            style={{
              background: "linear-gradient(135deg, var(--accent), var(--purple))",
              color: "#ffffff",
            }}
          >
            <BookOpen className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-bold tracking-tight">BookAlpha</span>
              <span
                className="rounded px-1.5 py-0.5 text-[10px] font-mono font-medium"
                style={{
                  background: "var(--bg-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                v{health?.version ?? "0.1.0"}
              </span>
            </div>
            <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
              书籍双库 RAG · 6 维 IC 衰减诊断 · 自主因子进化看板
            </p>
          </div>
        </div>

        <nav className="grid w-full grid-cols-2 items-center gap-1 rounded-xl p-1 sm:flex sm:w-auto" style={{ background: "var(--bg-subtle)" }}>
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                aria-pressed={active}
                onClick={() => onSelectTab(tab.id)}
                className="flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all"
                style={{
                  background: active ? "var(--bg-surface)" : "transparent",
                  color: active ? "var(--accent-text)" : "var(--text-secondary)",
                  boxShadow: active ? "var(--shadow-card)" : "none",
                }}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{tab.label}</span>
                <span className="hidden text-[11px] opacity-70 xl:inline">· {tab.subtitle}</span>
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5">
            <label
              htmlFor="exp-selector"
              className="hidden text-xs font-medium sm:inline"
              style={{ color: "var(--text-muted)" }}
            >
              实验
            </label>
            <select
              id="exp-selector"
              value={selectedExpId}
              onChange={(e) => onSelectExpId(e.target.value)}
              disabled={experiments.length === 0}
              className="rounded-lg border px-2.5 py-1.5 text-xs font-medium outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              {experiments.length === 0 ? (
                <option value="">暂无实验记录</option>
              ) : (
                experiments.map((exp) => (
                  <option key={exp.exp_id} value={exp.exp_id}>
                    {exp.exp_id} ({exp.ablation_name} · {exp.evaluated}/{exp.budget})
                    {exp.is_mock ? " [MOCK]" : ""}
                  </option>
                ))
              )}
            </select>
            {activeExperiment?.is_mock && <MockBadge />}
          </div>

          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border transition-colors"
            style={{
              borderColor: "var(--border-subtle)",
              background: "var(--bg-elevated)",
              color: "var(--text-secondary)",
            }}
            title="刷新实验数据"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`} />
          </button>

          <button
            type="button"
            onClick={toggleTheme}
            className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors"
            style={{
              borderColor: "var(--border-subtle)",
              background: "var(--bg-elevated)",
              color: "var(--text-secondary)",
            }}
            title="切换浅色学术风 / 深色终端风"
          >
            {theme === "dark" ? (
              <>
                <Sun className="h-3.5 w-3.5" style={{ color: "var(--warning)" }} />
                <span className="hidden md:inline">浅色报告</span>
              </>
            ) : (
              <>
                <Moon className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                <span className="hidden md:inline">深色终端</span>
              </>
            )}
          </button>

          <div
            className="hidden items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] sm:flex"
            style={{
              borderColor: "var(--border-subtle)",
              background: "var(--bg-elevated)",
              color: health ? "var(--positive)" : "var(--negative)",
            }}
            title={health ? `后端已连接 (${health.service})` : "无法连接 FastAPI 后端"}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ background: health ? "var(--positive)" : "var(--negative)" }}
            />
            <span>{health ? "API 在线" : "API 离线"}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
