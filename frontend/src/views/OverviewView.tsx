import type * as echarts from "echarts";
import { AlertTriangle, Coins, Layers, ShieldCheck, Sparkles } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { getBacktests, getExperimentOverview, getRagCoverage } from "../api/client";
import { EChart } from "../components/EChart";
import { MockBadge } from "../components/StatusBadge";
import { useTheme } from "../theme/ThemeContext";
import type {
  BacktestSummary,
  ChapterCoverage,
  DailyPoint,
  DerivationType,
  ExperimentOverviewResponse,
  RejectReasonCategory,
  RunManifest,
  SynthesisMode,
} from "../types/api";
import {
  DERIVATION_LABELS,
  REJECT_REASON_LABELS,
  SYNTHESIS_MODE_LABELS,
  fmtInt,
  fmtNum,
  fmtPct,
  fmtUsd,
} from "../utils/format";

interface OverviewViewProps {
  experiments: RunManifest[];
  selectedExpId: string;
  onSelectExpId: (expId: string) => void;
  refreshToken: number;
}

interface MonthlyCell {
  year: string;
  month: number;
  value: number;
}

function buildMonthlyExcessHeatmap(daily: DailyPoint[]): {
  years: string[];
  cells: MonthlyCell[];
} {
  const buckets = new Map<string, number>();
  const yearSet = new Set<string>();

  for (const pt of daily) {
    const [year, monthStr] = pt.trading_date.split("-");
    if (!year || !monthStr) continue;
    const month = Number(monthStr);
    yearSet.add(year);
    const key = `${year}-${month}`;
    buckets.set(key, (buckets.get(key) ?? 0) + pt.excess_return);
  }

  const years = Array.from(yearSet).sort();
  const cells: MonthlyCell[] = [];
  for (const [key, value] of buckets.entries()) {
    const [year, monthStr] = key.split("-");
    cells.push({ year, month: Number(monthStr), value });
  }
  return { years, cells };
}

function computeSplitMarkAreas(
  daily: DailyPoint[],
  palette: ReturnType<typeof useTheme>["palette"],
) {
  const ranges: Array<{
    split: "train" | "valid" | "test";
    start: string;
    end: string;
  }> = [];

  for (const pt of daily) {
    const last = ranges[ranges.length - 1];
    if (!last || last.split !== pt.split) {
      ranges.push({ split: pt.split, start: pt.trading_date, end: pt.trading_date });
    } else {
      last.end = pt.trading_date;
    }
  }

  const colorMap: Record<"train" | "valid" | "test", string> = {
    train: palette.trainArea,
    valid: palette.validArea,
    test: palette.testArea,
  };
  const labelMap: Record<"train" | "valid" | "test", string> = {
    train: "Train",
    valid: "Valid",
    test: "Test",
  };

  return ranges.map((r) => [
    {
      name: labelMap[r.split],
      xAxis: r.start,
      itemStyle: { color: colorMap[r.split] },
    },
    { xAxis: r.end },
  ]);
}

export function OverviewView({
  experiments,
  selectedExpId,
  onSelectExpId,
  refreshToken,
}: OverviewViewProps) {
  const { palette } = useTheme();
  const [overviews, setOverviews] = useState<Record<string, ExperimentOverviewResponse>>({});
  const [backtests, setBacktests] = useState<BacktestSummary[]>([]);
  const [coverage, setCoverage] = useState<ChapterCoverage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const hasNonMock = useMemo(
    () => experiments.some((exp) => !exp.is_mock),
    [experiments],
  );
  const [includeMockInTable, setIncludeMockInTable] = useState<boolean>(!hasNonMock);
  const [universeFilter, setUniverseFilter] = useState<string>("all");
  const [modeFilter, setModeFilter] = useState<string>("all");
  const [selectedBacktestKey, setSelectedBacktestKey] = useState<string>("");

  useEffect(() => {
    if (!hasNonMock) {
      setIncludeMockInTable(true);
    }
  }, [hasNonMock]);

  useEffect(() => {
    if (experiments.length === 0) {
      setOverviews({});
      return;
    }
    let cancelled = false;
    Promise.all(
      experiments.map(async (exp) => {
        try {
          const ov = await getExperimentOverview(exp.exp_id);
          return [exp.exp_id, ov] as const;
        } catch {
          return null;
        }
      }),
    ).then((entries) => {
      if (cancelled) return;
      const map: Record<string, ExperimentOverviewResponse> = {};
      for (const entry of entries) {
        if (entry) {
          map[entry[0]] = entry[1];
        }
      }
      setOverviews(map);
    });
    return () => {
      cancelled = true;
    };
  }, [experiments, refreshToken]);

  useEffect(() => {
    if (!selectedExpId) {
      setBacktests([]);
      setCoverage(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);

    Promise.all([getBacktests(selectedExpId), getRagCoverage(selectedExpId)])
      .then(([btList, cov]) => {
        if (cancelled) return;
        setBacktests(btList);
        setCoverage(cov);
        if (btList.length > 0) {
          const firstKey = `${btList[0].universe}:${btList[0].synthesis_mode}`;
          setSelectedBacktestKey((prev) =>
            btList.some((b) => `${b.universe}:${b.synthesis_mode}` === prev) ? prev : firstKey,
          );
        } else {
          setSelectedBacktestKey("");
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "加载实验数据失败");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedExpId, refreshToken]);

  const currentOverview = selectedExpId ? overviews[selectedExpId] : undefined;
  const activeBacktest = useMemo(
    () =>
      backtests.find((b) => `${b.universe}:${b.synthesis_mode}` === selectedBacktestKey) ??
      backtests[0] ??
      null,
    [backtests, selectedBacktestKey],
  );

  const ablationRows = useMemo(() => {
    const rows: Array<{
      expId: string;
      ablation: string;
      isMock: boolean;
      evaluated: number;
      budget: number;
      acceptedCount: number;
      acceptanceRate: number;
      meanAlpha158Corr: number | null;
      totalCost: number;
      universe: string;
      synthesisMode: SynthesisMode;
      trainRankIc: number | null;
      validRankIc: number | null;
      testRankIc: number | null;
      validSharpe: number | null;
      testSharpe: number | null;
      validArr: number | null;
      testArr: number | null;
      validMdd: number | null;
      validTurnover: number | null;
    }> = [];

    for (const exp of experiments) {
      if (exp.is_mock && !includeMockInTable) continue;
      const ov = overviews[exp.exp_id];
      if (!ov) continue;

      if (ov.backtest_highlights.length === 0) {
        if (universeFilter !== "all" || modeFilter !== "all") continue;
        rows.push({
          expId: exp.exp_id,
          ablation: exp.ablation_name,
          isMock: exp.is_mock,
          evaluated: exp.evaluated,
          budget: exp.budget,
          acceptedCount: ov.accepted_count,
          acceptanceRate: ov.acceptance_rate,
          meanAlpha158Corr: ov.novelty.mean_max_corr_alpha158,
          totalCost: ov.usage.total_estimated_cost_usd,
          universe: "—",
          synthesisMode: "equal_weight",
          trainRankIc: null,
          validRankIc: null,
          testRankIc: null,
          validSharpe: null,
          testSharpe: null,
          validArr: null,
          testArr: null,
          validMdd: null,
          validTurnover: null,
        });
        continue;
      }

      for (const h of ov.backtest_highlights) {
        if (universeFilter !== "all" && h.universe !== universeFilter) continue;
        if (modeFilter !== "all" && h.synthesis_mode !== modeFilter) continue;
        rows.push({
          expId: exp.exp_id,
          ablation: exp.ablation_name,
          isMock: exp.is_mock,
          evaluated: exp.evaluated,
          budget: exp.budget,
          acceptedCount: ov.accepted_count,
          acceptanceRate: ov.acceptance_rate,
          meanAlpha158Corr: ov.novelty.mean_max_corr_alpha158,
          totalCost: ov.usage.total_estimated_cost_usd,
          universe: h.universe,
          synthesisMode: h.synthesis_mode,
          trainRankIc: h.train_rank_ic,
          validRankIc: h.valid_rank_ic,
          testRankIc: h.test_rank_ic,
          validSharpe: h.valid_sharpe,
          testSharpe: h.test_sharpe,
          validArr: h.valid_annual_return,
          testArr: h.test_annual_return,
          validMdd: h.valid_max_drawdown,
          validTurnover: h.valid_daily_turnover,
        });
      }
    }
    return rows;
  }, [experiments, includeMockInTable, modeFilter, overviews, universeFilter]);

  const allUniverses = useMemo(() => {
    const set = new Set<string>();
    for (const ov of Object.values(overviews)) {
      for (const h of ov.backtest_highlights) {
        set.add(h.universe);
      }
    }
    return Array.from(set).sort();
  }, [overviews]);

  const navChartOption = useMemo<echarts.EChartsOption>(() => {
    const daily = activeBacktest?.daily ?? [];
    const dates = daily.map((d) => d.trading_date);
    const markAreas = computeSplitMarkAreas(daily, palette);

    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: {
        top: 0,
        textStyle: { color: palette.muted, fontSize: 11 },
      },
      grid: { left: 50, right: 20, top: 36, bottom: 28 },
      xAxis: {
        type: "category",
        data: dates,
        axisLine: { lineStyle: { color: palette.axisLine } },
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series: [
        {
          name: "策略净值 (NAV)",
          type: "line",
          smooth: 0.2,
          showSymbol: daily.length <= 20,
          data: daily.map((d) => Number(d.nav.toFixed(4))),
          lineStyle: { width: 2.5, color: palette.primary },
          itemStyle: { color: palette.primary },
          markArea: {
            silent: true,
            label: { color: palette.muted, fontSize: 11, position: "insideTop" },
            data: markAreas as never,
          },
        },
        {
          name: "基准净值 (Benchmark)",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          data: daily.map((d) => Number(d.benchmark_nav.toFixed(4))),
          lineStyle: { width: 1.8, type: "dashed", color: palette.muted },
          itemStyle: { color: palette.muted },
        },
      ],
    };
  }, [activeBacktest, palette]);

  const riskChartOption = useMemo<echarts.EChartsOption>(() => {
    const daily = activeBacktest?.daily ?? [];
    const dates = daily.map((d) => d.trading_date);

    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: {
        top: 0,
        textStyle: { color: palette.muted, fontSize: 11 },
      },
      grid: { left: 50, right: 48, top: 36, bottom: 28 },
      xAxis: {
        type: "category",
        data: dates,
        axisLine: { lineStyle: { color: palette.axisLine } },
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: [
        {
          type: "value",
          name: "回撤 %",
          nameTextStyle: { color: palette.muted, fontSize: 11 },
          axisLabel: { color: palette.muted, fontSize: 11, formatter: "{value}%" },
          splitLine: { lineStyle: { color: palette.splitLine } },
        },
        {
          type: "value",
          name: "换手 %",
          nameTextStyle: { color: palette.muted, fontSize: 11 },
          axisLabel: { color: palette.muted, fontSize: 11, formatter: "{value}%" },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "策略回撤",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          areaStyle: { opacity: 0.22, color: palette.negative },
          lineStyle: { width: 1.8, color: palette.negative },
          itemStyle: { color: palette.negative },
          data: daily.map((d) => Number((d.drawdown * 100).toFixed(3))),
        },
        {
          name: "日均换手",
          type: "bar",
          yAxisIndex: 1,
          barMaxWidth: 16,
          itemStyle: { color: palette.warning, opacity: 0.72, borderRadius: [3, 3, 0, 0] },
          data: daily.map((d) => Number((d.turnover * 100).toFixed(2))),
        },
      ],
    };
  }, [activeBacktest, palette]);

  const monthlyHeatmapOption = useMemo<echarts.EChartsOption>(() => {
    const daily = activeBacktest?.daily ?? [];
    const { years, cells } = buildMonthlyExcessHeatmap(daily);
    const months = Array.from({ length: 12 }, (_, idx) => `${idx + 1}月`);
    const maxAbs = Math.max(
      0.005,
      ...cells.map((c) => Math.abs(c.value)),
    );
    const data = cells.map((c) => [
      c.month - 1,
      years.indexOf(c.year),
      Number((c.value * 100).toFixed(2)),
    ]);

    return {
      tooltip: {
        position: "top",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
        formatter: (params: unknown) => {
          const item = params as { value: [number, number, number] };
          const [mIdx, yIdx, val] = item.value;
          return `${years[yIdx]}年 ${months[mIdx]}<br/>月度超额收益：<b>${val}%</b>`;
        },
      },
      grid: { left: 52, right: 20, top: 12, bottom: 48 },
      xAxis: {
        type: "category",
        data: months,
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitArea: { show: true },
      },
      yAxis: {
        type: "category",
        data: years,
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitArea: { show: true },
      },
      visualMap: {
        min: Number((-maxAbs * 100).toFixed(2)),
        max: Number((maxAbs * 100).toFixed(2)),
        orient: "horizontal",
        left: "center",
        bottom: 0,
        itemHeight: 110,
        itemWidth: 10,
        textStyle: { color: palette.muted, fontSize: 10 },
        inRange: {
          color: [palette.negative, palette.splitLine, palette.positive],
        },
      },
      series: [
        {
          type: "heatmap",
          data,
          label: {
            show: true,
            fontSize: 10,
            color: palette.text,
            formatter: (params: unknown) => {
              const item = params as { value: [number, number, number] };
              return `${item.value[2]}%`;
            },
          },
        },
      ],
    };
  }, [activeBacktest, palette]);

  const derivationChartOption = useMemo<echarts.EChartsOption>(() => {
    const keys: DerivationType[] = [
      "proxy_adaptation",
      "cross_synthesis",
      "structural_twist",
      "first_principles",
      "replication",
    ];
    const labels = keys.map((k) => DERIVATION_LABELS[k]);
    const totalCounts = keys.map((k) => currentOverview?.derivation_type_counts[k] ?? 0);
    const acceptedCounts = keys.map((k) => currentOverview?.derivation_accepted_counts[k] ?? 0);

    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 11 } },
      grid: { left: 38, right: 16, top: 34, bottom: 28 },
      xAxis: {
        type: "category",
        data: labels,
        axisLine: { lineStyle: { color: palette.axisLine } },
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        minInterval: 1,
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series: [
        {
          name: "候选节点数",
          type: "bar",
          barMaxWidth: 24,
          itemStyle: { color: palette.primary, borderRadius: [4, 4, 0, 0] },
          data: totalCounts,
        },
        {
          name: "入池数 (ACCEPTED)",
          type: "bar",
          barMaxWidth: 24,
          itemStyle: { color: palette.positive, borderRadius: [4, 4, 0, 0] },
          data: acceptedCounts,
        },
      ],
    };
  }, [currentOverview, palette]);

  const coverageChartOption = useMemo<echarts.EChartsOption>(() => {
    const entries = coverage?.entries ?? [];
    const labels = entries.map((e) => `${e.book} · ${e.chapter}`);
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 11 } },
      grid: { left: 168, right: 24, top: 32, bottom: 24 },
      xAxis: {
        type: "value",
        minInterval: 1,
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      yAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: palette.muted, fontSize: 11, width: 156, overflow: "truncate" },
      },
      series: [
        {
          name: "已探索次数",
          type: "bar",
          barMaxWidth: 16,
          itemStyle: { color: palette.secondary, borderRadius: [0, 4, 4, 0] },
          data: entries.map((e) => e.explored_count),
        },
        {
          name: "入池数",
          type: "bar",
          barMaxWidth: 16,
          itemStyle: { color: palette.positive, borderRadius: [0, 4, 4, 0] },
          data: entries.map((e) => e.accepted_count),
        },
      ],
    };
  }, [coverage, palette]);

  if (experiments.length === 0) {
    return (
      <div className="card-panel p-10 text-center">
        <Layers className="mx-auto mb-3 h-10 w-10" style={{ color: "var(--text-muted)" }} />
        <h2 className="text-base font-semibold">未发现实验目录</h2>
        <p className="mx-auto mt-2 max-w-xl text-sm" style={{ color: "var(--text-muted)" }}>
          后端正在监听 <code className="font-mono">BOOKALPHA_RUNS_DIR</code>（默认{" "}
          <code className="font-mono">runs/</code>）。运行{" "}
          <code className="font-mono">python -m bookalpha.testing.demo --exp-id demo</code>{" "}
          生成离线示例，或在启动后端时设置{" "}
          <code className="font-mono">BOOKALPHA_RUNS_DIR=tests/fixtures/runs</code> 预览官方合成样例。
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {currentOverview?.manifest.is_mock && (
        <div
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3 text-xs"
          style={{
            background: "var(--warning-soft)",
            borderColor: "color-mix(in srgb, var(--warning) 40%, transparent)",
            color: "var(--warning)",
          }}
        >
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>
              当前正在查看<strong>合成示例实验（is_mock=true）</strong>：数据仅用于看板联调与流程演示，正式实证统计与论文主表必须排除{" "}
              <code className="font-mono">is_mock=true</code> 记录。
            </span>
          </div>
          <MockBadge />
        </div>
      )}

      {error && (
        <div
          className="rounded-xl border px-4 py-3 text-xs"
          style={{
            background: "var(--negative-soft)",
            borderColor: "var(--negative)",
            color: "var(--negative)",
          }}
        >
          {error}
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="card-panel p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              评估预算进度
            </span>
            <Layers className="h-4 w-4" style={{ color: "var(--accent)" }} />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono">
              {currentOverview?.manifest.evaluated ?? 0} / {currentOverview?.manifest.budget ?? 0}
            </span>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              ({currentOverview?.manifest.ablation_name ?? "—"})
            </span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full" style={{ background: "var(--bg-subtle)" }}>
            <div
              className="h-full rounded-full transition-all"
              style={{
                background: "var(--accent)",
                width: `${
                  currentOverview && currentOverview.manifest.budget > 0
                    ? Math.min(
                        100,
                        (currentOverview.manifest.evaluated / currentOverview.manifest.budget) * 100,
                      )
                    : 0
                }%`,
              }}
            />
          </div>
          <p className="mt-1.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
            总生成节点 {currentOverview?.total_nodes ?? 0} · 事件流 {currentOverview?.event_count ?? 0} 条
          </p>
        </div>

        <div className="card-panel p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              入池因子与入池率
            </span>
            <ShieldCheck className="h-4 w-4" style={{ color: "var(--positive)" }} />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono">
              {currentOverview?.accepted_count ?? 0}
            </span>
            <span
              className="rounded px-1.5 py-0.5 text-xs font-semibold font-mono"
              style={{ background: "var(--positive-soft)", color: "var(--positive)" }}
            >
              {fmtPct(currentOverview?.acceptance_rate ?? 0, 1)}
            </span>
          </div>
          <p className="mt-3 text-[11px]" style={{ color: "var(--text-muted)" }}>
            沙箱失败 {currentOverview?.status_counts.SANDBOX_FAILED ?? 0} · 回滚{" "}
            {currentOverview?.status_counts.REVERTED ?? 0} · 淘汰{" "}
            {currentOverview?.status_counts.ABANDONED ?? 0}
          </p>
        </div>

        <div className="card-panel p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              原创度 (max_corr_alpha158)
            </span>
            <Sparkles className="h-4 w-4" style={{ color: "var(--purple)" }} />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono">
              {fmtNum(currentOverview?.novelty.mean_max_corr_alpha158, 3)}
            </span>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              中位数 {fmtNum(currentOverview?.novelty.median_max_corr_alpha158, 3)}
            </span>
          </div>
          <p className="mt-3 text-[11px]" style={{ color: "var(--text-muted)" }}>
            越低代表相对 Alpha158 公开因子库越具独立增量（已统计{" "}
            {currentOverview?.novelty.count_with_alpha158_corr ?? 0} 个节点）
          </p>
        </div>

        <div className="card-panel p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              API Token 与估算成本
            </span>
            <Coins className="h-4 w-4" style={{ color: "var(--warning)" }} />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono">
              {fmtUsd(currentOverview?.usage.total_estimated_cost_usd ?? 0)}
            </span>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              {fmtInt(currentOverview?.usage.total_requests ?? 0)} 次请求
            </span>
          </div>
          <p className="mt-3 text-[11px]" style={{ color: "var(--text-muted)" }}>
            Input {fmtInt(currentOverview?.usage.total_input_tokens ?? 0)} · Output{" "}
            {fmtInt(currentOverview?.usage.total_output_tokens ?? 0)} tokens
          </p>
        </div>
      </div>

      {/* Ablation & Cross-Universe Comparison Table */}
      <section className="card-panel overflow-hidden">
        <div
          className="flex flex-wrap items-center justify-between gap-3 border-b px-5 py-3.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div>
            <h2 className="text-sm font-semibold">消融矩阵与跨池回测对比</h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              支持按股票池（CSI300 / CSI500）与三口径合成方式横向对比 Train / Valid / Test 表现
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={universeFilter}
              onChange={(e) => setUniverseFilter(e.target.value)}
              className="rounded-lg border px-2.5 py-1.5 outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <option value="all">全部股票池</option>
              {allUniverses.map((u) => (
                <option key={u} value={u}>
                  {u.toUpperCase()}
                </option>
              ))}
            </select>

            <select
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value)}
              className="rounded-lg border px-2.5 py-1.5 outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <option value="all">全部合成口径</option>
              {(Object.keys(SYNTHESIS_MODE_LABELS) as SynthesisMode[]).map((mode) => (
                <option key={mode} value={mode}>
                  {SYNTHESIS_MODE_LABELS[mode]}
                </option>
              ))}
            </select>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1.5"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <input
                type="checkbox"
                checked={includeMockInTable}
                onChange={(e) => setIncludeMockInTable(e.target.checked)}
              />
              <span>包含 Mock 示例</span>
            </label>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr
                className="border-b"
                style={{
                  borderColor: "var(--border-subtle)",
                  background: "var(--bg-elevated)",
                  color: "var(--text-muted)",
                }}
              >
                <th className="px-4 py-2.5 font-medium">实验 / 消融组</th>
                <th className="px-3 py-2.5 font-medium">股票池</th>
                <th className="px-3 py-2.5 font-medium">合成口径</th>
                <th className="px-3 py-2.5 text-right font-medium">入池率</th>
                <th className="px-3 py-2.5 text-right font-medium">Train RankIC</th>
                <th className="px-3 py-2.5 text-right font-medium">Valid RankIC</th>
                <th className="px-3 py-2.5 text-right font-medium">Test RankIC</th>
                <th className="px-3 py-2.5 text-right font-medium">Valid Sharpe</th>
                <th className="px-3 py-2.5 text-right font-medium">Valid MDD</th>
                <th className="px-3 py-2.5 text-right font-medium">日均换手</th>
                <th className="px-3 py-2.5 text-right font-medium">α158 相关性</th>
              </tr>
            </thead>
            <tbody>
              {ablationRows.length === 0 ? (
                <tr>
                  <td
                    colSpan={11}
                    className="px-4 py-6 text-center"
                    style={{ color: "var(--text-muted)" }}
                  >
                    当前筛选条件下暂无对比记录（可勾选“包含 Mock 示例”预览合成样例）。
                  </td>
                </tr>
              ) : (
                ablationRows.map((row) => {
                  const isSelected = row.expId === selectedExpId;
                  return (
                    <tr
                      key={`${row.expId}-${row.universe}-${row.synthesisMode}`}
                      onClick={() => onSelectExpId(row.expId)}
                      className="cursor-pointer border-b transition-colors"
                      style={{
                        borderColor: "var(--border-subtle)",
                        background: isSelected ? "var(--accent-soft)" : "transparent",
                      }}
                    >
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-1.5 font-medium">
                          <span>{row.expId}</span>
                          <span
                            className="rounded px-1.5 py-0.5 text-[10px] font-mono"
                            style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
                          >
                            {row.ablation}
                          </span>
                          {row.isMock && <MockBadge />}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 font-mono uppercase">{row.universe}</td>
                      <td className="px-3 py-2.5">{SYNTHESIS_MODE_LABELS[row.synthesisMode]}</td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        {row.acceptedCount}/{row.evaluated} ({fmtPct(row.acceptanceRate, 0)})
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">{fmtNum(row.trainRankIc, 4)}</td>
                      <td
                        className="px-3 py-2.5 text-right font-mono font-semibold"
                        style={{ color: "var(--accent-text)" }}
                      >
                        {fmtNum(row.validRankIc, 4)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        {row.testRankIc !== null ? (
                          fmtNum(row.testRankIc, 4)
                        ) : (
                          <span style={{ color: "var(--text-muted)" }}>封存未评</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">{fmtNum(row.validSharpe, 2)}</td>
                      <td className="px-3 py-2.5 text-right font-mono" style={{ color: "var(--negative)" }}>
                        {fmtPct(row.validMdd, 2)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono">{fmtPct(row.validTurnover, 1)}</td>
                      <td className="px-3 py-2.5 text-right font-mono">
                        {fmtNum(row.meanAlpha158Corr, 3)}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Backtest Curves + Monthly Heatmap */}
      <section className="card-panel p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold">
              三段净值、回撤与月度超额收益 — <span className="font-mono">{selectedExpId}</span>
            </h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              阴影区间标注 Train / Valid / Test 物理切分；若 Test 尚未解封，仅展示 Train + Valid
            </p>
          </div>
          {backtests.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {backtests.map((bt) => {
                const key = `${bt.universe}:${bt.synthesis_mode}`;
                const active = key === `${activeBacktest?.universe}:${activeBacktest?.synthesis_mode}`;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSelectedBacktestKey(key)}
                    className="rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors"
                    style={{
                      background: active ? "var(--accent-soft)" : "var(--bg-elevated)",
                      borderColor: active ? "var(--accent)" : "var(--border-subtle)",
                      color: active ? "var(--accent-text)" : "var(--text-secondary)",
                    }}
                  >
                    {bt.universe.toUpperCase()} · {SYNTHESIS_MODE_LABELS[bt.synthesis_mode]}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {loading ? (
          <div className="py-12 text-center text-xs" style={{ color: "var(--text-muted)" }}>
            正在加载回测序列…
          </div>
        ) : !activeBacktest || activeBacktest.daily.length === 0 ? (
          <div className="py-12 text-center text-xs" style={{ color: "var(--text-muted)" }}>
            该实验尚未生成日度回测曲线（backtest/*.json）。
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div>
                <h3 className="mb-1 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                  策略净值 vs 基准净值
                </h3>
                <EChart option={navChartOption} height={260} />
              </div>
              <div>
                <h3 className="mb-1 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                  动态回撤与日均换手率
                </h3>
                <EChart option={riskChartOption} height={260} />
              </div>
            </div>

            <div
              className="grid grid-cols-1 gap-4 border-t pt-4 lg:grid-cols-3"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="lg:col-span-2">
                <h3 className="mb-1 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
                  月度超额收益热力图
                </h3>
                <EChart option={monthlyHeatmapOption} height={210} />
              </div>
              <div
                className="rounded-xl border p-4 text-xs"
                style={{ background: "var(--bg-elevated)", borderColor: "var(--border-subtle)" }}
              >
                <h3 className="font-semibold">当前口径分段指标摘要</h3>
                <div className="mt-3 space-y-2 font-mono">
                  {(["train", "valid", "test"] as const).map((split) => {
                    const metrics = activeBacktest[split];
                    return (
                      <div
                        key={split}
                        className="rounded-lg border p-2.5"
                        style={{
                          background: "var(--bg-surface)",
                          borderColor: "var(--border-subtle)",
                        }}
                      >
                        <div className="mb-1 flex items-center justify-between font-sans">
                          <span className="font-semibold uppercase">{split}</span>
                          {!metrics && (
                            <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                              未评估
                            </span>
                          )}
                        </div>
                        {metrics && (
                          <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                            <span>RankIC: {fmtNum(metrics.rank_ic, 4)}</span>
                            <span>Sharpe: {fmtNum(metrics.sharpe, 2)}</span>
                            <span>ARR: {fmtPct(metrics.annual_return, 2)}</span>
                            <span>MDD: {fmtPct(metrics.max_drawdown, 2)}</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                  {activeBacktest.robustness && (
                    <div className="pt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
                      BH-FDR 显著占比：{fmtPct(activeBacktest.robustness.bh_fdr_significant_ratio)} ·
                      DSR：{fmtNum(activeBacktest.robustness.deflated_sharpe_ratio, 3)}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Originality, RAG Coverage, Critic Rejects & Token Usage */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="card-panel p-5">
          <h2 className="text-sm font-semibold">探索来源分布（derivation_type 原创度结构）</h2>
          <p className="mb-3 text-xs" style={{ color: "var(--text-muted)" }}>
            检验双库 RAG 是在“启发代理迁移/跨章杂交/原创”，而非退化为公开公式复现
          </p>
          <EChart option={derivationChartOption} height={240} />

          <div
            className="mt-4 border-t pt-3 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="mb-2 font-medium" style={{ color: "var(--text-secondary)" }}>
              Critic 蓝军驳回分类（reject_reason_category）
            </div>
            {currentOverview && Object.keys(currentOverview.reject_reason_counts).length > 0 ? (
              <div className="flex flex-wrap gap-2">
                {Object.entries(currentOverview.reject_reason_counts).map(([cat, count]) => (
                  <span
                    key={cat}
                    className="rounded-md px-2 py-1 font-mono text-[11px]"
                    style={{ background: "var(--negative-soft)", color: "var(--negative)" }}
                  >
                    {REJECT_REASON_LABELS[cat as RejectReasonCategory] ?? cat}: {count}
                  </span>
                ))}
              </div>
            ) : (
              <span style={{ color: "var(--text-muted)" }}>本实验暂无蓝军驳回记录。</span>
            )}
          </div>
        </section>

        <section className="card-panel p-5">
          <h2 className="text-sm font-semibold">书籍章节覆盖度与角色 Token 消耗</h2>
          <p className="mb-3 text-xs" style={{ color: "var(--text-muted)" }}>
            软性章节覆盖度仅作去扎堆提示；下方如实统计各角色 API 请求与费用
          </p>

          {coverage && coverage.entries.length > 0 ? (
            <EChart option={coverageChartOption} height={190} />
          ) : (
            <div className="py-10 text-center text-xs" style={{ color: "var(--text-muted)" }}>
              暂无章节覆盖度记录。
            </div>
          )}

          <div
            className="mt-4 border-t pt-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="mb-2 text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
              按角色 API 用量明细（usage.json）
            </div>
            {currentOverview && Object.keys(currentOverview.usage.roles).length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[11px] font-mono">
                  <thead>
                    <tr style={{ color: "var(--text-muted)" }}>
                      <th className="py-1">角色</th>
                      <th className="py-1">模型</th>
                      <th className="py-1 text-right">请求/重试</th>
                      <th className="py-1 text-right">Tokens (In/Out)</th>
                      <th className="py-1 text-right">费用</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.values(currentOverview.usage.roles).map((r) => (
                      <tr
                        key={r.role}
                        className="border-t"
                        style={{ borderColor: "var(--border-subtle)" }}
                      >
                        <td className="py-1.5 font-sans font-medium">{r.role}</td>
                        <td className="py-1.5">{r.model}</td>
                        <td className="py-1.5 text-right">
                          {r.requests}/{r.retries}
                        </td>
                        <td className="py-1.5 text-right">
                          {fmtInt(r.input_tokens)} / {fmtInt(r.output_tokens)}
                        </td>
                        <td className="py-1.5 text-right">{fmtUsd(r.estimated_cost_usd)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                离线合成示例无模型调用记录（total_requests = 0）。
              </p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
