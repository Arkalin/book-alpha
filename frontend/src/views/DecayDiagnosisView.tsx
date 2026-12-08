import type * as echarts from "echarts";
import { ArrowRightLeft, CheckCircle2, FlipHorizontal2, XCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { getEvolutionTree } from "../api/client";
import { EChart } from "../components/EChart";
import { NodeStatusBadge, SymptomBadge } from "../components/StatusBadge";
import { useTheme } from "../theme/ThemeContext";
import type {
  DecaySymptom,
  DiagnosisReport,
  EvolutionNode,
  SplitDiagnosisMetrics,
} from "../types/api";
import { fmtNum, fmtPct } from "../utils/format";

interface DecayDiagnosisViewProps {
  expId: string;
  initialPrimaryId?: string | null;
  initialCompareId?: string | null;
  refreshToken: number;
}

function getSplit(diag: DiagnosisReport, split: "valid" | "train"): SplitDiagnosisMetrics {
  return split === "valid" ? diag.valid : diag.train;
}

export function DecayDiagnosisView({
  expId,
  initialPrimaryId,
  initialCompareId,
  refreshToken,
}: DecayDiagnosisViewProps) {
  const { palette } = useTheme();
  const [nodes, setNodes] = useState<EvolutionNode[]>([]);
  const [primaryId, setPrimaryId] = useState<string>("");
  const [compareId, setCompareId] = useState<string>("");
  const [split, setSplit] = useState<"valid" | "train">("valid");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!expId) {
      setNodes([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);

    getEvolutionTree(expId)
      .then((res) => {
        if (cancelled) return;
        const diagnosed = res.nodes.filter((n) => n.diagnosis !== null);
        setNodes(diagnosed);
        if (diagnosed.length === 0) {
          setPrimaryId("");
          setCompareId("");
          return;
        }
        const preferredA =
          initialPrimaryId && diagnosed.some((n) => n.node_id === initialPrimaryId)
            ? initialPrimaryId
            : diagnosed[diagnosed.length - 1].node_id;
        setPrimaryId(preferredA);

        const nodeA = diagnosed.find((n) => n.node_id === preferredA);
        const autoCompare =
          initialCompareId && diagnosed.some((n) => n.node_id === initialCompareId)
            ? initialCompareId
            : nodeA?.base_node_id && diagnosed.some((n) => n.node_id === nodeA.base_node_id)
              ? nodeA.base_node_id
              : nodeA?.parent_id && diagnosed.some((n) => n.node_id === nodeA.parent_id)
                ? nodeA.parent_id
                : "";
        setCompareId(autoCompare === preferredA ? "" : autoCompare);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "加载诊断数据失败");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [expId, initialPrimaryId, initialCompareId, refreshToken]);

  const nodeA = useMemo(
    () => nodes.find((n) => n.node_id === primaryId) ?? null,
    [nodes, primaryId],
  );
  const nodeB = useMemo(
    () => (compareId ? nodes.find((n) => n.node_id === compareId) ?? null : null),
    [nodes, compareId],
  );

  const diagA = nodeA?.diagnosis ?? null;
  const diagB = nodeB?.diagnosis ?? null;
  const splitA = diagA ? getSplit(diagA, split) : null;
  const splitB = diagB ? getSplit(diagB, split) : null;

  const symptomComparison = useMemo(() => {
    if (!diagA) return [];
    if (!diagB) {
      return diagA.decay_symptoms.map((s) => ({
        symptom: s,
        state: undefined as "resolved" | "added" | "persisted" | undefined,
      }));
    }
    const setA = new Set<DecaySymptom>(diagA.decay_symptoms);
    const setB = new Set<DecaySymptom>(diagB.decay_symptoms);
    const all = Array.from(new Set<DecaySymptom>([...diagB.decay_symptoms, ...diagA.decay_symptoms]));
    return all.map((s) => ({
      symptom: s,
      state:
        setB.has(s) && !setA.has(s)
          ? ("resolved" as const)
          : !setB.has(s) && setA.has(s)
            ? ("added" as const)
            : ("persisted" as const),
    }));
  }, [diagA, diagB]);

  // Fitness breakdown chart
  const fitnessOption = useMemo<echarts.EChartsOption>(() => {
    if (!diagA) return {};
    const labels = [
      "Valid RankICIR",
      "残差加分",
      "衰减惩罚(-)",
      "换手惩罚(-)",
      "复杂度惩罚(-)",
      "相关性惩罚(-)",
      "复合适应度",
    ];
    const toValues = (d: DiagnosisReport) => [
      Number(d.fitness.valid_rank_icir.toFixed(4)),
      Number(d.fitness.resid_icir_bonus.toFixed(4)),
      Number((-d.fitness.decay_penalty).toFixed(4)),
      Number((-d.fitness.turnover_penalty).toFixed(4)),
      Number((-d.fitness.complexity_penalty).toFixed(4)),
      Number((-d.fitness.correlation_penalty).toFixed(4)),
      Number(d.fitness.total_score.toFixed(4)),
    ];
    const series: echarts.SeriesOption[] = [
      {
        name: `主版本 (${nodeA?.node_id})`,
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.primary, borderRadius: [4, 4, 0, 0] },
        data: toValues(diagA),
      },
    ];
    if (diagB && nodeB) {
      series.push({
        name: `对比基准 (${nodeB.node_id})`,
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.78 },
        data: toValues(diagB),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 11 } },
      grid: { left: 48, right: 16, top: 32, bottom: 32 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: palette.muted, fontSize: 10 },
        axisLine: { lineStyle: { color: palette.axisLine } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [diagA, diagB, nodeA, nodeB, palette]);

  // Dim 1: Temporal annual IC / RankIC
  const temporalOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const years = Array.from(
      new Set([
        ...Object.keys(splitA.temporal.annual_rank_ic),
        ...(splitB ? Object.keys(splitB.temporal.annual_rank_ic) : []),
      ]),
    ).sort();
    const series: echarts.SeriesOption[] = [
      {
        name: `${nodeA?.node_id} RankIC`,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.primary, borderRadius: [4, 4, 0, 0] },
        data: years.map((y) => splitA.temporal.annual_rank_ic[y] ?? null),
      },
      {
        name: `${nodeA?.node_id} IC`,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.secondary, borderRadius: [4, 4, 0, 0], opacity: 0.75 },
        data: years.map((y) => splitA.temporal.annual_ic[y] ?? null),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: `${nodeB.node_id} RankIC`,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.78 },
        data: years.map((y) => splitB.temporal.annual_rank_ic[y] ?? null),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 46, right: 16, top: 32, bottom: 26 },
      xAxis: {
        type: "category",
        data: years,
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  // Dim 2: Horizon T+1..20 RankIC & ICIR
  const horizonOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const horizons = Array.from(
      new Set([
        ...Object.keys(splitA.horizon.horizon_rank_ic),
        ...(splitB ? Object.keys(splitB.horizon.horizon_rank_ic) : []),
      ]),
    ).sort((a, b) => Number(a) - Number(b));

    const series: echarts.SeriesOption[] = [
      {
        name: `${nodeA?.node_id} RankIC`,
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.primary, borderRadius: [4, 4, 0, 0] },
        data: horizons.map((h) => splitA.horizon.horizon_rank_ic[h] ?? null),
      },
      {
        name: `${nodeA?.node_id} RankICIR`,
        type: "line",
        yAxisIndex: 1,
        smooth: 0.2,
        itemStyle: { color: palette.positive },
        lineStyle: { color: palette.positive, width: 2 },
        data: horizons.map((h) => splitA.horizon.horizon_rank_icir[h] ?? null),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: `${nodeB.node_id} RankIC`,
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.72 },
        data: horizons.map((h) => splitB.horizon.horizon_rank_ic[h] ?? null),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 46, right: 42, top: 32, bottom: 26 },
      xAxis: {
        type: "category",
        data: horizons.map((h) => `T+${h}`),
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: [
        {
          type: "value",
          name: "RankIC",
          nameTextStyle: { color: palette.muted, fontSize: 10 },
          axisLabel: { color: palette.muted, fontSize: 10 },
          splitLine: { lineStyle: { color: palette.splitLine } },
        },
        {
          type: "value",
          name: "ICIR",
          nameTextStyle: { color: palette.muted, fontSize: 10 },
          axisLabel: { color: palette.muted, fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  // Dim 3: Regime conditional IC heatmap / grouped bar
  const regimeOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const pairs: Array<{ label: string; valueA: number | null; valueB: number | null }> = [];
    const addGroup = (
      prefix: string,
      mapA: Record<string, number>,
      mapB?: Record<string, number>,
    ) => {
      const keys = Array.from(new Set([...Object.keys(mapA), ...(mapB ? Object.keys(mapB) : [])]));
      for (const k of keys) {
        pairs.push({
          label: `${prefix}:${k}`,
          valueA: mapA[k] ?? null,
          valueB: mapB?.[k] ?? null,
        });
      }
    };
    addGroup("趋势", splitA.regime.trend_rank_ic, splitB?.regime.trend_rank_ic);
    addGroup("波动", splitA.regime.volatility_rank_ic, splitB?.regime.volatility_rank_ic);
    addGroup("量能", splitA.regime.volume_rank_ic, splitB?.regime.volume_rank_ic);

    const series: echarts.SeriesOption[] = [
      {
        name: `${nodeA?.node_id} 条件 RankIC`,
        type: "bar",
        barMaxWidth: 20,
        itemStyle: { color: palette.primary, borderRadius: [4, 4, 0, 0] },
        data: pairs.map((p) => p.valueA),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: `${nodeB.node_id} 条件 RankIC`,
        type: "bar",
        barMaxWidth: 20,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.78 },
        data: pairs.map((p) => p.valueB),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 46, right: 16, top: 32, bottom: 38 },
      xAxis: {
        type: "category",
        data: pairs.map((p) => p.label),
        axisLabel: { color: palette.muted, fontSize: 10, rotate: 18 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  // Dim 4: Style attribution Raw vs Resid + exposures
  const styleOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const labels = ["原始 RankIC", "残差 RankIC", "原始 ICIR", "残差 ICIR"];
    const toVals = (s: SplitDiagnosisMetrics) => [
      s.style.raw_rank_ic,
      s.style.resid_rank_ic,
      s.style.raw_rank_icir,
      s.style.resid_rank_icir,
    ];
    const series: echarts.SeriesOption[] = [
      {
        name: nodeA?.node_id ?? "A",
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.positive, borderRadius: [4, 4, 0, 0] },
        data: toVals(splitA),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: nodeB.node_id,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.75 },
        data: toVals(splitB),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 46, right: 16, top: 32, bottom: 26 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: palette.muted, fontSize: 10 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  // Dim 5: Turnover & Cost Erosion
  const turnoverOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const labels = ["毛年化 %", "净年化 %", "毛 Sharpe", "净 Sharpe", "Sharpe 侵蚀"];
    const toVals = (s: SplitDiagnosisMetrics) => [
      s.turnover_cost.gross_annual_return !== null
        ? Number((s.turnover_cost.gross_annual_return * 100).toFixed(2))
        : null,
      s.turnover_cost.net_annual_return !== null
        ? Number((s.turnover_cost.net_annual_return * 100).toFixed(2))
        : null,
      s.turnover_cost.gross_sharpe,
      s.turnover_cost.net_sharpe,
      s.turnover_cost.sharpe_erosion,
    ];
    const series: echarts.SeriesOption[] = [
      {
        name: nodeA?.node_id ?? "A",
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.warning, borderRadius: [4, 4, 0, 0] },
        data: toVals(splitA),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: nodeB.node_id,
        type: "bar",
        barMaxWidth: 22,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.75 },
        data: toVals(splitB),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 46, right: 16, top: 32, bottom: 26 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: palette.muted, fontSize: 10 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  // Dim 6: Distribution & Quantile Returns
  const distributionOption = useMemo<echarts.EChartsOption>(() => {
    if (!splitA) return {};
    const quantiles = Array.from(
      new Set([
        ...Object.keys(splitA.distribution.quantile_returns),
        ...(splitB ? Object.keys(splitB.distribution.quantile_returns) : []),
      ]),
    );
    const series: echarts.SeriesOption[] = [
      {
        name: `${nodeA?.node_id} 分组超额 %`,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: {
          borderRadius: [4, 4, 0, 0],
          color: (params: unknown) => {
            const val = (params as { value: number }).value;
            return val >= 0 ? palette.positive : palette.negative;
          },
        },
        data: quantiles.map((q) => {
          const val = splitA.distribution.quantile_returns[q];
          return val !== undefined ? Number((val * 100).toFixed(2)) : null;
        }),
      },
    ];
    if (splitB && nodeB) {
      series.push({
        name: `${nodeB.node_id} 分组超额 %`,
        type: "bar",
        barMaxWidth: 24,
        itemStyle: { color: palette.purple, borderRadius: [4, 4, 0, 0], opacity: 0.72 },
        data: quantiles.map((q) => {
          const val = splitB.distribution.quantile_returns[q];
          return val !== undefined ? Number((val * 100).toFixed(2)) : null;
        }),
      });
    }
    return {
      tooltip: {
        trigger: "axis",
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        textStyle: { color: palette.text, fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: palette.muted, fontSize: 10 } },
      grid: { left: 48, right: 16, top: 32, bottom: 26 },
      xAxis: {
        type: "category",
        data: quantiles,
        axisLabel: { color: palette.muted, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: palette.muted, fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: palette.splitLine } },
      },
      series,
    };
  }, [splitA, splitB, nodeA, nodeB, palette]);

  if (!expId) {
    return (
      <div className="card-panel p-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
        请先在顶部选择一个实验。
      </div>
    );
  }

  if (loading) {
    return (
      <div className="card-panel p-10 text-center text-xs" style={{ color: "var(--text-muted)" }}>
        正在加载 6 维衰减诊断画像…
      </div>
    );
  }

  if (error) {
    return (
      <div
        className="rounded-xl border p-4 text-xs"
        style={{ background: "var(--negative-soft)", color: "var(--negative)" }}
      >
        {error}
      </div>
    );
  }

  if (nodes.length === 0 || !diagA || !splitA || !nodeA) {
    return (
      <div className="card-panel p-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
        当前实验尚无通过沙箱校验并生成 6 维诊断报告的节点。
      </div>
    );
  }

  const gateItems: Array<{ label: string; key: keyof DiagnosisReport["gate"] }> = [
    { label: "Train/Valid 方向一致", key: "sign_consistent" },
    { label: "|Valid RankIC| ≥ 门控", key: "rank_ic_passed" },
    { label: "|Valid RankICIR| ≥ 门控", key: "rank_icir_passed" },
    { label: "中性化残差 RankIC ≥ 门控", key: "resid_rank_ic_passed" },
    { label: "多头端超额为正", key: "long_excess_positive" },
    { label: "池内低冗余 (corr < 0.7)", key: "redundancy_passed" },
    { label: "沙箱防未来函数通过", key: "sandbox_passed" },
  ];

  return (
    <div className="space-y-5">
      {/* Node A / Node B Dual Comparison Controls */}
      <div className="card-panel flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="font-semibold" style={{ color: "var(--accent-text)" }}>
              主版本 A
            </span>
            <select
              value={primaryId}
              onChange={(e) => setPrimaryId(e.target.value)}
              className="rounded-lg border px-2.5 py-1.5 font-mono outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              {nodes.map((n) => (
                <option key={n.node_id} value={n.node_id}>
                  {n.node_id} (iter {n.iteration} · {n.status})
                </option>
              ))}
            </select>
            <NodeStatusBadge status={nodeA.status} compact />
          </div>

          <ArrowRightLeft className="h-4 w-4" style={{ color: "var(--text-muted)" }} />

          <div className="flex items-center gap-1.5">
            <span className="font-semibold" style={{ color: "var(--purple)" }}>
              对比版本 B
            </span>
            <select
              value={compareId}
              onChange={(e) => setCompareId(e.target.value)}
              className="rounded-lg border px-2.5 py-1.5 font-mono outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <option value="">不对比（单版本视图）</option>
              {nodes
                .filter((n) => n.node_id !== primaryId)
                .map((n) => (
                  <option key={n.node_id} value={n.node_id}>
                    {n.node_id} (iter {n.iteration} · {n.status})
                  </option>
                ))}
            </select>
            {nodeB && <NodeStatusBadge status={nodeB.status} compact />}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {diagA.sign_flipped && (
            <span
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium"
              style={{ background: "var(--warning-soft)", color: "var(--warning)" }}
              title="Train 与 Valid 均为显著负 RankIC，按规则统一翻转信号方向"
            >
              <FlipHorizontal2 className="h-3.5 w-3.5" />
              信号已统一翻号 (sign={diagA.signal_sign})
            </span>
          )}
          <div className="flex rounded-lg p-0.5" style={{ background: "var(--bg-subtle)" }}>
            {(["valid", "train"] as const).map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSplit(s)}
                className="rounded-md px-2.5 py-1 text-xs font-medium uppercase transition-colors"
                style={{
                  background: split === s ? "var(--bg-surface)" : "transparent",
                  color: split === s ? "var(--accent-text)" : "var(--text-muted)",
                }}
              >
                {s}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Top Row: Symptoms + Gate Checklist + Fitness Breakdown */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="card-panel p-4 lg:col-span-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">触发症状与入池门控</h2>
            <span
              className="rounded-full px-2.5 py-0.5 text-xs font-semibold"
              style={{
                background: diagA.gate.passed ? "var(--positive-soft)" : "var(--negative-soft)",
                color: diagA.gate.passed ? "var(--positive)" : "var(--negative)",
              }}
            >
              Gate: {diagA.gate.passed ? "PASS" : "REJECT"}
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {symptomComparison.length === 0 ? (
              <span className="text-xs" style={{ color: "var(--positive)" }}>
                无触发衰减症状
              </span>
            ) : (
              symptomComparison.map((item) => (
                <SymptomBadge key={item.symptom} symptom={item.symptom} diffState={item.state} />
              ))
            )}
          </div>

          <div className="space-y-1.5 border-t pt-3 text-xs" style={{ borderColor: "var(--border-subtle)" }}>
            {gateItems.map((item) => {
              const passA = Boolean(diagA.gate[item.key]);
              const passB = diagB ? Boolean(diagB.gate[item.key]) : null;
              return (
                <div key={item.key} className="flex items-center justify-between">
                  <span style={{ color: "var(--text-secondary)" }}>{item.label}</span>
                  <div className="flex items-center gap-2 font-mono text-[11px]">
                    <span
                      className="inline-flex items-center gap-0.5"
                      style={{ color: passA ? "var(--positive)" : "var(--negative)" }}
                    >
                      {passA ? (
                        <CheckCircle2 className="h-3.5 w-3.5" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5" />
                      )}
                      A
                    </span>
                    {passB !== null && (
                      <span
                        className="inline-flex items-center gap-0.5 opacity-80"
                        style={{ color: passB ? "var(--positive)" : "var(--negative)" }}
                      >
                        {passB ? (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5" />
                        )}
                        B
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {diagA.gate.reasons.length > 0 && (
            <div
              className="rounded-lg p-2.5 text-[11px]"
              style={{ background: "var(--negative-soft)", color: "var(--negative)" }}
            >
              {diagA.gate.reasons.join("；")}
            </div>
          )}
        </div>

        <div className="card-panel p-4 lg:col-span-8">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold">复合适应度拆解（FitnessBreakdown）</h2>
              <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                S(f) = Valid RankICIR + 0.5·Resid ICIR − 衰减/换手/复杂度/相关性惩罚
              </p>
            </div>
            <div className="flex items-center gap-3 font-mono text-xs">
              <span style={{ color: "var(--accent-text)" }}>
                A 总分: <b>{fmtNum(diagA.fitness.total_score, 3)}</b>
              </span>
              {diagB && (
                <span style={{ color: "var(--purple)" }}>
                  B 总分: <b>{fmtNum(diagB.fitness.total_score, 3)}</b> (Δ{" "}
                  {fmtNum(diagA.fitness.total_score - diagB.fitness.total_score, 3)})
                </span>
              )}
            </div>
          </div>
          <EChart option={fitnessOption} height={225} />
        </div>
      </div>

      {/* 6-Dimension Diagnostic Grid (2 x 3) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* 1. Temporal Decay */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">1. 时序衰减（Temporal Decay）</h3>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
              保留率 {fmtPct(diagA.temporal_comparison.rank_ic_retention_ratio, 1)} · 60d 斜率{" "}
              {fmtNum(splitA.temporal.rolling_60d_ic_slope, 4)}
            </span>
          </div>
          <EChart option={temporalOption} height={220} />
        </section>

        {/* 2. Horizon Decay */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">2. 周期衰减（Horizon T+1~20）</h3>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
              AR(1) {fmtNum(splitA.horizon.ar1_autocorr, 3)} · 半衰期{" "}
              {fmtNum(splitA.horizon.half_life_days, 1)} 天
            </span>
          </div>
          <EChart option={horizonOption} height={220} />
        </section>

        {/* 3. Regime Conditioning */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">3. 市场状态分域（Regime）</h3>
            <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
              趋势 / 波动率 / 成交量 条件 RankIC
            </span>
          </div>
          <EChart option={regimeOption} height={220} />
        </section>

        {/* 4. Style & Industry Attribution */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">4. 行业与风格残差归因（Style & Industry）</h3>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
              Raw {fmtNum(splitA.style.raw_rank_ic, 4)} → Resid {fmtNum(splitA.style.resid_rank_ic, 4)}
            </span>
          </div>
          <EChart option={styleOption} height={190} />
          <div
            className="mt-2 flex flex-wrap gap-2 border-t pt-2 text-[11px] font-mono"
            style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
          >
            {Object.entries(splitA.style.style_exposures).map(([k, v]) => (
              <span key={k}>
                风格[{k}]: {fmtNum(v, 3)}
              </span>
            ))}
            {Object.entries(splitA.style.industry_ic_shares).map(([k, v]) => (
              <span key={k}>
                行业[{k}]: {fmtPct(v, 1)}
              </span>
            ))}
          </div>
        </section>

        {/* 5. Turnover & Cost Erosion */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">5. 换手与成本侵蚀（Turnover & Cost）</h3>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
              日换手 {fmtPct(splitA.turnover_cost.top_n_daily_turnover, 1)} · 涨跌停 IC 损耗{" "}
              {fmtNum(splitA.turnover_cost.limit_ic_loss, 4)}
            </span>
          </div>
          <EChart option={turnoverOption} height={220} />
        </section>

        {/* 6. Distribution & Long-Short Asymmetry */}
        <section className="card-panel p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold">6. 分布与多空不对称（Distribution）</h3>
            <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
              单调性 {fmtNum(splitA.distribution.quantile_5_monotonicity, 2)} · 多头占比{" "}
              {fmtPct(splitA.distribution.long_excess_share, 1)}
            </span>
          </div>
          <EChart option={distributionOption} height={190} />
          <div
            className="mt-2 flex flex-wrap gap-3 border-t pt-2 text-[11px] font-mono"
            style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
          >
            <span>|IC-RankIC|: {fmtNum(splitA.distribution.ic_rank_ic_gap, 4)}</span>
            <span>偏度: {fmtNum(splitA.distribution.skewness, 2)}</span>
            <span>峰度: {fmtNum(splitA.distribution.kurtosis, 2)}</span>
            <span>多头超额: {fmtPct(splitA.distribution.long_excess_return, 2)}</span>
            <span>空头超额: {fmtPct(splitA.distribution.short_excess_return, 2)}</span>
          </div>
        </section>
      </div>
    </div>
  );
}
