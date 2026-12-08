import type {
  DecaySymptom,
  DerivationType,
  NodeStatus,
  RejectReasonCategory,
  SynthesisMode,
} from "../types/api";

export function fmtNum(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function fmtPct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toLocaleString("en-US");
}

export function fmtUsd(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `$${value.toFixed(4)}`;
}

export const NODE_STATUS_LABELS: Record<NodeStatus, string> = {
  PENDING: "待处理",
  APPROVED: "审查通过",
  REJECTED: "蓝军驳回",
  SANDBOX_FAILED: "沙箱失败",
  DIAGNOSED: "已诊断",
  ACCEPTED: "已入池",
  REFINED: "已迭代",
  REVERTED: "已回滚",
  ABANDONED: "已淘汰",
};

export const DERIVATION_LABELS: Record<DerivationType, string> = {
  replication: "原式复现",
  proxy_adaptation: "代理迁移",
  cross_synthesis: "跨章杂交",
  structural_twist: "结构改写",
  first_principles: "无锚原创",
};

export const REJECT_REASON_LABELS: Record<RejectReasonCategory, string> = {
  none: "无驳回",
  citation_hallucination: "引用幻觉",
  lazy_replication: "1:1 懒惰复现",
  weak_proxy: "弱代理映射",
  param_tweaking: "纯常数微调",
  logic_flaw: "金融逻辑缺陷",
  data_unavailable: "不可用字段",
};

export const SYNTHESIS_MODE_LABELS: Record<SynthesisMode, string> = {
  equal_weight: "等权线性合成",
  rolling_icir: "滚动 ICIR 线性",
  lightgbm: "LightGBM 合成",
  alpha158_incremental: "Alpha158 增量叠加",
  alpha158_baseline: "Alpha158 基线",
};

export const SYMPTOM_META: Record<
  DecaySymptom,
  { label: string; dimension: string; severity: "high" | "medium" | "info" }
> = {
  OVERFIT_DROP: { label: "样本外衰减", dimension: "时序", severity: "high" },
  SIGN_FLIP: { label: "信号翻号", dimension: "时序", severity: "high" },
  TEMPORAL_DECAY: { label: "时序斜率衰减", dimension: "时序", severity: "medium" },
  FAST_HORIZON_DECAY: { label: "短周期速衰", dimension: "周期", severity: "medium" },
  TOO_SLOW_LAG: { label: "响应过慢滞后", dimension: "周期", severity: "info" },
  REGIME_SENSITIVE: { label: "市场状态敏感", dimension: "状态", severity: "medium" },
  HIGH_VOL_CRASH: { label: "高波区间崩坏", dimension: "状态", severity: "high" },
  STYLE_BETA_DRIFT: { label: "风格暴露漂移", dimension: "风格", severity: "high" },
  INDUSTRY_CONCENTRATION: { label: "行业高度集中", dimension: "风格", severity: "medium" },
  COST_EROSION: { label: "换手成本侵蚀", dimension: "成本", severity: "medium" },
  ILLIQUID_LIMIT_TRAP: { label: "涨跌停流动性陷阱", dimension: "成本", severity: "high" },
  OUTLIER_NONLINEAR: { label: "极值非线性偏离", dimension: "分布", severity: "medium" },
  SHORT_SIDE_ONLY: { label: "纯空头端驱动", dimension: "分布", severity: "high" },
  NON_MONOTONIC: { label: "分组非单调", dimension: "分布", severity: "medium" },
  HIGH_REDUNDANCY: { label: "池内高相关性", dimension: "冗余", severity: "high" },
};
