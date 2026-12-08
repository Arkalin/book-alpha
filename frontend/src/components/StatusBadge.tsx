import type { DecaySymptom, DerivationType, NodeStatus } from "../types/api";
import {
  DERIVATION_LABELS,
  NODE_STATUS_LABELS,
  SYMPTOM_META,
} from "../utils/format";

interface BadgeStyle {
  bg: string;
  fg: string;
  border: string;
}

export function getNodeStatusStyle(status: NodeStatus): BadgeStyle {
  switch (status) {
    case "ACCEPTED":
      return {
        bg: "var(--positive-soft)",
        fg: "var(--positive)",
        border: "color-mix(in srgb, var(--positive) 35%, transparent)",
      };
    case "REFINED":
    case "APPROVED":
    case "DIAGNOSED":
      return {
        bg: "var(--accent-soft)",
        fg: "var(--accent-text)",
        border: "color-mix(in srgb, var(--accent) 35%, transparent)",
      };
    case "REVERTED":
      return {
        bg: "var(--purple-soft)",
        fg: "var(--purple)",
        border: "color-mix(in srgb, var(--purple) 35%, transparent)",
      };
    case "SANDBOX_FAILED":
    case "REJECTED":
      return {
        bg: "var(--negative-soft)",
        fg: "var(--negative)",
        border: "color-mix(in srgb, var(--negative) 35%, transparent)",
      };
    case "ABANDONED":
      return {
        bg: "var(--warning-soft)",
        fg: "var(--warning)",
        border: "color-mix(in srgb, var(--warning) 35%, transparent)",
      };
    default:
      return {
        bg: "var(--bg-subtle)",
        fg: "var(--text-secondary)",
        border: "var(--border-subtle)",
      };
  }
}

export function NodeStatusBadge({
  status,
  compact = false,
}: {
  status: NodeStatus;
  compact?: boolean;
}) {
  const style = getNodeStatusStyle(status);
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full font-medium whitespace-nowrap ${
        compact ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-0.5 text-xs"
      }`}
      style={{
        backgroundColor: style.bg,
        color: style.fg,
        border: `1px solid ${style.border}`,
      }}
      title={status}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: style.fg }} />
      {NODE_STATUS_LABELS[status]}
    </span>
  );
}

export function DerivationBadge({ type }: { type: DerivationType }) {
  return (
    <span
      className="inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium whitespace-nowrap"
      style={{
        backgroundColor: "var(--bg-subtle)",
        color: "var(--text-secondary)",
        border: "1px solid var(--border-subtle)",
      }}
      title={type}
    >
      {DERIVATION_LABELS[type]}
    </span>
  );
}

export function SymptomBadge({
  symptom,
  diffState,
}: {
  symptom: DecaySymptom;
  diffState?: "resolved" | "added" | "persisted";
}) {
  const meta = SYMPTOM_META[symptom];
  const colorVar =
    diffState === "resolved"
      ? "var(--positive)"
      : meta.severity === "high"
        ? "var(--negative)"
        : meta.severity === "medium"
          ? "var(--warning)"
          : "var(--accent-text)";
  const bgVar =
    diffState === "resolved"
      ? "var(--positive-soft)"
      : meta.severity === "high"
        ? "var(--negative-soft)"
        : meta.severity === "medium"
          ? "var(--warning-soft)"
          : "var(--accent-soft)";

  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium ${
        diffState === "resolved" ? "line-through opacity-80" : ""
      }`}
      style={{
        backgroundColor: bgVar,
        color: colorVar,
        border: `1px solid color-mix(in srgb, ${colorVar} 30%, transparent)`,
      }}
      title={`${symptom}（${meta.dimension}维度）`}
    >
      <span>{meta.label}</span>
      <span className="font-mono text-[10px] opacity-75">{symptom}</span>
      {diffState === "added" && (
        <span className="rounded px-1 text-[10px] font-bold">NEW</span>
      )}
      {diffState === "resolved" && (
        <span className="rounded px-1 text-[10px] font-bold no-underline">FIXED</span>
      )}
    </span>
  );
}

export function MockBadge() {
  return (
    <span
      className="inline-flex items-center rounded-md px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide"
      style={{
        backgroundColor: "var(--warning-soft)",
        color: "var(--warning)",
        border: "1px solid color-mix(in srgb, var(--warning) 40%, transparent)",
      }}
      title="合成示例数据（is_mock=true），不计入正式实证统计"
    >
      MOCK
    </span>
  );
}
