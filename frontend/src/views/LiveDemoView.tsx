import {
  AlertCircle,
  CheckCircle2,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Terminal,
  WifiOff,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { buildDemoStreamUrl, startDemoRun } from "../api/client";
import { NodeStatusBadge } from "../components/StatusBadge";
import type {
  DemoCompletion,
  DemoRunResponse,
  EventRecord,
  GatePayload,
  NodePayload,
  NodeStatus,
  RunManifest,
  RunPayload,
} from "../types/api";

interface LiveDemoViewProps {
  experiments: RunManifest[];
  selectedExpId: string;
  onInspectNode: (expId: string, nodeId: string) => void;
}

type ConnectionState = "idle" | "connecting" | "streaming" | "completed" | "error";

const PIPELINE_STAGES = [
  { id: "start", label: "Start", desc: "初始化预算与记忆" },
  { id: "hypothesis", label: "Hypothesis & Critic", desc: "提案与两层蓝军审查" },
  { id: "sandbox", label: "Sandbox", desc: "受限执行与防未来函数" },
  { id: "diagnosing", label: "Diagnosing & Gate", desc: "6 维衰减诊断与入池门控" },
  { id: "decision", label: "Decision", desc: "Keep / Revert / Accept" },
  { id: "finish", label: "Finish", desc: "轨迹落盘完成" },
];

const SPEED_OPTIONS = [
  { label: "0.5x (慢速讲解)", intervalMs: 900 },
  { label: "1x (标准演示)", intervalMs: 450 },
  { label: "2x (快速回放)", intervalMs: 200 },
  { label: "极速 (0ms)", intervalMs: 0 },
];

const CONNECTION_BADGE: Record<ConnectionState, { label: string; color: string; bg: string }> = {
  idle: { label: "IDLE", color: "var(--text-muted)", bg: "var(--bg-subtle)" },
  connecting: { label: "CONNECTING", color: "var(--accent-text)", bg: "var(--accent-soft)" },
  streaming: { label: "STREAMING", color: "var(--accent-text)", bg: "var(--accent-soft)" },
  completed: { label: "COMPLETED", color: "var(--positive)", bg: "var(--positive-soft)" },
  error: { label: "ERROR", color: "var(--negative)", bg: "var(--negative-soft)" },
};

function normalizeStage(stage: string): string {
  const s = stage.toLowerCase();
  if (s.includes("start") || s.includes("fallback")) return "start";
  if (s.includes("hypo") || s.includes("critic") || s.includes("research")) return "hypothesis";
  if (s.includes("sandbox") || s.includes("code")) return "sandbox";
  if (s.includes("diag") || s.includes("gate")) return "diagnosing";
  if (s.includes("decis") || s.includes("rev")) return "decision";
  if (s.includes("finish") || s.includes("complete")) return "finish";
  return "decision";
}

export function LiveDemoView({
  experiments,
  selectedExpId,
  onInspectNode,
}: LiveDemoViewProps) {
  const [topic, setTopic] = useState("量价背离与短期反转代理变量");
  const [mode, setMode] = useState<"auto" | "replay" | "live">("auto");
  const [sourceExpId, setSourceExpId] = useState<string>(selectedExpId);
  const [maxIterations, setMaxIterations] = useState<number>(2);
  const [intervalMs, setIntervalMs] = useState<number>(450);
  const replaySources = experiments.filter((exp) => exp.status === "completed");
  const replaySourceExpId = replaySources.some((exp) => exp.exp_id === sourceExpId)
    ? sourceExpId
    : "";

  const [taskInfo, setTaskInfo] = useState<DemoRunResponse | null>(null);
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [bufferedEvents, setBufferedEvents] = useState<EventRecord[]>([]);
  const [connectionState, setConnectionState] = useState<ConnectionState>("idle");
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedEventId, setExpandedEventId] = useState<string | null>(null);

  const sourceRef = useRef<EventSource | null>(null);
  const pausedRef = useRef<boolean>(false);
  const requestRef = useRef(0);

  useEffect(() => {
    return () => {
      requestRef.current += 1;
      sourceRef.current?.close();
    };
  }, []);

  const closeStream = () => {
    sourceRef.current?.close();
    sourceRef.current = null;
  };

  const pushOrBuffer = (record: EventRecord) => {
    if (pausedRef.current) {
      setBufferedEvents((prev) =>
        prev.some((e) => e.event_id === record.event_id) ? prev : [...prev, record],
      );
      return;
    }
    setEvents((prev) =>
      prev.some((e) => e.event_id === record.event_id) ? prev : [...prev, record],
    );
  };

  const handleStart = async () => {
    const request = ++requestRef.current;
    closeStream();
    pausedRef.current = false;
    setIsPaused(false);
    setTaskInfo(null);
    setEvents([]);
    setBufferedEvents([]);
    setError(null);
    setConnectionState("connecting");

    try {
      const response = await startDemoRun({
        topic: topic.trim(),
        mode,
        source_exp_id: replaySourceExpId || null,
        max_iterations: maxIterations,
        replay_interval_ms: intervalMs,
      });
      if (request !== requestRef.current) return;
      setTaskInfo(response);

      let replaying = response.mode === "replay";
      const url = buildDemoStreamUrl(response.task_id, intervalMs);
      const es = new EventSource(url);
      sourceRef.current = es;

      es.onopen = () => {
        if (sourceRef.current === es) setConnectionState("streaming");
      };

      const handleEventMessage = (ev: MessageEvent<string>) => {
        if (sourceRef.current !== es) return;
        try {
          const parsed = JSON.parse(ev.data) as EventRecord;
          pushOrBuffer(parsed);

          if (parsed.stage === "fallback") {
            replaying = true;
            setTaskInfo((prev) =>
              prev ? { ...prev, mode: "replay", source_exp_id: null, fallback_reason: parsed.message }
                : prev,
            );
          } else if (replaying) {
            setTaskInfo((prev) =>
              prev && prev.source_exp_id !== parsed.exp_id
                ? { ...prev, source_exp_id: parsed.exp_id }
                : prev,
            );
          }
        } catch {
          // Ignore malformed keepalive frames.
        }
      };

      es.addEventListener("run_status", handleEventMessage as EventListener);
      es.addEventListener("node_status", handleEventMessage as EventListener);
      es.addEventListener("gate_evaluated", handleEventMessage as EventListener);
      es.onmessage = handleEventMessage;

      es.addEventListener("demo_complete", (ev) => {
        if (sourceRef.current !== es) return;
        const completion = JSON.parse((ev as MessageEvent<string>).data) as DemoCompletion;
        closeStream();
        setConnectionState(completion.status === "completed" ? "completed" : "error");
        if (completion.status === "failed") {
          setError(completion.message || "进化演示未能完成。");
        }
      });

      es.onerror = () => {
        if (sourceRef.current !== es) return;
        closeStream();
        setConnectionState("error");
        setError("SSE 连接意外中断（未收到任务终态），请检查后端服务状态或切换离线事件回放。");
      };
    } catch (err: unknown) {
      if (request !== requestRef.current) return;
      setError(err instanceof Error ? err.message : "启动 SSE 演示失败");
      setConnectionState("error");
    }
  };

  const handlePause = () => {
    pausedRef.current = true;
    setIsPaused(true);
  };

  const handleResume = () => {
    pausedRef.current = false;
    setIsPaused(false);
    setBufferedEvents((pending) => {
      if (pending.length > 0) {
        setEvents((prev) => {
          const existing = new Set(prev.map((e) => e.event_id));
          return [...prev, ...pending.filter((e) => !existing.has(e.event_id))];
        });
      }
      return [];
    });
  };

  const handleReset = () => {
    requestRef.current += 1;
    closeStream();
    pausedRef.current = false;
    setIsPaused(false);
    setEvents([]);
    setBufferedEvents([]);
    setTaskInfo(null);
    setError(null);
    setConnectionState("idle");
  };

  const progress = useMemo(() => {
    let budget = maxIterations;
    let evaluated = 0;
    let activeStage = "";

    for (const ev of events) {
      activeStage = normalizeStage(ev.stage);
      if (ev.event_type === "run_status") {
        const p = ev.payload as RunPayload;
        budget = p.budget;
        evaluated = p.evaluated;
      } else if (ev.event_type === "node_status") {
        const p = ev.payload as NodePayload;
        evaluated = p.evaluated;
      }
    }
    return { budget, evaluated, activeStage };
  }, [events, maxIterations]);

  const liveNodes = useMemo(() => {
    const map = new Map<
      string,
      {
        key: string;
        nodeId: string;
        seedId: string | null;
        status: NodeStatus;
        gatePassed: boolean | null;
        gateReasons: string[];
        expId: string;
        persisted: boolean;
      }
    >();

    for (const ev of events) {
      if (!ev.node_id) continue;
      const key = JSON.stringify([ev.exp_id, ev.node_id]);
      const existing = map.get(key) ?? {
        key,
        nodeId: ev.node_id,
        seedId: ev.seed_id,
        status: "PENDING" as NodeStatus,
        gatePassed: null,
        gateReasons: [],
        expId: ev.exp_id,
        persisted: false,
      };
      if (ev.event_type === "gate_evaluated") {
        const p = ev.payload as GatePayload;
        existing.gatePassed = p.gate.passed;
        existing.gateReasons = p.gate.reasons;
        existing.status = "DIAGNOSED";
        existing.persisted = true;
      } else if (ev.event_type === "node_status") {
        const p = ev.payload as NodePayload;
        existing.status = p.status;
        if (ev.stage === "decision") existing.persisted = true;
      }
      map.set(key, existing);
    }
    return Array.from(map.values());
  }, [events]);

  const badge = CONNECTION_BADGE[connectionState];
  const canPause =
    (connectionState === "connecting" || connectionState === "streaming") && !isPaused;
  const canResume = isPaused || bufferedEvents.length > 0;

  return (
    <div className="space-y-5">
      {/* Control Panel */}
      <section className="card-panel p-5">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
          <div className="md:col-span-4">
            <label
              className="mb-1 block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              探索主题关键词（传入单种子 Researcher）
            </label>
            <input
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="例如：微观结构量价反转、流动性冲击"
              className="w-full rounded-lg border px-3 py-2 text-xs outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            />
          </div>

          <div className="md:col-span-2">
            <label
              className="mb-1 block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              运行模式
            </label>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "auto" | "replay" | "live")}
              className="w-full rounded-lg border px-2.5 py-2 text-xs outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <option value="auto">自动（实时 / 超时降级回放）</option>
              <option value="replay">离线事件回放 (SSE)</option>
              <option value="live">仅实时 LLM 流</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <label
              className="mb-1 block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              回放源实验
            </label>
            <select
              value={replaySourceExpId}
              onChange={(e) => setSourceExpId(e.target.value)}
              className="w-full rounded-lg border px-2.5 py-2 text-xs outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <option value="">自动选择已完成实验</option>
              {replaySources.map((exp) => (
                <option key={exp.exp_id} value={exp.exp_id}>
                  {exp.exp_id} {exp.is_mock ? "[MOCK]" : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <label
              className="mb-1 block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              回放节奏
            </label>
            <select
              value={intervalMs}
              onChange={(e) => setIntervalMs(Number(e.target.value))}
              className="w-full rounded-lg border px-2.5 py-2 text-xs outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              {SPEED_OPTIONS.map((opt) => (
                <option key={opt.intervalMs} value={opt.intervalMs}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <label
              className="mb-1 block text-xs font-medium"
              style={{ color: "var(--text-muted)" }}
            >
              单种子最大轮数
            </label>
            <input
              type="number"
              min={1}
              max={5}
              value={maxIterations}
              onChange={(e) => setMaxIterations(Math.max(1, Math.min(5, Number(e.target.value))))}
              className="w-full rounded-lg border px-2.5 py-2 text-xs font-mono outline-none"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleStart}
              className="inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-90"
              style={{ background: "var(--accent)" }}
            >
              <Play className="h-3.5 w-3.5" />
              {connectionState === "idle" ? "启动 SSE 进化演示" : "重新启动"}
            </button>

            {canPause && (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium"
                style={{
                  background: "var(--bg-elevated)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              >
                <Pause className="h-3.5 w-3.5" /> 暂停画面
              </button>
            )}

            {canResume && (
              <button
                type="button"
                onClick={handleResume}
                className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold"
                style={{
                  background: "var(--warning-soft)",
                  borderColor: "var(--warning)",
                  color: "var(--warning)",
                }}
              >
                <Play className="h-3.5 w-3.5" />
                继续播放
                {bufferedEvents.length > 0 && (
                  <span className="font-mono">（+{bufferedEvents.length} 缓冲帧）</span>
                )}
              </button>
            )}

            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium"
              style={{
                background: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-secondary)",
              }}
            >
              <RotateCcw className="h-3.5 w-3.5" />
              重置
            </button>
          </div>

          {taskInfo && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span style={{ color: "var(--text-muted)" }}>task_id: {taskInfo.task_id}</span>
              <span
                className="inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-sans text-[11px] font-semibold"
                style={{
                  background:
                    taskInfo.mode === "live" ? "var(--positive-soft)" : "var(--warning-soft)",
                  color: taskInfo.mode === "live" ? "var(--positive)" : "var(--warning)",
                }}
              >
                {taskInfo.mode === "live" ? (
                  <>
                    <Radio className="h-3 w-3" /> 实时 SSE 模式
                  </>
                ) : (
                  <>
                    <WifiOff className="h-3 w-3" /> 离线事件回放 ({taskInfo.source_exp_id ?? "replay"})
                  </>
                )}
              </span>
            </div>
          )}
        </div>

        {taskInfo?.fallback_reason && (
          <div
            className="mt-3 flex items-center gap-2 rounded-lg border px-3 py-2 text-xs"
            style={{
              background: "var(--warning-soft)",
              borderColor: "color-mix(in srgb, var(--warning) 40%, transparent)",
              color: "var(--warning)",
            }}
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>
              已降级为离线回放模式
              {taskInfo.source_exp_id ? `（源实验 ${taskInfo.source_exp_id}）` : ""}：
              {taskInfo.fallback_reason}
            </span>
          </div>
        )}

        {error && (
          <div
            className="mt-3 flex items-center gap-2 rounded-lg border px-3 py-2 text-xs"
            style={{
              background: "var(--negative-soft)",
              borderColor: "var(--negative)",
              color: "var(--negative)",
            }}
          >
            <XCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: State Machine Pipeline + Incremental Node Growth */}
        <section className="card-panel space-y-5 p-5 lg:col-span-5">
          <div>
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-semibold">状态机流水线进度</h2>
              <span className="font-mono text-xs" style={{ color: "var(--accent-text)" }}>
                预算消耗：{progress.evaluated} / {progress.budget}
              </span>
            </div>
            <div
              className="h-2 overflow-hidden rounded-full"
              style={{ background: "var(--bg-subtle)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  background: "var(--accent)",
                  width: `${
                    progress.budget > 0
                      ? Math.min(100, (progress.evaluated / progress.budget) * 100)
                      : 0
                  }%`,
                }}
              />
            </div>
          </div>

          <div className="space-y-2">
            {PIPELINE_STAGES.map((st, idx) => {
              const active = progress.activeStage === st.id;
              return (
                <div
                  key={st.id}
                  className="flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-xs transition-all"
                  style={{
                    background: active ? "var(--accent-soft)" : "var(--bg-elevated)",
                    borderColor: active ? "var(--accent)" : "var(--border-subtle)",
                  }}
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className="flex h-6 w-6 items-center justify-center rounded-full font-mono text-[11px] font-bold"
                      style={{
                        background: active ? "var(--accent)" : "var(--bg-subtle)",
                        color: active ? "#ffffff" : "var(--text-muted)",
                      }}
                    >
                      {idx + 1}
                    </span>
                    <div>
                      <div className="font-semibold">{st.label}</div>
                      <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                        {st.desc}
                      </div>
                    </div>
                  </div>
                  {active && (
                    <span
                      className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
                      style={{ background: "var(--accent)", color: "#ffffff" }}
                    >
                      ACTIVE
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          <div className="border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
            <h3
              className="mb-2.5 text-xs font-semibold"
              style={{ color: "var(--text-secondary)" }}
            >
              实时演进节点卡片（点击查看详情）
            </h3>
            {liveNodes.length === 0 ? (
              <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                点击上方“启动 SSE 进化演示”后，节点将随事件流逐一生成。
              </p>
            ) : (
              <div className="space-y-2">
                {liveNodes.map((item) => (
                  <button
                    key={item.key}
                    type="button"
                    disabled={!item.persisted}
                    onClick={() => onInspectNode(item.expId, item.nodeId)}
                    className="w-full rounded-xl border p-3 text-left text-xs transition-colors disabled:cursor-default"
                    style={{
                      background: "var(--bg-elevated)",
                      borderColor: "var(--border-subtle)",
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-bold">{item.nodeId}</span>
                      <NodeStatusBadge status={item.status} compact />
                    </div>
                    <div
                      className="mt-1 flex items-center justify-between text-[11px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <span>{item.expId} · seed: {item.seedId ?? "—"}</span>
                      {item.gatePassed !== null && (
                        <span
                          className="inline-flex items-center gap-1 font-medium"
                          style={{
                            color: item.gatePassed ? "var(--positive)" : "var(--negative)",
                          }}
                        >
                          <CheckCircle2 className="h-3 w-3" />
                          Gate {item.gatePassed ? "PASS" : "FAIL"}
                        </span>
                      )}
                    </div>
                    {item.gateReasons.length > 0 && (
                      <div className="mt-1.5 text-[11px]" style={{ color: "var(--negative)" }}>
                        {item.gateReasons.join("；")}
                      </div>
                    )}
                  </button>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Right: Structured SSE Event Stream Timeline */}
        <section
          className="card-panel flex flex-col overflow-hidden lg:col-span-7"
          style={{ maxHeight: "680px" }}
        >
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4" style={{ color: "var(--accent)" }} />
              <h2 className="text-sm font-semibold">SSE 事件流时间线（EventRecord）</h2>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span style={{ color: "var(--text-muted)" }}>
                已展示 {events.length} 帧
                {bufferedEvents.length > 0 ? ` · 缓冲 ${bufferedEvents.length} 帧` : ""}
              </span>
              {isPaused && (
                <span
                  className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
                  style={{ background: "var(--warning-soft)", color: "var(--warning)" }}
                >
                  PAUSED
                </span>
              )}
              <span
                className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
                style={{ background: badge.bg, color: badge.color }}
              >
                {badge.label}
              </span>
            </div>
          </div>

          <div className="flex-1 space-y-2.5 overflow-y-auto p-4 text-xs">
            {events.length === 0 ? (
              <div className="py-16 text-center" style={{ color: "var(--text-muted)" }}>
                {bufferedEvents.length > 0
                  ? `画面已暂停，当前缓冲 ${bufferedEvents.length} 帧事件；点击“继续播放”展示。`
                  : "等待 SSE 事件帧接入…"}
              </div>
            ) : (
              events.map((ev) => {
                const expanded = expandedEventId === ev.event_id;
                const accentColor =
                  ev.event_type === "run_status"
                    ? (ev.payload as RunPayload).status === "failed"
                      ? "var(--negative)"
                      : ev.stage === "fallback"
                        ? "var(--warning)"
                        : "var(--accent-text)"
                    : ev.event_type === "gate_evaluated"
                      ? (ev.payload as GatePayload).gate.passed
                        ? "var(--positive)"
                        : "var(--warning)"
                      : "var(--purple)";

                return (
                  <div
                    key={ev.event_id}
                    className="rounded-xl border p-3"
                    style={{
                      background: "var(--bg-elevated)",
                      borderColor: "var(--border-subtle)",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold"
                          style={{ background: "var(--bg-subtle)", color: accentColor }}
                        >
                          {ev.event_type}
                        </span>
                        <span className="font-mono font-semibold">{ev.event_id}</span>
                        <span
                          className="font-mono text-[11px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          stage={ev.stage}
                        </span>
                        {ev.node_id && (
                          <span
                            className="rounded px-1.5 py-0.5 font-mono text-[10px]"
                            style={{
                              background: "var(--accent-soft)",
                              color: "var(--accent-text)",
                            }}
                          >
                            node:{ev.node_id}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        <span
                          className="font-mono text-[10px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {ev.timestamp}
                        </span>
                        <button
                          type="button"
                          onClick={() => setExpandedEventId(expanded ? null : ev.event_id)}
                          className="text-[11px] font-medium hover:underline"
                          style={{ color: "var(--accent-text)" }}
                        >
                          {expanded ? "收起 JSON" : "查看 JSON"}
                        </button>
                      </div>
                    </div>

                    {ev.message && (
                      <p className="mt-1.5" style={{ color: "var(--text-secondary)" }}>
                        {ev.message}
                      </p>
                    )}

                    {ev.event_type === "gate_evaluated" && (
                      <div className="mt-1.5 text-[11px]">
                        门控结果：
                        <b
                          style={{
                            color: (ev.payload as GatePayload).gate.passed
                              ? "var(--positive)"
                              : "var(--negative)",
                          }}
                        >
                          {(ev.payload as GatePayload).gate.passed ? "通过" : "未通过"}
                        </b>
                        {(ev.payload as GatePayload).gate.reasons.length > 0 && (
                          <span className="ml-2" style={{ color: "var(--negative)" }}>
                            {(ev.payload as GatePayload).gate.reasons.join("；")}
                          </span>
                        )}
                      </div>
                    )}

                    {expanded && (
                      <pre
                        className="mt-2 overflow-x-auto rounded-lg p-2.5 font-mono text-[11px]"
                        style={{
                          background: "var(--bg-surface)",
                          color: "var(--text-secondary)",
                        }}
                      >
                        {JSON.stringify(ev, null, 2)}
                      </pre>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
