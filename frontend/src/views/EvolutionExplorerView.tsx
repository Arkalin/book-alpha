import dagre from "@dagrejs/dagre";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import {
  Activity,
  ArrowDownUp,
  ArrowLeftRight,
  BookMarked,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  Code2,
  GitCompareArrows,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { getEvolutionNode, getEvolutionTree, getRagChunk } from "../api/client";
import { CodeDiffViewer } from "../components/CodeDiffViewer";
import { LatexFormula, RichFormulaText } from "../components/LatexFormula";
import {
  DerivationBadge,
  NodeStatusBadge,
  SymptomBadge,
  getNodeStatusStyle,
} from "../components/StatusBadge";
import { useTheme } from "../theme/ThemeContext";
import {
  isRevisionExtension,
  type DerivationType,
  type EvolutionNode,
  type EvolutionTreeResponse,
  type NodeStatus,
  type RagChunkResponse,
} from "../types/api";
import {
  DERIVATION_LABELS,
  NODE_STATUS_LABELS,
  REJECT_REASON_LABELS,
  fmtNum,
  fmtPct,
} from "../utils/format";

interface EvolutionExplorerViewProps {
  expId: string;
  initialNodeId?: string | null;
  onJumpToDiagnosis: (primaryNodeId: string, compareNodeId?: string | null) => void;
  refreshToken: number;
}

interface FactorNodeData extends Record<string, unknown> {
  node: EvolutionNode;
  selected: boolean;
  compareSelected: boolean;
  onToggleCompare: (nodeId: string) => void;
  layoutDirection: "TB" | "LR";
}

function FactorTreeNode({ data }: NodeProps<Node<FactorNodeData>>) {
  const { node, selected, compareSelected, onToggleCompare, layoutDirection } = data;
  const statusStyle = getNodeStatusStyle(node.status);
  const canCompare = node.diagnosis !== null;

  return (
    <div
      className="w-[248px] rounded-xl border p-3 transition-all"
      style={{
        background: "var(--bg-surface)",
        borderColor: selected
          ? "var(--accent)"
          : compareSelected
            ? "var(--purple)"
            : "var(--border-subtle)",
        borderWidth: selected || compareSelected ? "2px" : "1px",
        boxShadow: selected
          ? "0 0 0 3px var(--accent-soft)"
          : compareSelected
            ? "0 0 0 3px var(--purple-soft)"
            : "var(--shadow-card)",
      }}
    >
      <Handle
        type="target"
        position={layoutDirection === "TB" ? Position.Top : Position.Left}
        style={{ background: statusStyle.fg, width: 8, height: 8 }}
      />

      <div className="mb-2 flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="truncate font-mono text-xs font-bold">{node.node_id}</span>
            <span
              className="rounded px-1.5 py-0.5 font-mono text-[10px]"
              style={{ background: "var(--bg-subtle)", color: "var(--text-muted)" }}
            >
              iter {node.iteration}
            </span>
          </div>
          <div className="mt-0.5 text-[10px] font-mono" style={{ color: "var(--text-muted)" }}>
            {node.seed_id}
          </div>
        </div>
        <NodeStatusBadge status={node.status} compact />
      </div>

      <div className="mb-2 flex flex-wrap items-center gap-1">
        <DerivationBadge type={node.derivation_type} />
        {node.reverted_from && (
          <span
            className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium"
            style={{ background: "var(--purple-soft)", color: "var(--purple)" }}
            title={`从 ${node.reverted_from} 回滚`}
          >
            <RotateCcw className="h-2.5 w-2.5" />
            Revert
          </span>
        )}
      </div>

      <div
        className="grid grid-cols-2 gap-1.5 rounded-lg p-2 text-[11px] font-mono"
        style={{ background: "var(--bg-elevated)" }}
      >
        <div>
          <span className="block font-sans text-[10px]" style={{ color: "var(--text-muted)" }}>
            Valid RankIC
          </span>
          <span className="font-semibold">
            {fmtNum(node.diagnosis?.valid.rank_ic, 4)}
          </span>
        </div>
        <div>
          <span className="block font-sans text-[10px]" style={{ color: "var(--text-muted)" }}>
            Fitness
          </span>
          <span className="font-semibold">{fmtNum(node.fitness_score, 3)}</span>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-between text-[11px]">
        <span style={{ color: "var(--text-muted)" }}>
          {node.diagnosis
            ? `症状 ${node.diagnosis.decay_symptoms.length} 项`
            : node.sandbox_report && !node.sandbox_report.passed
              ? `沙箱拦截: ${node.sandbox_report.error_type ?? "Failed"}`
              : "未进入诊断"}
        </span>
        {canCompare && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onToggleCompare(node.node_id);
            }}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors"
            style={{
              background: compareSelected ? "var(--purple-soft)" : "var(--bg-subtle)",
              color: compareSelected ? "var(--purple)" : "var(--text-secondary)",
            }}
          >
            <CheckSquare className="h-3 w-3" />
            {compareSelected ? "已选对比" : "加入对比"}
          </button>
        )}
      </div>

      <Handle
        type="source"
        position={layoutDirection === "TB" ? Position.Bottom : Position.Right}
        style={{ background: statusStyle.fg, width: 8, height: 8 }}
      />
    </div>
  );
}

const NODE_TYPES = { factorNode: FactorTreeNode };

function layoutEvolutionGraph(
  nodes: EvolutionNode[],
  edges: EvolutionTreeResponse["edges"],
  direction: "TB" | "LR",
  selectedNodeId: string | null,
  compareIds: string[],
  onToggleCompare: (id: string) => void,
): { flowNodes: Node<FactorNodeData>[]; flowEdges: Edge[] } {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({
    rankdir: direction,
    nodesep: 48,
    ranksep: 78,
    marginx: 32,
    marginy: 32,
  });

  const nodeWidth = 248;
  const nodeHeight = 166;
  const idSet = new Set(nodes.map((n) => n.node_id));

  for (const node of nodes) {
    g.setNode(node.node_id, { width: nodeWidth, height: nodeHeight });
  }
  for (const edge of edges) {
    if (idSet.has(edge.source) && idSet.has(edge.target)) {
      g.setEdge(edge.source, edge.target);
    }
  }
  dagre.layout(g);

  const flowNodes: Node<FactorNodeData>[] = nodes.map((node) => {
    const pos = g.node(node.node_id);
    return {
      id: node.node_id,
      type: "factorNode",
      position: {
        x: (pos?.x ?? 0) - nodeWidth / 2,
        y: (pos?.y ?? 0) - nodeHeight / 2,
      },
      data: {
        node,
        selected: node.node_id === selectedNodeId,
        compareSelected: compareIds.includes(node.node_id),
        onToggleCompare,
        layoutDirection: direction,
      },
    };
  });

  const flowEdges: Edge[] = edges
    .filter((e) => idSet.has(e.source) && idSet.has(e.target))
    .map((e) => ({
      id: `parent-${e.source}-${e.target}`,
      source: e.source,
      target: e.target,
      type: "smoothstep",
      animated: false,
      style: { stroke: "var(--accent)", strokeWidth: 2 },
      markerEnd: { type: MarkerType.ArrowClosed, color: "var(--accent)" },
    }));

  // Overlay Keep-or-Revert dashed edges when base_node_id differs from parent_id or reverted_from is set.
  for (const node of nodes) {
    if (node.reverted_from && idSet.has(node.reverted_from)) {
      flowEdges.push({
        id: `revert-${node.reverted_from}-${node.node_id}`,
        source: node.reverted_from,
        target: node.node_id,
        label: "Revert",
        type: "smoothstep",
        animated: true,
        style: { stroke: "var(--purple)", strokeWidth: 1.8, strokeDasharray: "6 4" },
        labelStyle: { fill: "var(--purple)", fontSize: 10, fontWeight: 600 },
        markerEnd: { type: MarkerType.ArrowClosed, color: "var(--purple)" },
      });
    } else if (
      node.base_node_id &&
      node.base_node_id !== node.parent_id &&
      idSet.has(node.base_node_id)
    ) {
      flowEdges.push({
        id: `base-${node.base_node_id}-${node.node_id}`,
        source: node.base_node_id,
        target: node.node_id,
        label: "Base",
        type: "smoothstep",
        style: { stroke: "var(--warning)", strokeWidth: 1.5, strokeDasharray: "4 4" },
        labelStyle: { fill: "var(--warning)", fontSize: 10 },
        markerEnd: { type: MarkerType.ArrowClosed, color: "var(--warning)" },
      });
    }
  }

  return { flowNodes, flowEdges };
}

type DrawerTab = "hypothesis" | "critic" | "code" | "novelty";

export function EvolutionExplorerView({
  expId,
  initialNodeId,
  onJumpToDiagnosis,
  refreshToken,
}: EvolutionExplorerViewProps) {
  const { theme } = useTheme();
  const [tree, setTree] = useState<EvolutionTreeResponse | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(initialNodeId ?? null);
  const [nodeDetail, setNodeDetail] = useState<EvolutionNode | null>(null);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>("hypothesis");
  const [expandedClaims, setExpandedClaims] = useState<Record<string, boolean>>({});
  const [chunkCache, setChunkCache] = useState<Record<string, RagChunkResponse>>({});
  const [loadingChunks, setLoadingChunks] = useState<Record<string, boolean>>({});
  const [seedFilter, setSeedFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [derivationFilter, setDerivationFilter] = useState<string>("all");
  const [direction, setDirection] = useState<"TB" | "LR">("TB");
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (initialNodeId) {
      setSelectedNodeId(initialNodeId);
    }
  }, [initialNodeId]);

  useEffect(() => {
    if (!expId) {
      setTree(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setCompareIds([]);

    getEvolutionTree(expId)
      .then((res) => {
        if (cancelled) return;
        setTree(res);
        setSelectedNodeId((prev) => {
          if (prev && res.nodes.some((n) => n.node_id === prev)) return prev;
          return res.nodes[res.nodes.length - 1]?.node_id ?? null;
        });
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "加载进化树失败");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [expId, refreshToken]);

  useEffect(() => {
    if (!expId || !selectedNodeId) {
      setNodeDetail(null);
      return;
    }
    let cancelled = false;
    getEvolutionNode(expId, selectedNodeId)
      .then((detail) => {
        if (!cancelled) setNodeDetail(detail);
      })
      .catch(() => {
        if (!cancelled) {
          setNodeDetail(tree?.nodes.find((n) => n.node_id === selectedNodeId) ?? null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [expId, selectedNodeId, tree]);

  useEffect(() => {
    if (!nodeDetail || nodeDetail.source_claim.length === 0) return;
    let cancelled = false;
    const missingIds = Array.from(
      new Set(
        nodeDetail.source_claim
          .map((c) => c.chunk_id)
          .filter((id) => !chunkCache[id] && !loadingChunks[id]),
      ),
    );
    if (missingIds.length === 0) return;

    setLoadingChunks((prev) => {
      const next = { ...prev };
      for (const id of missingIds) next[id] = true;
      return next;
    });

    for (const chunkId of missingIds) {
      getRagChunk(chunkId)
        .then((res) => {
          if (cancelled) return;
          setChunkCache((prev) => ({ ...prev, [chunkId]: res }));
        })
        .catch((err: unknown) => {
          if (cancelled) return;
          setChunkCache((prev) => ({
            ...prev,
            [chunkId]: {
              chunk_id: chunkId,
              available: false,
              book: null,
              chapter: null,
              page: null,
              citation: null,
              mechanism_summary: null,
              raw_text: null,
              has_formula: false,
              previous_chunks: [],
              next_chunks: [],
              unavailable_reason:
                err instanceof Error ? err.message : "无法读取本地 RAG 原文索引。",
            },
          }));
        })
        .finally(() => {
          if (cancelled) return;
          setLoadingChunks((prev) => {
            const next = { ...prev };
            delete next[chunkId];
            return next;
          });
        });
    }

    return () => {
      cancelled = true;
    };
  }, [nodeDetail, chunkCache, loadingChunks]);

  const seeds = useMemo(() => {
    const set = new Set<string>();
    for (const node of tree?.nodes ?? []) set.add(node.seed_id);
    return Array.from(set).sort();
  }, [tree]);

  const filteredNodes = useMemo(() => {
    return (tree?.nodes ?? []).filter((node) => {
      if (seedFilter !== "all" && node.seed_id !== seedFilter) return false;
      if (statusFilter !== "all" && node.status !== statusFilter) return false;
      if (derivationFilter !== "all" && node.derivation_type !== derivationFilter) return false;
      return true;
    });
  }, [tree, seedFilter, statusFilter, derivationFilter]);

  const handleToggleCompare = (nodeId: string) => {
    setCompareIds((prev) => {
      if (prev.includes(nodeId)) {
        return prev.filter((id) => id !== nodeId);
      }
      if (prev.length >= 2) {
        return [prev[1], nodeId];
      }
      return [...prev, nodeId];
    });
  };

  const { flowNodes, flowEdges } = useMemo(
    () =>
      layoutEvolutionGraph(
        filteredNodes,
        tree?.edges ?? [],
        direction,
        selectedNodeId,
        compareIds,
        handleToggleCompare,
      ),
    [filteredNodes, tree, direction, selectedNodeId, compareIds],
  );

  if (!expId) {
    return (
      <div className="card-panel p-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
        请先在顶部选择一个实验。
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Filter & Layout Toolbar */}
      <div className="card-panel flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={seedFilter}
            onChange={(e) => setSeedFilter(e.target.value)}
            className="rounded-lg border px-2.5 py-1.5 outline-none"
            style={{
              background: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <option value="all">全部 Seed ({seeds.length})</option>
            {seeds.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-lg border px-2.5 py-1.5 outline-none"
            style={{
              background: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <option value="all">全部状态</option>
            {(Object.keys(NODE_STATUS_LABELS) as NodeStatus[]).map((st) => (
              <option key={st} value={st}>
                {NODE_STATUS_LABELS[st]}
              </option>
            ))}
          </select>

          <select
            value={derivationFilter}
            onChange={(e) => setDerivationFilter(e.target.value)}
            className="rounded-lg border px-2.5 py-1.5 outline-none"
            style={{
              background: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <option value="all">全部探索类型</option>
            {(Object.keys(DERIVATION_LABELS) as DerivationType[]).map((dt) => (
              <option key={dt} value={dt}>
                {DERIVATION_LABELS[dt]}
              </option>
            ))}
          </select>

          <span style={{ color: "var(--text-muted)" }}>
            显示 {filteredNodes.length} / {tree?.nodes.length ?? 0} 个节点
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {compareIds.length > 0 && (
            <button
              type="button"
              onClick={() => onJumpToDiagnosis(compareIds[0], compareIds[1] ?? null)}
              className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium text-white transition-opacity hover:opacity-90"
              style={{ background: "var(--purple)" }}
            >
              <GitCompareArrows className="h-3.5 w-3.5" />
              {compareIds.length === 2
                ? `双屏对比 (${compareIds[0]} vs ${compareIds[1]})`
                : `查看 ${compareIds[0]} 诊断（可再选 1 个对比）`}
            </button>
          )}

          <button
            type="button"
            onClick={() => setDirection((d) => (d === "TB" ? "LR" : "TB"))}
            className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-medium"
            style={{
              background: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            {direction === "TB" ? (
              <>
                <ArrowLeftRight className="h-3.5 w-3.5" />
                切换横向布局
              </>
            ) : (
              <>
                <ArrowDownUp className="h-3.5 w-3.5" />
                切换纵向布局
              </>
            )}
          </button>
        </div>
      </div>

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

      {/* Main Canvas + Side Drawer */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div
          className={`card-panel relative overflow-hidden ${
            nodeDetail ? "xl:col-span-7" : "xl:col-span-12"
          }`}
          style={{ height: "680px" }}
        >
          {loading ? (
            <div
              className="flex h-full items-center justify-center text-xs"
              style={{ color: "var(--text-muted)" }}
            >
              正在构建交互式进化树…
            </div>
          ) : flowNodes.length === 0 ? (
            <div
              className="flex h-full items-center justify-center text-xs"
              style={{ color: "var(--text-muted)" }}
            >
              当前筛选条件下没有可显示的进化节点。
            </div>
          ) : (
            <ReactFlow
              nodes={flowNodes}
              edges={flowEdges}
              nodeTypes={NODE_TYPES}
              colorMode={theme}
              fitView
              fitViewOptions={{ padding: 0.3 }}
              onNodeClick={(_, node) => setSelectedNodeId(node.id)}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={20} size={1} />
              <Controls />
              <MiniMap
                zoomable
                pannable
                position="top-right"
                style={{ width: 132, height: 84 }}
              />
            </ReactFlow>
          )}
        </div>

        {nodeDetail && (
          <aside
            className="card-panel flex flex-col overflow-hidden xl:col-span-5"
            style={{ height: "680px" }}
          >
            {/* Drawer Header */}
            <div
              className="flex items-start justify-between gap-3 border-b px-4 py-3.5"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="font-mono text-sm font-bold">{nodeDetail.node_id}</h3>
                  <NodeStatusBadge status={nodeDetail.status} compact />
                  <DerivationBadge type={nodeDetail.derivation_type} />
                </div>
                <p className="mt-1 font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                  seed={nodeDetail.seed_id} · iter={nodeDetail.iteration}
                  {nodeDetail.parent_id ? ` · parent=${nodeDetail.parent_id}` : ""}
                  {nodeDetail.base_node_id ? ` · base=${nodeDetail.base_node_id}` : ""}
                  {nodeDetail.reverted_from ? ` · reverted_from=${nodeDetail.reverted_from}` : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedNodeId(null)}
                className="rounded-lg p-1 hover:opacity-70"
                style={{ color: "var(--text-muted)" }}
                title="收起详情抽屉"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Drawer Sub-tabs */}
            <div
              className="flex gap-1 border-b px-3 py-2 text-xs"
              style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
            >
              {(
                [
                  { id: "hypothesis", label: "假设与溯源", icon: BookMarked },
                  { id: "critic", label: "Critic 审查", icon: ShieldAlert },
                  { id: "code", label: "代码与沙箱", icon: Code2 },
                  { id: "novelty", label: "原创度与诊断", icon: Sparkles },
                ] as const
              ).map((t) => {
                const Icon = t.icon;
                const active = drawerTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setDrawerTab(t.id)}
                    className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 font-medium transition-colors"
                    style={{
                      background: active ? "var(--accent-soft)" : "transparent",
                      color: active ? "var(--accent-text)" : "var(--text-muted)",
                    }}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {t.label}
                  </button>
                );
              })}
            </div>

            {/* Drawer Content */}
            <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
              {drawerTab === "hypothesis" && (
                <>
                  {/* Formula Card */}
                  <div
                    className="rounded-xl border p-3.5"
                    style={{
                      background: "var(--bg-elevated)",
                      borderColor: "var(--border-subtle)",
                    }}
                  >
                    <div
                      className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--text-muted)" }}
                    >
                      目标因子表达式（KaTeX）
                    </div>
                    <LatexFormula formula={nodeDetail.creative_extension.formula_latex} />
                  </div>

                  {/* Creative Extension vs Revision Extension */}
                  <div
                    className="rounded-xl border p-3.5 space-y-2.5"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    <div className="font-semibold" style={{ color: "var(--accent-text)" }}>
                      自主推演（creative_extension）
                    </div>
                    {isRevisionExtension(nodeDetail.creative_extension) ? (
                      <>
                        <div>
                          <span className="font-medium" style={{ color: "var(--text-muted)" }}>
                            结构性修正方案：
                          </span>
                          <p className="mt-1 leading-relaxed">
                            {nodeDetail.creative_extension.structural_changes}
                          </p>
                        </div>
                        {nodeDetail.creative_extension.target_symptoms.length > 0 && (
                          <div>
                            <span className="mb-1.5 block font-medium" style={{ color: "var(--text-muted)" }}>
                              针对症状：
                            </span>
                            <div className="flex flex-wrap gap-1.5">
                              {nodeDetail.creative_extension.target_symptoms.map((s) => (
                                <SymptomBadge key={s} symptom={s} />
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    ) : (
                      <>
                        <div>
                          <span className="font-medium" style={{ color: "var(--text-muted)" }}>
                            相对原书改动点（delta_from_source）：
                          </span>
                          <p className="mt-0.5 leading-relaxed">
                            {nodeDetail.creative_extension.delta_from_source}
                          </p>
                        </div>
                        <div>
                          <span className="font-medium" style={{ color: "var(--text-muted)" }}>
                            经济学机制（economic_mechanism）：
                          </span>
                          <p className="mt-0.5 leading-relaxed">
                            {nodeDetail.creative_extension.economic_mechanism}
                          </p>
                        </div>
                        {nodeDetail.creative_extension.proxy_mapping && (
                          <div>
                            <span className="font-medium" style={{ color: "var(--text-muted)" }}>
                              代理变量映射（proxy_mapping）：
                            </span>
                            <p className="mt-0.5 leading-relaxed">
                              {nodeDetail.creative_extension.proxy_mapping}
                            </p>
                          </div>
                        )}
                        {nodeDetail.creative_extension.expected_failure_modes.length > 0 && (
                          <div>
                            <span className="font-medium" style={{ color: "var(--text-muted)" }}>
                              预期失效环境：
                            </span>
                            <ul className="mt-1 list-disc space-y-0.5 pl-4">
                              {nodeDetail.creative_extension.expected_failure_modes.map((m, i) => (
                                <li key={i}>{m}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {/* Source Claims (Expandable Book Citations) */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold">
                        原书灵感锚点（source_claim · {nodeDetail.source_claim.length} 条）
                      </span>
                    </div>
                    {nodeDetail.source_claim.length === 0 ? (
                      <div
                        className="rounded-lg border p-3"
                        style={{
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-muted)",
                        }}
                      >
                        无强制书目引用（无锚自主原创模式）。
                      </div>
                    ) : (
                      nodeDetail.source_claim.map((claim) => {
                        const key = `${nodeDetail.node_id}:${claim.chunk_id}`;
                        const expanded = expandedClaims[key] ?? true;
                        const excerpt = chunkCache[claim.chunk_id];
                        const isChunkLoading = Boolean(loadingChunks[claim.chunk_id]);
                        const verifiedBook = excerpt?.available ? excerpt.book ?? claim.book : claim.book;
                        const verifiedChapter = excerpt?.available
                          ? excerpt.chapter ?? claim.chapter
                          : claim.chapter;
                        const verifiedPage = excerpt?.available ? excerpt.page ?? claim.page : claim.page;

                        return (
                          <div
                            key={claim.chunk_id}
                            className="rounded-xl border"
                            style={{
                              borderColor: "var(--border-subtle)",
                              background: "var(--bg-elevated)",
                            }}
                          >
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedClaims((prev) => ({ ...prev, [key]: !expanded }))
                              }
                              className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left"
                            >
                              <div className="min-w-0">
                                <div className="flex flex-wrap items-center gap-1.5 font-semibold">
                                  <span>
                                    {verifiedBook}
                                    {verifiedChapter ? ` · ${verifiedChapter}` : ""} · p.
                                    {verifiedPage}
                                  </span>
                                  {excerpt?.available ? (
                                    <span
                                      className="rounded px-1.5 py-0.5 text-[10px] font-semibold"
                                      style={{
                                        background: "var(--positive-soft)",
                                        color: "var(--positive)",
                                      }}
                                    >
                                      原文已核验
                                    </span>
                                  ) : (
                                    <span
                                      className="rounded px-1.5 py-0.5 text-[10px] font-semibold"
                                      style={{
                                        background: "var(--warning-soft)",
                                        color: "var(--warning)",
                                      }}
                                    >
                                      {isChunkLoading ? "核验原文中…" : "仅显示摘要（原文不可用）"}
                                    </span>
                                  )}
                                </div>
                                <div
                                  className="font-mono text-[10px]"
                                  style={{ color: "var(--text-muted)" }}
                                >
                                  chunk_id: {claim.chunk_id}
                                  {excerpt?.citation ? ` · ${excerpt.citation}` : ""}
                                </div>
                              </div>
                              {expanded ? (
                                <ChevronDown className="h-4 w-4 shrink-0" />
                              ) : (
                                <ChevronRight className="h-4 w-4 shrink-0" />
                              )}
                            </button>
                            {expanded && (
                              <div
                                className="space-y-2.5 border-t px-3 py-2.5"
                                style={{
                                  borderColor: "var(--border-subtle)",
                                  color: "var(--text-secondary)",
                                }}
                              >
                                {excerpt?.available && excerpt.raw_text ? (
                                  <div
                                    className="rounded-lg border p-2.5"
                                    style={{
                                      background: "var(--bg-surface)",
                                      borderColor:
                                        "color-mix(in srgb, var(--positive) 35%, transparent)",
                                    }}
                                  >
                                    <div
                                      className="mb-1 text-[10px] font-semibold uppercase tracking-wide"
                                      style={{ color: "var(--positive)" }}
                                    >
                                      书籍原文摘录（p.{verifiedPage}，含公式）
                                    </div>
                                    <RichFormulaText
                                      text={excerpt.raw_text}
                                      className="text-xs"
                                    />
                                  </div>
                                ) : (
                                  <div
                                    className="rounded-lg border px-2.5 py-1.5 text-[11px]"
                                    style={{
                                      background: "var(--warning-soft)",
                                      borderColor:
                                        "color-mix(in srgb, var(--warning) 35%, transparent)",
                                      color: "var(--warning)",
                                    }}
                                  >
                                    {isChunkLoading
                                      ? "正在按 chunk_id 检索书籍原文与公式…"
                                      : `原文索引不可用（${
                                          excerpt?.unavailable_reason ?? "本地 RAG 索引未就绪"
                                        }），下方展示的是研究员转述摘要而非原书原文。`}
                                  </div>
                                )}

                                <div>
                                  <div
                                    className="mb-0.5 text-[10px] font-semibold uppercase tracking-wide"
                                    style={{ color: "var(--text-muted)" }}
                                  >
                                    {excerpt?.available
                                      ? "研究员转述摘要（source_claim.summary）"
                                      : "研究员转述摘要（非原书原文）"}
                                  </div>
                                  <p className="leading-relaxed">{claim.summary}</p>
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}

                    {nodeDetail.rag_citations.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {nodeDetail.rag_citations.map((cit, idx) => (
                          <span
                            key={idx}
                            className="rounded px-2 py-0.5 font-mono text-[11px]"
                            style={{ background: "var(--bg-subtle)", color: "var(--text-muted)" }}
                          >
                            [{idx + 1}] {cit}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}

              {drawerTab === "critic" && (
                <div className="space-y-3">
                  {nodeDetail.critic_review ? (
                    <>
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="rounded-full px-2.5 py-0.5 text-xs font-semibold"
                          style={{
                            background:
                              nodeDetail.critic_review.decision === "APPROVE"
                                ? "var(--positive-soft)"
                                : "var(--negative-soft)",
                            color:
                              nodeDetail.critic_review.decision === "APPROVE"
                                ? "var(--positive)"
                                : "var(--negative)",
                          }}
                        >
                          {nodeDetail.critic_review.decision}
                        </span>
                        <span
                          className="rounded-md px-2 py-0.5 font-mono text-[11px]"
                          style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
                        >
                          驳回类别：
                          {REJECT_REASON_LABELS[nodeDetail.critic_review.reject_reason_category]}
                        </span>
                      </div>

                      <div
                        className="rounded-xl border p-3.5"
                        style={{
                          background: "var(--bg-elevated)",
                          borderColor: "var(--border-subtle)",
                        }}
                      >
                        <div className="mb-1 font-semibold">
                          Layer 1 · 锚点忠实度核查（grounding_feedback）
                        </div>
                        <p className="leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                          {nodeDetail.critic_review.grounding_feedback}
                        </p>
                      </div>

                      <div
                        className="rounded-xl border p-3.5"
                        style={{
                          background: "var(--bg-elevated)",
                          borderColor: "var(--border-subtle)",
                        }}
                      >
                        <div className="mb-1 font-semibold">
                          Layer 2 · 创新度与金融逻辑审查（extension_feedback）
                        </div>
                        <p className="leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                          {nodeDetail.critic_review.extension_feedback}
                        </p>
                      </div>

                      {nodeDetail.critic_review.actionable_suggestions.length > 0 && (
                        <div
                          className="rounded-xl border p-3.5"
                          style={{ borderColor: "var(--border-subtle)" }}
                        >
                          <div className="mb-1.5 font-semibold">可执行修改建议</div>
                          <ul className="list-disc space-y-1 pl-4">
                            {nodeDetail.critic_review.actionable_suggestions.map((s, idx) => (
                              <li key={idx}>{s}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  ) : (
                    <p style={{ color: "var(--text-muted)" }}>该节点尚无 Critic 审查记录。</p>
                  )}
                </div>
              )}

              {drawerTab === "code" && (
                <div className="space-y-3">
                  <CodeDiffViewer code={nodeDetail.code} diff={nodeDetail.code_diff} />

                  {nodeDetail.sandbox_report && (
                    <div
                      className="rounded-xl border p-3.5 space-y-2"
                      style={{
                        background: "var(--bg-elevated)",
                        borderColor: nodeDetail.sandbox_report.passed
                          ? "var(--border-subtle)"
                          : "var(--negative)",
                      }}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">沙箱双层防未来函数体检</span>
                        <span
                          className="rounded-full px-2 py-0.5 text-[11px] font-semibold"
                          style={{
                            background: nodeDetail.sandbox_report.passed
                              ? "var(--positive-soft)"
                              : "var(--negative-soft)",
                            color: nodeDetail.sandbox_report.passed
                              ? "var(--positive)"
                              : "var(--negative)",
                          }}
                        >
                          {nodeDetail.sandbox_report.passed ? "PASS" : "FAIL"} ·{" "}
                          {nodeDetail.sandbox_report.runtime_seconds.toFixed(2)}s
                        </span>
                      </div>

                      {nodeDetail.sandbox_report.error_message && (
                        <div
                          className="rounded-lg p-2.5 font-mono text-[11px]"
                          style={{
                            background: "var(--negative-soft)",
                            color: "var(--negative)",
                          }}
                        >
                          [{nodeDetail.sandbox_report.error_type ?? "Error"}]{" "}
                          {nodeDetail.sandbox_report.error_message}
                        </div>
                      )}

                      {nodeDetail.sandbox_report.ast_metrics && (
                        <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                          <span>AST 节点: {nodeDetail.sandbox_report.ast_metrics.ast_nodes}</span>
                          <span>最大深度: {nodeDetail.sandbox_report.ast_metrics.max_depth}</span>
                          <span>常量数: {nodeDetail.sandbox_report.ast_metrics.num_constants}</span>
                          <span>
                            仅常量变更:{" "}
                            {nodeDetail.sandbox_report.ast_metrics.constant_only_change ? "是" : "否"}
                          </span>
                        </div>
                      )}

                      {nodeDetail.sandbox_report.dynamic_check && (
                        <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                          动态截断校验:{" "}
                          {nodeDetail.sandbox_report.dynamic_check.truncation_passed ? "✓" : "✗"} ·
                          未来扰动校验:{" "}
                          {nodeDetail.sandbox_report.dynamic_check.perturbation_passed ? "✓" : "✗"}
                          {nodeDetail.sandbox_report.dynamic_check.first_divergent_date && (
                            <span style={{ color: "var(--negative)" }}>
                              {" "}
                              （首个前视偏差日：
                              {nodeDetail.sandbox_report.dynamic_check.first_divergent_date}）
                            </span>
                          )}
                        </div>
                      )}

                      {nodeDetail.sandbox_report.health_check && (
                        <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                          有效覆盖率: {fmtPct(nodeDetail.sandbox_report.health_check.coverage, 1)} ·
                          最小截面标准差:{" "}
                          {nodeDetail.sandbox_report.health_check.min_cross_sectional_std.toExponential(
                            2,
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {drawerTab === "novelty" && (
                <div className="space-y-3">
                  {(() => {
                    const novelty = nodeDetail.novelty_metrics ?? nodeDetail.diagnosis?.novelty;
                    return novelty ? (
                      <div className="grid grid-cols-3 gap-2.5">
                        <div
                          className="rounded-xl border p-3"
                          style={{
                            background: "var(--bg-elevated)",
                            borderColor: "var(--border-subtle)",
                          }}
                        >
                          <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                            池内最大相关性
                          </div>
                          <div className="mt-1 font-mono text-base font-bold">
                            {fmtNum(novelty.max_pool_corr, 3)}
                          </div>
                          <div className="truncate font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                            {novelty.most_similar_factor_id ?? "—"}
                          </div>
                        </div>

                        <div
                          className="rounded-xl border p-3"
                          style={{
                            background: "var(--bg-elevated)",
                            borderColor: "var(--border-subtle)",
                          }}
                        >
                          <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                            Alpha158 相关性
                          </div>
                          <div className="mt-1 font-mono text-base font-bold">
                            {fmtNum(novelty.max_corr_alpha158, 3)}
                          </div>
                          <div className="truncate font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                            {novelty.most_similar_alpha158 ?? "—"}
                          </div>
                        </div>

                        <div
                          className="rounded-xl border p-3"
                          style={{
                            background: "var(--bg-elevated)",
                            borderColor: "var(--border-subtle)",
                          }}
                        >
                          <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                            原式 AST 距离
                          </div>
                          <div className="mt-1 font-mono text-base font-bold">
                            {novelty.ast_dist_to_source ?? "—"}
                          </div>
                          <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                            结构原创度
                          </div>
                        </div>
                      </div>
                    ) : (
                      <p style={{ color: "var(--text-muted)" }}>该节点尚无原创度指标。</p>
                    );
                  })()}

                  {nodeDetail.diagnosis ? (
                    <div
                      className="rounded-xl border p-3.5 space-y-3"
                      style={{
                        background: "var(--bg-elevated)",
                        borderColor: "var(--border-subtle)",
                      }}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">6 维诊断速览</span>
                        <span className="font-mono font-bold" style={{ color: "var(--accent-text)" }}>
                          Fitness = {fmtNum(nodeDetail.diagnosis.fitness.total_score, 3)}
                        </span>
                      </div>

                      {nodeDetail.diagnosis.summary && (
                        <p className="leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                          {nodeDetail.diagnosis.summary}
                        </p>
                      )}

                      <div className="flex flex-wrap gap-1.5">
                        {nodeDetail.diagnosis.decay_symptoms.map((s) => (
                          <SymptomBadge key={s} symptom={s} />
                        ))}
                      </div>

                      <button
                        type="button"
                        onClick={() =>
                          onJumpToDiagnosis(
                            nodeDetail.node_id,
                            nodeDetail.base_node_id ?? nodeDetail.parent_id,
                          )
                        }
                        className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold text-white transition-opacity hover:opacity-90"
                        style={{ background: "var(--accent)" }}
                      >
                        <Activity className="h-3.5 w-3.5" />
                        在 6 维衰减诊断中深度分析（含父节点对比）
                      </button>
                    </div>
                  ) : (
                    <p style={{ color: "var(--text-muted)" }}>
                      该节点未进入 6 维诊断阶段（不消耗评估预算）。
                    </p>
                  )}
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
