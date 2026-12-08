import { Check, Columns2, Copy, List } from "lucide-react";
import { useMemo, useState } from "react";

interface CodeDiffViewerProps {
  code: string | null;
  diff: string | null;
}

interface DiffRow {
  leftLine: string;
  rightLine: string;
  leftType: "context" | "removed" | "empty" | "meta";
  rightType: "context" | "added" | "empty" | "meta";
}

function parseSplitDiff(diffText: string): DiffRow[] {
  const rows: DiffRow[] = [];
  const lines = diffText.replace(/\r\n/g, "\n").split("\n");
  let idx = 0;

  while (idx < lines.length) {
    const line = lines[idx];
    if (line.startsWith("---") || line.startsWith("+++") || line.startsWith("@@")) {
      rows.push({
        leftLine: line,
        rightLine: line,
        leftType: "meta",
        rightType: "meta",
      });
      idx += 1;
      continue;
    }

    if (line.startsWith("-")) {
      const removed: string[] = [];
      const added: string[] = [];
      while (idx < lines.length && lines[idx].startsWith("-")) {
        removed.push(lines[idx].slice(1));
        idx += 1;
      }
      while (idx < lines.length && lines[idx].startsWith("+")) {
        added.push(lines[idx].slice(1));
        idx += 1;
      }
      const pairCount = Math.max(removed.length, added.length);
      for (let i = 0; i < pairCount; i += 1) {
        rows.push({
          leftLine: removed[i] ?? "",
          rightLine: added[i] ?? "",
          leftType: i < removed.length ? "removed" : "empty",
          rightType: i < added.length ? "added" : "empty",
        });
      }
      continue;
    }

    if (line.startsWith("+")) {
      rows.push({
        leftLine: "",
        rightLine: line.slice(1),
        leftType: "empty",
        rightType: "added",
      });
      idx += 1;
      continue;
    }

    const content = line.startsWith(" ") ? line.slice(1) : line;
    rows.push({
      leftLine: content,
      rightLine: content,
      leftType: "context",
      rightType: "context",
    });
    idx += 1;
  }

  return rows;
}

export function CodeDiffViewer({ code, diff }: CodeDiffViewerProps) {
  const [mode, setMode] = useState<"code" | "unified" | "split">(diff ? "unified" : "code");
  const [copied, setCopied] = useState(false);

  const splitRows = useMemo(() => (diff ? parseSplitDiff(diff) : []), [diff]);

  const handleCopy = async () => {
    const text = mode === "code" ? (code ?? "") : (diff ?? code ?? "");
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard may be unavailable in non-HTTPS contexts.
    }
  };

  return (
    <div
      className="overflow-hidden rounded-lg border"
      style={{ borderColor: "var(--border-subtle)", background: "var(--bg-elevated)" }}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2 text-xs"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setMode("code")}
            className="rounded px-2 py-1 font-medium transition-colors"
            style={{
              background: mode === "code" ? "var(--accent-soft)" : "transparent",
              color: mode === "code" ? "var(--accent-text)" : "var(--text-muted)",
            }}
          >
            完整代码
          </button>
          {diff && (
            <>
              <button
                type="button"
                onClick={() => setMode("unified")}
                className="inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition-colors"
                style={{
                  background: mode === "unified" ? "var(--accent-soft)" : "transparent",
                  color: mode === "unified" ? "var(--accent-text)" : "var(--text-muted)",
                }}
              >
                <List className="h-3.5 w-3.5" />
                行内 Diff
              </button>
              <button
                type="button"
                onClick={() => setMode("split")}
                className="inline-flex items-center gap-1 rounded px-2 py-1 font-medium transition-colors"
                style={{
                  background: mode === "split" ? "var(--accent-soft)" : "transparent",
                  color: mode === "split" ? "var(--accent-text)" : "var(--text-muted)",
                }}
              >
                <Columns2 className="h-3.5 w-3.5" />
                分栏 Diff
              </button>
            </>
          )}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-2 py-1 text-xs transition-colors hover:opacity-80"
          style={{ color: "var(--text-muted)" }}
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? "已复制" : "复制"}
        </button>
      </div>

      {mode === "code" && (
        <pre className="max-h-72 overflow-auto p-3 text-xs leading-relaxed font-mono">
          {code ? (
            code.split("\n").map((line, index) => (
              <div key={index} className="flex gap-3">
                <span
                  className="w-6 shrink-0 select-none text-right opacity-50"
                  style={{ color: "var(--text-muted)" }}
                >
                  {index + 1}
                </span>
                <span className="whitespace-pre">{line}</span>
              </div>
            ))
          ) : (
            <span style={{ color: "var(--text-muted)" }}>当前节点尚未生成因子代码。</span>
          )}
        </pre>
      )}

      {mode === "unified" && diff && (
        <pre className="max-h-72 overflow-auto p-3 text-xs leading-relaxed font-mono">
          {diff.replace(/\r\n/g, "\n").split("\n").map((line, index) => {
            const isAdd = line.startsWith("+") && !line.startsWith("+++");
            const isDel = line.startsWith("-") && !line.startsWith("---");
            const isMeta =
              line.startsWith("@@") || line.startsWith("---") || line.startsWith("+++");
            return (
              <div
                key={index}
                className="px-2 whitespace-pre"
                style={{
                  background: isAdd
                    ? "var(--positive-soft)"
                    : isDel
                      ? "var(--negative-soft)"
                      : isMeta
                        ? "var(--bg-subtle)"
                        : "transparent",
                  color: isAdd
                    ? "var(--positive)"
                    : isDel
                      ? "var(--negative)"
                      : isMeta
                        ? "var(--accent-text)"
                        : "var(--text-primary)",
                }}
              >
                {line || " "}
              </div>
            );
          })}
        </pre>
      )}

      {mode === "split" && diff && (
        <div className="max-h-72 overflow-auto text-xs font-mono">
          <div className="grid grid-cols-2 divide-x" style={{ borderColor: "var(--border-subtle)" }}>
            <div
              className="border-b px-3 py-1 text-[11px] font-sans font-medium"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
            >
              基准版本 (Before)
            </div>
            <div
              className="border-b px-3 py-1 text-[11px] font-sans font-medium"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
            >
              当前版本 (After)
            </div>
          </div>
          {splitRows.map((row, index) => (
            <div
              key={index}
              className="grid grid-cols-2 divide-x leading-relaxed"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div
                className="overflow-x-auto px-3 py-0.5 whitespace-pre"
                style={{
                  background:
                    row.leftType === "removed"
                      ? "var(--negative-soft)"
                      : row.leftType === "meta"
                        ? "var(--bg-subtle)"
                        : "transparent",
                  color:
                    row.leftType === "removed"
                      ? "var(--negative)"
                      : row.leftType === "meta"
                        ? "var(--accent-text)"
                        : "var(--text-primary)",
                }}
              >
                {row.leftLine || " "}
              </div>
              <div
                className="overflow-x-auto px-3 py-0.5 whitespace-pre"
                style={{
                  background:
                    row.rightType === "added"
                      ? "var(--positive-soft)"
                      : row.rightType === "meta"
                        ? "var(--bg-subtle)"
                        : "transparent",
                  color:
                    row.rightType === "added"
                      ? "var(--positive)"
                      : row.rightType === "meta"
                        ? "var(--accent-text)"
                        : "var(--text-primary)",
                }}
              >
                {row.rightLine || " "}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
