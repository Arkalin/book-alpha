import katex from "katex";
import { useMemo } from "react";

interface LatexFormulaProps {
  formula: string;
  displayMode?: boolean;
  className?: string;
}

export function LatexFormula({
  formula,
  displayMode = true,
  className = "",
}: LatexFormulaProps) {
  const rendered = useMemo(() => {
    const trimmed = formula.trim();
    if (!trimmed) {
      return { html: "", failed: true };
    }
    try {
      const html = katex.renderToString(trimmed, {
        displayMode,
        throwOnError: false,
        strict: false,
        output: "html",
      });
      return { html, failed: false };
    } catch {
      return { html: "", failed: true };
    }
  }, [formula, displayMode]);

  if (rendered.failed) {
    return (
      <code
        className={`rounded px-2 py-1 text-xs font-mono ${className}`}
        style={{ background: "var(--bg-subtle)", color: "var(--text-primary)" }}
      >
        {formula || "—"}
      </code>
    );
  }

  return (
    <div
      className={`overflow-x-auto ${className}`}
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
}

interface TextSegment {
  kind: "text" | "inline" | "block";
  content: string;
}

function splitLatexSegments(input: string): TextSegment[] {
  const segments: TextSegment[] = [];
  const pattern = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(input)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ kind: "text", content: input.slice(lastIndex, match.index) });
    }
    if (match[1] !== undefined) {
      segments.push({ kind: "block", content: match[1] });
    } else if (match[2] !== undefined) {
      segments.push({ kind: "inline", content: match[2] });
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < input.length) {
    segments.push({ kind: "text", content: input.slice(lastIndex) });
  }
  return segments;
}

export function RichFormulaText({
  text,
  className = "",
}: {
  text: string;
  className?: string;
}) {
  const segments = useMemo(() => splitLatexSegments(text), [text]);

  return (
    <div className={`space-y-1.5 whitespace-pre-wrap leading-relaxed ${className}`}>
      {segments.map((seg, idx) => {
        if (seg.kind === "text") {
          return <span key={idx}>{seg.content}</span>;
        }
        if (seg.kind === "block") {
          return <LatexFormula key={idx} formula={seg.content} displayMode />;
        }
        try {
          const html = katex.renderToString(seg.content.trim(), {
            displayMode: false,
            throwOnError: false,
            strict: false,
            output: "html",
          });
          return (
            <span
              key={idx}
              className="mx-0.5 inline-block align-middle"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        } catch {
          return (
            <code key={idx} className="font-mono text-[11px]">
              ${seg.content}$
            </code>
          );
        }
      })}
    </div>
  );
}
