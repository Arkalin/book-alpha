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
