"""Render one self-contained analysis bundle in a new directory."""

from __future__ import annotations

import csv
import re
import subprocess
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from .report import Analysis, Row, collect


def display(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def markdown(value: object) -> str:
    return re.sub(r"([\\|\x60*_\[\]<>!])", r"\\\1", " ".join(display(value).splitlines()))


def latex(value: object) -> str:
    escapes = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(
        escapes.get(c, "\\" + c if c in "&%$#_{}" else c)
        for c in " ".join(display(value).splitlines())
    )


def md_table(rows: list[Row]) -> str:
    columns = list(rows[0])
    lines = [
        columns,
        ["---"] * len(columns),
        *[[markdown(row[key]) for key in columns] for row in rows],
    ]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def figures(out: Path, analysis: Analysis, scope: str) -> list[str]:
    # Matplotlib is optional; base-only installations can export every table.
    try:
        figure = import_module("matplotlib.figure").Figure
    except ImportError as exc:
        raise ValueError("Install bookalpha[report] to use --figures") from exc
    images = []
    for index, bt in enumerate(analysis.backtests):
        for split in ("train", "valid", "test"):
            pts = [point for point in bt.daily if point.split == split]
            if not pts:
                continue
            fig = figure(figsize=(8, 4), layout="constrained")
            ax = fig.subplots()
            dates = [p.trading_date for p in pts]
            ax.plot(dates, [p.nav for p in pts], label="Portfolio")
            ax.plot(dates, [p.benchmark_nav for p in pts], label="Benchmark")
            ax.set(
                title=f"{scope} | {bt.exp_id} | {bt.universe} | {bt.synthesis_mode.value}",
                xlabel=f"Trading date ({split})",
                ylabel="NAV",
            )
            ax.legend()
            fig.autofmt_xdate()
            name = f"nav-{index}-{split}.png"
            fig.savefig(out / name)
            images.append(name)
    for metric in ("max_corr_alpha158", "ast_dist_to_source"):
        fig = figure(figsize=(7, 4), layout="constrained")
        ax = fig.subplots()
        rows = analysis.tables["Originality"]
        for group in sorted({str(r["group"]) for r in rows}):
            values = sorted(
                float(v)
                for r in rows
                if r["group"] == group and isinstance(v := r[metric], (float, int))
            )
            if values:
                ax.step(
                    [values[0], *values],
                    [i / len(values) for i in range(len(values) + 1)],
                    where="post",
                    label=f"{group} (n={len(values)})",
                )
        if ax.lines:
            ax.set(title=scope, xlabel=metric, ylabel="Cumulative fraction")
            ax.legend()
            name = f"{metric}.png"
            fig.savefig(out / name)
            images.append(name)
    return images


def render(out: Path, analysis: Analysis, scope: str, plot: bool, pptx: bool) -> None:
    sections = [f"# BookAlpha · {scope}", "N/A = unavailable. Ratios use decimal units."]
    slides = [
        f"# BookAlpha · {scope}",
        "## Valid evaluation budgets",
        md_table(
            [
                {k: row[k] for k in ("run", "group", "budget", "evaluated", "accepted")}
                for row in analysis.tables["Experiments"]
            ]
        ),
    ]
    tex = [r"\section*{" + latex(scope) + "}"]
    for title, rows in analysis.tables.items():
        if not rows:
            continue
        keys = list(rows[0])
        sections.extend([f"## {title}", md_table(rows)])
        tex.extend(
            [
                r"\subsection*{" + latex(title) + "}",
                r"\begin{tabular}{" + "l" * len(keys) + "}",
                " & ".join(map(latex, keys)) + r" \\ \hline",
            ]
        )
        tex.extend(" & ".join(latex(row[k]) for k in keys) + r" \\" for row in rows)
        tex.append(r"\end{tabular}")
        with (out / (title.lower().replace(" ", "-") + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=["scope", *keys])
            writer.writeheader()
            writer.writerows({"scope": scope, **row} for row in rows)
    if analysis.excluded:
        sections.extend(["## Excluded runs", ", ".join(map(markdown, analysis.excluded))])
    for row in analysis.tables["Experiments"]:
        exp = row["run"]
        performance = [r for r in analysis.tables.get("Performance", []) if r["run"] == exp]
        slides.extend(
            [
                f"## {markdown(exp)} · portfolio results",
                md_table(
                    [
                        {k: r[k] for k in ("universe", "synthesis", "split", "rank_ic")}
                        for r in performance
                    ]
                )
                if performance
                else "Backtests unavailable.",
            ]
        )
        cases = [r for r in analysis.tables["Cases"] if r["run"] == exp]
        case = next((r for r in cases if r["status"] == "ACCEPTED"), next(iter(cases), None))
        if case:
            slides.extend(
                [
                    f"## {markdown(exp)} · {markdown(case['node'])}",
                    markdown(case["mechanism_or_revision"]),
                    f"Status {markdown(case['status'])}. Valid RankIC "
                    f"{markdown(case['valid_rank_ic'])}.",
                ]
            )
    if plot:
        for name in figures(out, analysis, scope):
            sections.append(f"![{name}]({name})")
    (out / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    (out / "tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (out / "slides.md").write_text("\n\n".join(slides) + "\n", encoding="utf-8")
    if pptx:
        subprocess.run(
            [
                "pandoc",
                "--sandbox",
                "--slide-level=2",
                "-f",
                "markdown-raw_html-raw_tex",
                "slides.md",
                "-o",
                "slides.pptx",
            ],
            cwd=out,
            check=True,
        )


def export(runs: Path, out: Path, *, mock_only: bool, plot: bool, pptx: bool) -> None:
    analysis = collect(runs, mock_only)
    if out.exists():
        raise ValueError(f"{out} exists; choose a new report directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        render(bundle, analysis, "MOCK PREVIEW" if mock_only else "Empirical runs", plot, pptx)
        bundle.rename(out)
