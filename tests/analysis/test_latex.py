"""Compile a matrix-sized report when a TeX installation is available."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from bookalpha.analysis.export import export
from bookalpha.analysis.matrix import GROUPS
from bookalpha.schemas import SynthesisMode

DEMO = Path("tests/fixtures/runs/demo")


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="requires pdflatex, array and longtable")
def test_full_matrix_fits_article_pages(tmp_path):
    runs = tmp_path / "runs"
    node = json.loads((DEMO / "evolution_tree.jsonl").read_text().splitlines()[-1])
    node["creative_extension"]["formula_latex"] = r"\operatorname{rank}_{t}(close/high)&x^2%~$#"
    node["rag_citations"].append("Methods_" + "X" * 80)
    for group in GROUPS:
        folder = runs / group
        (folder / "backtest").mkdir(parents=True)
        manifest = json.loads((DEMO / "manifest.json").read_text())
        manifest.update(exp_id=group, ablation_name=group, evaluated=50, budget=50)
        (folder / "manifest.json").write_text(json.dumps(manifest))
        (folder / "usage.json").write_text(json.dumps({"exp_id": group}))
        (folder / "evolution_tree.jsonl").write_text(
            "\n".join(json.dumps(dict(node, node_id=f"{group}-node-{i}")) for i in range(50))
        )
        for pool in ("csi300", "csi500"):
            for mode in SynthesisMode:
                bt = json.loads((DEMO / "backtest/csi300_equal_weight.json").read_text())
                bt.update(exp_id=group, universe=pool, synthesis_mode=mode.value, test=bt["valid"])
                (folder / "backtest" / f"{pool}_{mode.value}.json").write_text(json.dumps(bt))

    out = tmp_path / "report"
    export(runs, out, mock_only=True, plot=False, pptx=False)
    (out / "article.tex").write_text(
        r"\documentclass[a4paper]{article}\usepackage{array,longtable}"
        r"\begin{document}\input{tables.tex}\end{document}"
    )
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=batchmode", "-halt-on-error", "article.tex"],
            cwd=out,
            check=True,
        )
    log = (out / "article.log").read_text()
    assert "Overfull" not in log, "\n".join(line for line in log.splitlines() if "Overfull" in line)
    assert "Missing character" not in log
    pages = re.search(r"Output written on article\.pdf \((\d+) pages", log)
    assert pages and int(pages[1]) > 1
