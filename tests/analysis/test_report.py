import csv
import json
import shutil
from pathlib import Path

import pytest
from scripts.export_report import main

from bookalpha.analysis.report import collect

RUNS = Path("tests/fixtures/runs")


def test_preview_bundle(tmp_path):
    out = tmp_path / "report"
    args = ["--runs-dir", str(RUNS), "--out-dir", str(out)]
    assert main(args) == 1
    assert not out.exists()
    assert main([*args, "--mock-only"]) == 0

    def rows(table):
        with (out / f"{table}.csv").open() as f:
            return list(csv.DictReader(f))

    (summary,) = rows("experiments")
    assert (
        summary["scope"],
        summary["candidates"],
        summary["evaluated"],
        summary["acceptance"],
    ) == ("MOCK PREVIEW", "3", "2", "0.5")
    derivations = {r["type"]: r for r in rows("derivations")}
    assert derivations["proxy_adaptation"]["evaluated"] == "1"
    assert derivations["structural_twist"]["accepted"] == "1"
    assert all(not r["rank_ic"] for r in rows("performance") if r["split"] == "test")
    assert all(r["test_present"] == "False" for r in rows("coverage"))
    scaled = next(row for row in rows("cases") if row["node"] == "scaled")
    assert scaled["sources"] == "Synthetic Notes, p. 1 [idea-1]"
    assert scaled["rag_citations"] == "Synthetic Notes, p. 1; Synthetic Methods, p. 2"
    assert "Synthetic Methods, p. 2" in (out / "slides.md").read_text()
    assert "Temporary price pressure" in (out / "slides.md").read_text()
    assert "MOCK PREVIEW" in (out / "tables.tex").read_text()
    assert main([*args, "--mock-only"]) == 1


def test_cross_pool_sealed_artifact_and_stress_window(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(RUNS / "demo", root)
    target = root / "backtest/csi500_equal_weight.json"
    summary = json.loads((root / "backtest/csi300_equal_weight.json").read_text())
    summary.update(universe="csi500", test={"rank_ic": 0.03})
    last = summary["daily"][-1]
    summary["daily"] += [
        dict(last, trading_date="2024-09-02", split="test", excess_return=0.02),
        dict(last, trading_date="2024-09-03", split="test", excess_return=-0.01),
    ]
    target.write_text(json.dumps(summary))
    analysis = collect(tmp_path, True)
    (stress,) = [
        r
        for r in analysis.tables["Stress windows"]
        if r["universe"] == "csi500" and r["window"] == "september-2024"
    ]
    assert (stress["observations"], stress["mean_daily_excess"]) == (2, 0.005)
    (perf,) = [
        r
        for r in analysis.tables["Performance"]
        if r["universe"] == "csi500" and r["split"] == "test"
    ]
    assert perf["rank_ic"] == 0.03
    summary["exp_id"] = "unrelated"
    target.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="inconsistent backtest"):
        collect(tmp_path, True)


def test_duplicate_candidate_rejected(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(RUNS / "demo", root)
    tree = root / "evolution_tree.jsonl"
    tree.write_text(tree.read_text() + tree.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="duplicate nodes"):
        collect(tmp_path, True)


def test_unpriced_api_usage_is_not_reported_as_free(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(RUNS / "demo", root)
    path = root / "usage.json"
    usage = json.loads(path.read_text())
    usage.update(total_requests=4, total_estimated_cost_usd=0)
    path.write_text(json.dumps(usage))
    assert collect(tmp_path, True).tables["Experiments"][0]["total_estimated_cost_usd"] is None
