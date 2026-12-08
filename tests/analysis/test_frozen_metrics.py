"""Roll up stored Test evidence without reading prices or inferring from portfolio results."""

import csv
import json
import shutil
from pathlib import Path

from scripts.export_report import main

from bookalpha.analysis.report import collect

RUN = Path("tests/fixtures/runs/demo")


def test_legacy_report_does_not_infer_factor_rank_ic(tmp_path):
    runs = tmp_path / "runs"
    root = runs / "demo"
    shutil.copytree(RUN, root)
    file = root / "backtest/csi300_alpha158_incremental.json"
    summary = json.loads(file.read_text())
    summary.update(test={"rank_ic": 0.9})
    file.write_text(json.dumps(summary))
    out = tmp_path / "report"
    assert main(["--runs-dir", str(runs), "--out-dir", str(out), "--mock-only"]) == 0
    with (out / "test-derivations.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert {r["universe"] for r in rows} == {"csi300", "csi500"}
    assert all(not r["n_factors"] and not r["mean_test_rank_ic"] for r in rows)


def test_report_uses_frozen_factor_metrics_without_double_counting(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(RUN, root)
    source = root / "backtest/csi300_alpha158_incremental.json"
    report = json.loads(source.read_text())
    report.update(test={"rank_ic": 0.9}, feature_importance={"scaled": 2.0, "A0": 3.0})
    report["metadata"].update(
        fit_universe="csi300",
        auto_gain_ranks={"scaled": 2},
        auto_gain_share=0.4,
        mean_abs_shap={"scaled": 0.03, "A0": 0.01},
        auto_shap_ranks={"scaled": 1},
        auto_shap_share=0.75,
        shap_sample={"split": "valid", "sample_rows": 40},
    )
    for universe, modes, factor_rank in (
        ("csi300", ("alpha158_incremental", "lightgbm"), 0.12),
        ("csi500", ("alpha158_incremental",), -0.08),
    ):
        report["metadata"]["test_factor_rank_ic"] = {
            "primary_horizon": 5,
            "factors": {"scaled": {"rank_ic": factor_rank, "trading_days": 40}},
        }
        for mode in modes:
            file = root / "backtest" / f"{universe}_{mode}.json"
            file.write_text(json.dumps(dict(report, universe=universe, synthesis_mode=mode)))

    analysis = collect(tmp_path, True)
    by_type = {
        (r["type"], r["universe"]): (r["n_factors"], r["mean_test_rank_ic"])
        for r in analysis.tables["Test derivations"]
    }
    assert by_type["structural_twist", "csi300"] == (1, 0.12)
    assert by_type["structural_twist", "csi500"] == (1, -0.08)
    assert by_type["proxy_adaptation", "csi300"] == (0, None)
    assert {row["node"] for row in analysis.tables["Test factors"]} == {"scaled"}
    assert {row["trading_days"] for row in analysis.tables["Test factors"]} == {40}
    model = next(row for row in analysis.tables["Model importance"] if row["universe"] == "csi300")
    assert (model["auto_gain_share"], model["auto_shap_share"], model["shap_split"]) == (
        0.4,
        0.75,
        "valid",
    )
    (factor,) = [
        row
        for row in analysis.tables["Auto factor importance"]
        if row["universe"] == "csi300" and row["synthesis"] == "alpha158_incremental"
    ]
    assert (factor["gain_rank"], factor["mean_abs_shap"], factor["shap_rank"]) == (2, 0.03, 1)
