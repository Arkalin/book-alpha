import json
from pathlib import Path

import pytest
from scripts.evaluate_test import main
from tests.data.sample import make_sample

from bookalpha.backtest import evaluation
from bookalpha.config import load_experiment_config, save_config_snapshot
from bookalpha.data.loader import prepare_qlib_dataset
from bookalpha.schemas import BacktestSummary, RunManifest, SynthesisMode
from bookalpha.testing import factors


def _run(tmp_path: Path):
    run = tmp_path / "runs" / "integration"
    run.mkdir(parents=True)
    fixture = Path("tests/fixtures/runs/demo")
    m = RunManifest.model_validate_json((fixture / "manifest.json").read_bytes())
    m.exp_id = run.name
    m.is_mock = False
    (run / "manifest.json").write_text(m.model_dump_json(), encoding="utf-8")
    (run / "evolution_tree.jsonl").write_bytes((fixture / "evolution_tree.jsonl").read_bytes())
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path / "data")
    cfg.backtest.synthesis.lgbm_params.update(
        num_boost_round=6,
        early_stopping_rounds=3,
        min_data_in_leaf=2,
    )
    return run, cfg


def test_unfrozen_and_mock_runs_cannot_open_test(tmp_path):
    run, cfg = _run(tmp_path)
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    with pytest.raises(ValueError, match="config_frozen"):
        evaluation.evaluate_run(run, ["csi300"])
    path = run / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["is_mock"] = True
    path.write_text(json.dumps(manifest))
    assert main(["--runs-dir", str(run.parent)]) == 1
    assert not (run / "test_evaluation.sqlite3").exists()


def test_two_universe_evaluation_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("qlib")
    run, cfg = _run(tmp_path)
    cfg.config_frozen = True
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    prepare_qlib_dataset(cfg.base)
    # Substitute only the upstream M3 service. The data, synthesis, exchange and CLI are real.
    monkeypatch.setattr(evaluation, "execute_factor_in_sandbox", factors.execute_factor_in_sandbox)
    args = ["--runs-dir", str(run.parent), "--exp-id", run.name]
    assert main(args) == 0
    paths = list((run / "backtest").glob("*.json"))
    assert len(paths) == 2 * len(SynthesisMode)
    reports = [BacktestSummary.model_validate_json(path.read_bytes()) for path in paths]
    for result in reports:
        assert result.metadata["fit_universe"] == "csi300"
        assert result.test is not None and len(result.daily) == 90
        assert result.robustness.total_evaluated == 2
        assert result.robustness.accepted_count == 1
        assert result.robustness.bh_fdr_significant_ratio is not None
    for mode in SynthesisMode:
        primary, transfer = [rep for rep in reports if rep.synthesis_mode == mode]
        assert primary.feature_importance == transfer.feature_importance
    monkeypatch.setattr(evaluation, "_backtests", lambda *args: pytest.fail("Reopened Test"))
    paths[0].unlink()
    assert main(args) == 0 and paths[0].exists()
    cfg.base.random_seed += 1
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    assert main(args) == 1
