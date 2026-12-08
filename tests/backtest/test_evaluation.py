import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from scripts.evaluate_test import main
from tests.data.sample import make_sample

from bookalpha.backtest import evaluation
from bookalpha.config import load_experiment_config, save_config_snapshot
from bookalpha.data.loader import prepare_qlib_dataset
from bookalpha.schemas import BacktestSummary, PeriodMetrics, RunManifest, SplitMode, SynthesisMode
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


@pytest.mark.parametrize("universes", [("csi500", "csi300"), ("csi500",)])
def test_transfer_evaluation_and_replay(tmp_path, monkeypatch, universes):
    pytest.importorskip("qlib")
    run, cfg = _run(tmp_path)
    cfg.config_frozen = True
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    # Make transfer membership different on the synthetic Test sample and freeze the sign.
    membership_path = Path(cfg.base.paths.data_dir) / "raw_market" / "constituents.csv"
    membership = pd.read_csv(membership_path)
    membership.loc[
        membership.universe.eq("csi500") & membership.instrument.eq("SH600001"), "end_date"
    ] = cfg.base.splits.valid.end_date.isoformat()
    membership.to_csv(membership_path, index=False)
    nodes_path = run / "evolution_tree.jsonl"
    nodes = [json.loads(line) for line in nodes_path.read_text().splitlines()]
    accepted = next(node for node in nodes if node["status"] == "ACCEPTED")
    accepted["diagnosis"].update(signal_sign=-1, sign_flipped=True)
    nodes_path.write_text("".join(json.dumps(node) + "\n" for node in nodes))
    prepare_qlib_dataset(cfg.base)
    # Substitute only the upstream M3 service. The data, synthesis, exchange and CLI are real.
    monkeypatch.setattr(evaluation, "execute_factor_in_sandbox", factors.execute_factor_in_sandbox)
    real_labels = evaluation.load_forward_returns
    heldout_ranks = {}

    def capture_labels(config, *, market, universe, horizons, mode=SplitMode.EVOLUTION):
        labels = real_labels(config, market=market, universe=universe, horizons=horizons, mode=mode)
        if mode == SplitMode.TEST:
            signed = -(market.close - market.vwap) / market.open
            paired = pd.concat({"x": signed, "y": labels[horizons[0]]}, axis=1).dropna()
            daily = [p.x.corr(p.y, method="spearman") for _, p in paired.groupby(level=0)]
            observed = pd.Series(daily, dtype=float).dropna()
            heldout_ranks[universe] = (float(observed.mean()), len(observed))
        return labels

    synthesis_labels = Mock(side_effect=capture_labels)
    monkeypatch.setattr(evaluation, "load_forward_returns", synthesis_labels)
    args = ["--runs-dir", str(run.parent), "--exp-id", run.name, "--universes", *universes]
    assert main(args) == 0
    heldout_calls = [
        call.kwargs["universe"]
        for call in synthesis_labels.call_args_list
        if call.kwargs.get("mode") == SplitMode.TEST
    ]
    assert heldout_calls == ["csi300", "csi500"]
    assert heldout_ranks["csi300"] != heldout_ranks["csi500"]
    paths = list((run / "backtest").glob("*.json"))
    assert len(paths) == len(universes) * len(SynthesisMode)
    reports = [BacktestSummary.model_validate_json(path.read_bytes()) for path in paths]
    for result in reports:
        assert result.metadata["fit_universe"] == "csi300"
        assert result.test is not None and len(result.daily) == 90
        assert result.robustness.total_evaluated == 2
        assert result.robustness.accepted_count == 1
        assert result.robustness.bh_fdr_significant_ratio is not None
        measured = result.metadata["test_factor_rank_ic"]
        assert measured["primary_horizon"] == cfg.base.labels.primary_horizon
        assert list(measured["factors"]) == [accepted["node_id"]]
        metric = measured["factors"][accepted["node_id"]]
        mean, count = heldout_ranks[result.universe]
        assert metric["rank_ic"] == pytest.approx(mean)
        assert metric["trading_days"] == count > 0
        if result.synthesis_mode == SynthesisMode.ROLLING_ICIR:
            assert result.metadata["icir_weight_protocol"] == "daily_matured_primary_rank_icir"
            assert (result.metadata["icir_window"], result.metadata["icir_lag"]) == (120, 6)
    for mode in SynthesisMode:
        results = [rep for rep in reports if rep.synthesis_mode == mode]
        assert {rep.universe for rep in results} == set(universes)
        assert all(rep.feature_importance == results[0].feature_importance for rep in results)
        assert all(
            rep.metadata.get("mean_abs_shap") == results[0].metadata.get("mean_abs_shap")
            for rep in results
        )
    monkeypatch.setattr(evaluation, "_backtests", lambda *args: pytest.fail("Reopened Test"))
    paths[0].unlink()
    assert main(args) == 0 and paths[0].exists()
    cfg.base.random_seed += 1
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    assert main(args) == 1


@pytest.mark.parametrize("completed", [True, False])
def test_legacy_fixed_weight_receipts_preserve_holdout(tmp_path, monkeypatch, completed):
    run, cfg = _run(tmp_path)
    cfg.config_frozen = True
    save_config_snapshot(cfg, run / "config_snapshot.yaml")
    manifest, cfg, nodes = evaluation._load_frozen(run)
    universes = ["csi300"]
    # Persist the pre-protocol digest exactly as the original evaluator did.
    inputs = [
        manifest.model_dump(mode="json"),
        cfg.model_dump(mode="json"),
        [n.model_dump(mode="json") for n in nodes],
        universes,
    ]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    old = BacktestSummary(
        exp_id=run.name,
        universe=universes[0],
        synthesis_mode=SynthesisMode.ROLLING_ICIR,
        train=PeriodMetrics(),
        valid=PeriodMetrics(),
        test=PeriodMetrics(annual_return=0.123),
        metadata={"icir_freeze_date": "2020-03-25"},
    )
    name = "csi300_rolling_icir.json"
    payload = old.model_dump_json()
    database = run / "test_evaluation.sqlite3"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE freeze (id INTEGER PRIMARY KEY, digest TEXT)")
        db.execute("CREATE TABLE reports (name TEXT PRIMARY KEY, payload TEXT)")
        db.execute("INSERT INTO freeze VALUES (1, ?)", (digest,))
        if completed:
            db.execute("INSERT INTO reports VALUES (?, ?)", (name, payload))
    monkeypatch.setattr(evaluation, "_backtests", lambda *args: pytest.fail("Reopened Test"))
    if completed:
        assert evaluation.evaluate_run(run, universes) == 1
        restored = BacktestSummary.model_validate_json((run / "backtest" / name).read_bytes())
        assert restored.metadata.pop("icir_weight_protocol") == "fixed_valid_end_weights"
        assert restored == old
    else:
        with pytest.raises(ValueError, match="fixed Test weights"):
            evaluation.evaluate_run(run, universes)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT digest FROM freeze").fetchall() == [(digest,)]
        assert db.execute("SELECT payload FROM reports").fetchall() == (
            [(payload,)] if completed else []
        )
