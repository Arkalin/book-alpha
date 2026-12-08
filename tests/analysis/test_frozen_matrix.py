"""Run the real M6 and M1 handoff and receipt logic without reading market data."""

import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import evaluate_test, run_ablations

from bookalpha.analysis.matrix import GROUPS, load_matrix
from bookalpha.backtest import evaluation
from bookalpha.config import load_experiment_config, save_config_snapshot
from bookalpha.schemas import BacktestSummary, PeriodMetrics, RunManifest, SynthesisMode

TREE = Path("tests/fixtures/runs/demo/evolution_tree.jsonl")
RECEIPT = ".m6-frozen-evaluation"
UNIVERSES = ("csi300", "csi500")


@pytest.fixture
def frozen_matrix(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    shutil.copytree("configs", configs)
    runs = tmp_path / "runs"
    for group, config in load_matrix(configs / "ablations", runs, 2).items():
        run = runs / group
        run.mkdir(parents=True)
        config.config_frozen = True
        save_config_snapshot(config, run / "config_snapshot.yaml")
        manifest = RunManifest(
            exp_id=group,
            ablation_name=group,
            budget=2,
            evaluated=2,
            status="completed",
            is_mock=False,
        )
        (run / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        shutil.copy(TREE, run)
    invocations = []

    def delegate(command, *, check):
        assert Path(command[1]).name == "evaluate_test.py"
        assert check is False
        invocations.append(command)
        return SimpleNamespace(returncode=evaluate_test.main(command[2:]))

    monkeypatch.setattr(run_ablations.subprocess, "run", delegate)
    args = [
        "--configs-dir",
        str(configs / "ablations"),
        "--runs-dir",
        str(runs),
        "--budget",
        "2",
        "--evaluate-frozen",
    ]
    return runs, args, invocations


def _reports(manifest, cfg, nodes, universes):
    for universe in universes:
        for mode in SynthesisMode:
            yield BacktestSummary(
                exp_id=manifest.exp_id,
                universe=universe,
                synthesis_mode=mode,
                train=PeriodMetrics(),
                valid=PeriodMetrics(),
                test=PeriodMetrics(rank_ic=0.1),
            )


def _changed_tree(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    node = json.loads(lines[0])
    node["rag_citations"].append("Different evidence")
    return "\n".join([json.dumps(node), *lines[1:]]) + "\n"


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("missing", "evolution_tree.jsonl"),
        ("duplicate", "Duplicate node ID"),
        ("ungated", "no passing diagnosis"),
        ("unconfigured", "unconfigured evaluation universe"),
        ("legacy", "invalid or legacy frozen matrix receipt"),
    ],
)
def test_preflight_rejects_bad_matrix_before_test(
    frozen_matrix, monkeypatch, capsys, problem, error
):
    runs, args, invocations = frozen_matrix
    tree = runs / "no_rag/evolution_tree.jsonl"
    if problem == "missing":
        tree.unlink()
    elif problem == "duplicate":
        tree.write_bytes(TREE.read_bytes() + TREE.read_bytes())
    elif problem == "ungated":
        nodes = [json.loads(line) for line in tree.read_text().splitlines()]
        accepted = next(node for node in nodes if node["status"] == "ACCEPTED")
        accepted["diagnosis"]["gate"]["passed"] = False
        tree.write_text("\n".join(map(json.dumps, nodes)), encoding="utf-8")
    elif problem == "unconfigured":
        base = runs.parent / "configs/base.yaml"
        base.write_text(
            base.read_text().replace('generalization: ["csi500"]', "generalization: []")
        )
        for snapshot in runs.glob("*/config_snapshot.yaml"):
            config = load_experiment_config(snapshot)
            config.base.universe.generalization.clear()
            save_config_snapshot(config, snapshot)
    else:
        (runs / RECEIPT).touch()

    monkeypatch.setattr(evaluation, "_backtests", lambda *args: pytest.fail("Opened Test"))
    assert run_ablations.main(args) == 1
    assert error in capsys.readouterr().err
    assert not invocations
    assert not list(runs.glob("*/test_evaluation.sqlite3"))
    assert (runs / RECEIPT).exists() is (problem == "legacy")


def test_replays_finished_groups_and_resumes_identical_matrix(frozen_matrix, monkeypatch):
    runs, args, _ = frozen_matrix
    calls = Counter()

    def interrupted(manifest, cfg, nodes, universes):
        calls[manifest.exp_id] += 1
        for summary in _reports(manifest, cfg, nodes, universes):
            if manifest.exp_id == "no_diagnosis" and calls[manifest.exp_id] == 1:
                yield summary
                raise OSError("Interrupted during backtest")
            yield summary

    monkeypatch.setattr(evaluation, "_backtests", interrupted)
    assert run_ablations.main(args) == 1
    assert calls == {"full": 1, "no_diagnosis": 1}
    assert not list((runs / "no_diagnosis").glob("backtest/*.json"))
    assert (runs / "no_diagnosis/test_evaluation.sqlite3").exists()
    seal = (runs / RECEIPT).read_bytes()

    pending_tree = runs / "no_rag/evolution_tree.jsonl"
    pending_tree.write_text(_changed_tree(pending_tree), encoding="utf-8")
    assert run_ablations.main(args) == 1
    assert evaluate_test.main(["--runs-dir", str(runs), "--exp-id", "full"]) == 1
    assert calls == {"full": 1, "no_diagnosis": 1}
    shutil.copy(TREE, pending_tree)

    report = runs / "full/backtest/csi300_alpha158_baseline.json"
    original = report.read_bytes()
    report.unlink()
    assert run_ablations.main(args) == 0
    assert report.read_bytes() == original
    assert calls == {"full": 1, "no_diagnosis": 2, "no_evolution": 1, "no_rag": 1}
    assert run_ablations.main(args) == 0
    assert calls == {"full": 1, "no_diagnosis": 2, "no_evolution": 1, "no_rag": 1}
    assert (runs / RECEIPT).read_bytes() == seal
    assert len(list(runs.glob("*/backtest/*.json"))) == len(GROUPS) * len(UNIVERSES) * len(
        SynthesisMode
    )


def test_m1_detects_changes_after_the_m6_handoff(frozen_matrix, monkeypatch):
    runs, args, _ = frozen_matrix
    tree = runs / "no_rag/evolution_tree.jsonl"
    monkeypatch.setattr(evaluation, "_backtests", lambda *args: pytest.fail("Opened Test"))

    def change_then_delegate(command, *, check):
        assert (runs / RECEIPT).exists()
        tree.write_text(_changed_tree(tree), encoding="utf-8")
        return SimpleNamespace(returncode=evaluate_test.main(command[2:]))

    monkeypatch.setattr(run_ablations.subprocess, "run", change_then_delegate)
    assert run_ablations.main(args) == 1
    assert not list(runs.glob("*/test_evaluation.sqlite3"))


@pytest.mark.parametrize("remaining", ["receipt", "reports"])
def test_existing_standalone_test_cannot_authorize_a_matrix(frozen_matrix, monkeypatch, remaining):
    runs, args, invocations = frozen_matrix
    monkeypatch.setattr(evaluation, "_backtests", _reports)
    assert evaluation.evaluate_run(runs / "no_rag", UNIVERSES) > 0
    if remaining == "receipt":
        for report in (runs / "no_rag/backtest").glob("*.json"):
            report.unlink()
    else:
        (runs / "no_rag/test_evaluation.sqlite3").unlink()

    assert run_ablations.main(args) == 1
    assert not invocations
    assert not (runs / RECEIPT).exists()
