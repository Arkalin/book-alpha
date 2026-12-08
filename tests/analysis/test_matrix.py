import os
import runpy
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from scripts.run_ablations import main

from bookalpha.analysis import matrix
from bookalpha.config import save_config_snapshot
from bookalpha.schemas import RunManifest


def persist(cfg, group, status="completed"):
    path = Path(cfg.base.paths.runs_dir) / group
    path.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, path / "config_snapshot.yaml")
    manifest = RunManifest(
        exp_id=group,
        ablation_name=group,
        budget=cfg.evolution.budget,
        evaluated=cfg.evolution.budget if status == "completed" else 1,
        is_mock=False,
        status=status,
    )
    (path / "manifest.json").write_text(manifest.model_dump_json())
    return path


def test_mixed_resume_and_frozen_handoff(tmp_path, monkeypatch):
    configs = Path("configs/ablations")
    groups = matrix.load_matrix(configs, tmp_path, 2)
    persist(groups["full"], "full")
    persist(groups["no_rag"], "no_rag", "paused")
    calls = []

    def producer(cfg, *, exp_id, resume):
        calls.append((exp_id, resume, cfg.evolution.budget))
        return persist(cfg, exp_id)

    monkeypatch.setattr(matrix, "run_evolution_loop", producer)
    args = ["--runs-dir", str(tmp_path), "--budget", "2"]
    assert main([*args, "--evaluate-frozen"]) == 1
    assert main([*args, "--resume"]) == 0
    assert calls == [("no_rag", True, 2), ("no_evolution", False, 2), ("no_diagnosis", False, 2)]
    runner = Mock(return_value=Mock(returncode=7))
    monkeypatch.setattr("scripts.run_ablations.subprocess.run", runner)
    snapshots = sorted(tmp_path.glob("*/config_snapshot.yaml"))
    assert len(snapshots) == 4
    for snap in snapshots[:-1]:
        snap.write_text(snap.read_text().replace("config_frozen: false", "config_frozen: true"))
    for snap in snapshots:
        shutil.copy("tests/fixtures/runs/demo/evolution_tree.jsonl", snap.parent)
    assert main([*args, "--evaluate-frozen"]) == 1
    assert not (tmp_path / ".m6-frozen-evaluation").exists()
    runner.assert_not_called()
    last = snapshots[-1]
    frozen = last.read_text().replace("config_frozen: false", "config_frozen: true")
    last.write_text(frozen.replace("random_seed: 42", "random_seed: 43"))
    assert main([*args, "--evaluate-frozen"]) == 1
    assert not (tmp_path / ".m6-frozen-evaluation").exists()
    runner.assert_not_called()
    last.write_text(frozen)
    assert main([*args, "--resume"]) == 1
    assert main([*args, "--evaluate-frozen"]) == 7
    assert runner.call_args.args[0][-4:] == [str(tmp_path), "--universes", "csi300", "csi500"]
    receipt = (tmp_path / ".m6-frozen-evaluation").read_bytes()
    assert main([*args, "--evaluate-frozen"]) == 7
    assert (tmp_path / ".m6-frozen-evaluation").read_bytes() == receipt
    assert runner.call_count == 2


def test_preflight_before_first_dispatch(tmp_path, monkeypatch):
    configs = Path("configs/ablations")
    cfg = matrix.load_matrix(configs, tmp_path, 3)["full"]
    path = persist(cfg, "full")
    snap = path / "config_snapshot.yaml"
    snap.write_text(snap.read_text().replace("random_seed: 42", "random_seed: 43"))
    producer = Mock()
    monkeypatch.setattr(matrix, "run_evolution_loop", producer)
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        matrix.run_matrix(configs, tmp_path, 3, True, False)
    producer.assert_not_called()


def test_invalid_budget(tmp_path):
    assert main(["--runs-dir", str(tmp_path), "--budget", "0"]) == 1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("cli", "expected"), [([], 3), (["--budget", "7"], 7)])
def test_batch_budget_from_config_and_env_at_dispatch(tmp_path, monkeypatch, cli, expected):
    configs = tmp_path / "configs"
    shutil.copytree("configs", configs)
    evolution = configs / "evolution.yaml"
    evolution.write_text(evolution.read_text().replace("budget: 50", "budget: 3"))
    # Use a real entry point next to a temporary project .env, as in a checkout.
    script = tmp_path / "scripts/run_ablations.py"
    script.parent.mkdir()
    shutil.copy("scripts/run_ablations.py", script)
    (tmp_path / ".env").write_text("M6_TEST_FROM_FILE=loaded\nM6_TEST_EXISTING=file\n")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("M6_TEST_FROM_FILE", raising=False)
    monkeypatch.setenv("M6_TEST_EXISTING", "process")
    seen = []

    def producer(cfg, *, exp_id, resume):
        seen.append(
            (cfg.evolution.budget, os.getenv("M6_TEST_FROM_FILE"), os.getenv("M6_TEST_EXISTING"))
        )
        return persist(cfg, exp_id)

    monkeypatch.setattr(matrix, "run_evolution_loop", producer)
    entry = runpy.run_path(str(script))["main"]
    args = ["--configs-dir", str(configs / "ablations"), "--runs-dir", str(tmp_path / "runs")]
    assert entry(args + cli) == 0
    assert seen == [(expected, "loaded", "process")] * 4


@pytest.mark.parametrize("yaml_budget", [0, 4])
def test_invalid_or_unequal_yaml_budgets_prevent_dispatch(tmp_path, monkeypatch, yaml_budget):
    configs = tmp_path / "configs"
    shutil.copytree("configs", configs)
    full = configs / "ablations/full.yaml"
    full.write_text(full.read_text().replace("evolution:", f"evolution:\n  budget: {yaml_budget}"))
    producer = Mock()
    monkeypatch.setattr(matrix, "run_evolution_loop", producer)
    assert main(["--configs-dir", str(full.parent), "--runs-dir", str(tmp_path / "runs")]) == 1
    producer.assert_not_called()
