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
    groups = matrix.load_matrix(configs, tmp_path, 3)
    persist(groups["full"], "full")
    persist(groups["no_rag"], "no_rag", "paused")
    calls = []

    def producer(cfg, *, exp_id, resume):
        calls.append((exp_id, resume, cfg.evolution.budget))
        return persist(cfg, exp_id)

    monkeypatch.setattr(matrix, "run_evolution_loop", producer)
    args = ["--runs-dir", str(tmp_path), "--budget", "3"]
    assert main([*args, "--evaluate-frozen"]) == 1
    assert main([*args, "--resume"]) == 0
    assert calls == [("no_rag", True, 3), ("no_evolution", False, 3), ("no_diagnosis", False, 3)]
    runner = Mock(return_value=Mock(returncode=7))
    monkeypatch.setattr("scripts.run_ablations.subprocess.run", runner)
    assert main([*args, "--evaluate-frozen"]) == 7
    assert runner.call_args.args[0][-4:] == [str(tmp_path), "--universes", "csi300", "csi500"]
    assert main([*args, "--evaluate-frozen"]) == 1
    runner.assert_called_once()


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
