"""Coordinate the four production experiments against their durable checkpoints."""

from __future__ import annotations

from pathlib import Path

from bookalpha.agents.graph import run_evolution_loop
from bookalpha.config import ExperimentConfig, load_experiment_config
from bookalpha.schemas import BacktestSummary, RunManifest

# idea RAG, remediation RAG, diagnosis, maximum iterations per seed
GROUPS = {
    "no_rag": (False, False, True, 4),
    "no_evolution": (True, False, False, 1),
    "no_diagnosis": (True, False, False, 4),
    "full": (True, True, True, 4),
}


def load_matrix(configs: Path, runs: Path, budget: int | None) -> dict[str, ExperimentConfig]:
    overrides: dict[str, str | int] = {"base.paths.runs_dir": str(runs.resolve())}
    if budget is not None:
        overrides["evolution.budget"] = budget
    matrix = {}
    for group, expected in GROUPS.items():
        cfg = load_experiment_config(configs / f"{group}.yaml", overrides)
        e = cfg.evolution
        if e.budget <= 0:
            raise ValueError(f"{group}: resolved budget must be positive")
        flags = (e.use_idea_rag, e.use_remediation_rag, e.use_6d_diagnosis, e.max_iter_per_seed)
        if flags != expected or e.ablation_name != group or cfg.base.universe.primary != "csi300":
            raise ValueError(f"{group}: configuration conflicts with the CSI300 ablation matrix")
        matrix[group] = cfg
    if len({cfg.evolution.budget for cfg in matrix.values()}) != 1:
        raise ValueError("All groups must have the same resolved budget")
    varied = {
        "ablation_name",
        "use_idea_rag",
        "use_remediation_rag",
        "use_6d_diagnosis",
        "max_iter_per_seed",
    }
    controls = [cfg.model_dump(exclude={"evolution": varied}) for cfg in matrix.values()]
    if any(control != controls[0] for control in controls):
        raise ValueError("Matrix groups differ outside the ablation controls")
    return matrix


def checkpoint(path: Path, cfg: ExperimentConfig, *, frozen: bool = False) -> RunManifest:
    manifest = RunManifest.model_validate_json((path / "manifest.json").read_bytes())
    snapshot = load_experiment_config(path / "config_snapshot.yaml")
    if frozen:
        if not snapshot.config_frozen:
            raise ValueError(f"{path}: final evaluation requires config_frozen=true")
        cfg = cfg.model_copy(update={"config_frozen": True})
    if (
        manifest.exp_id != path.name
        or manifest.ablation_name != cfg.evolution.ablation_name
        or manifest.is_mock
        or manifest.budget != cfg.evolution.budget
        or snapshot != cfg
    ):
        raise ValueError(f"{path}: incompatible checkpoint or config snapshot")
    if manifest.status == "completed" and manifest.evaluated != manifest.budget:
        raise ValueError(f"{path}: completed below budget")
    return manifest


def run_matrix(configs: Path, runs: Path, budget: int | None, resume: bool, frozen: bool) -> None:
    matrix = load_matrix(configs, runs, budget)
    states = {}
    for group, cfg in matrix.items():
        path = runs / group
        if path.exists() and not (resume or frozen):
            raise ValueError(f"{path} exists; select --resume or a fresh runs directory")
        states[group] = checkpoint(path, cfg, frozen=frozen).status if path.exists() else None

    if frozen:
        if any(status != "completed" for status in states.values()):
            raise ValueError("Frozen evaluation requires four completed, full-budget experiments")
        if any(p.parent.name not in matrix for p in runs.glob("*/manifest.json")):
            raise ValueError("Use a dedicated matrix directory for frozen evaluation")
        for file in runs.glob("*/backtest/*.json"):
            backtest = BacktestSummary.model_validate_json(file.read_bytes())
            if backtest.test is not None:
                raise ValueError(f"{file}: held-out metrics already exist")
        # Exclusive creation also blocks overlapping handoffs. A failed M1 invocation
        # can have consumed Test, so retain its receipt for manual reconciliation.
        receipt = runs / ".m6-frozen-evaluation"
        try:
            receipt.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"{receipt}: frozen evaluation was already requested") from exc
        return

    for group, cfg in matrix.items():
        if states[group] == "completed":
            continue
        run_evolution_loop(cfg, exp_id=group, resume=states[group] is not None)
        if checkpoint(runs / group, cfg).status != "completed":
            raise ValueError(f"{group}: interrupted; inspect the checkpoint and use --resume")
