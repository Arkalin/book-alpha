"""Build a deterministic offline run using the replaceable M1-M3 services."""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta, timezone
from difflib import unified_diff
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from bookalpha.config import ExperimentConfig, load_experiment_config, save_config_snapshot
from bookalpha.schemas import (
    AgentDecision,
    ChapterCoverage,
    ChapterCoverageEntry,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DerivationType,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    GatePayload,
    GateSummary,
    NodePayload,
    NodeStatus,
    RejectReasonCategory,
    RetrievalResult,
    RunManifest,
    RunPayload,
    SourceClaim,
    SplitMode,
    SynthesisMode,
    UsageSummary,
)

from . import backtest, factors, market, rag

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _write(path: Path, record: BaseModel) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(record.model_dump_json(indent=2) + "\n")


def build_demo(runs_dir: Path, *, exp_id: str = "demo") -> Path:
    """Generate the full example in a new directory, never replace an existing run."""
    config = load_experiment_config(
        "configs/ablations/full.yaml",
        {"evolution.budget": 2, "base.paths.runs_dir": str(runs_dir)},
    )
    return run_evolution_loop(config, exp_id=exp_id)


def run_evolution_loop(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path:
    """M4 substitute for a fresh two-evaluation full run."""
    if resume or config.evolution.ablation_name != "full" or config.evolution.budget != 2:
        raise ValueError("Mock supports only a fresh full run with budget=2")
    if not exp_id or exp_id in {".", ".."} or Path(exp_id).name != exp_id:
        raise ValueError("exp_id must be a single directory name")
    base = config.base
    runs_dir = Path(base.paths.runs_dir)
    df = market.load_market_data(base)
    alpha = market.load_alpha158(base)
    if not df.index.equals(alpha.index) or alpha.shape[1] != 158:
        raise ValueError("Expected 158 aligned features")
    horizons = base.labels.diagnostic_horizons
    parts = [
        market.compute_forward_returns(market.load_market_data(base, mode=split), horizons=horizons)
        for split in (SplitMode.TRAIN, SplitMode.VALID)
    ]
    labels = {h: pd.concat([part[h] for part in parts]) for h in horizons}
    idea = rag.search_alpha_ideas("price pressure")[0]
    source = rag.get_chapter_context(idea.chunk_id).center_chunk
    claim = SourceClaim(
        chunk_id=source.chunk_id,
        book=source.book,
        chapter=source.chapter,
        page=source.page,
        summary=idea.mechanism_summary,
    )
    evaluator = factors.FactorEvaluator(config)
    events: list[EventRecord] = []
    nodes: list[EvolutionNode] = []
    evaluated = 0

    def emit(
        stage: str,
        payload: RunPayload | NodePayload | GatePayload,
        node: EvolutionNode | None = None,
    ) -> None:
        events.append(
            EventRecord(
                event_id=f"event-{len(events) + 1}",
                exp_id=exp_id,
                timestamp=START + timedelta(seconds=len(events)),
                stage=stage,
                event_type=(
                    "run_status"
                    if isinstance(payload, RunPayload)
                    else "node_status"
                    if isinstance(payload, NodePayload)
                    else "gate_evaluated"
                ),
                node_id=node.node_id if node else None,
                seed_id=node.seed_id if node else None,
                payload=payload,
            )
        )

    emit("start", RunPayload(status="running", evaluated=0, budget=config.evolution.budget))
    accepted = None
    for name, code in (
        ("leak", factors.LOOKAHEAD),
        ("spread", factors.SPREAD),
        ("scaled", factors.SCALED),
    ):
        parent = nodes[-1] if name == "scaled" else None
        signal, sandbox = factors.execute_factor_in_sandbox(
            code, df, config=config.evolution, parent_code=parent.code if parent else None
        )
        node = EvolutionNode(
            node_id=name,
            seed_id="seed-1" if name == "leak" else "seed-2",
            parent_id=parent.node_id if parent else None,
            base_node_id=parent.node_id if parent else None,
            iteration=int(bool(parent)),
            derivation_type=DerivationType.STRUCTURAL_TWIST
            if parent
            else DerivationType.PROXY_ADAPTATION,
            source_claim=[claim],
            rag_citations=[idea.citation or idea.chunk_id],
            creative_extension=CreativeExtension(
                delta_from_source="Scale by opening price." if parent else "Use daily spread.",
                economic_mechanism=idea.mechanism_summary,
                formula_latex={"leak": "C_{t+1}", "spread": "C-VWAP", "scaled": "(C-VWAP)/O"}[name],
            ),
            critic_review=CriticReview(
                decision=CriticDecision.APPROVE,
                reject_reason_category=RejectReasonCategory.NONE,
                grounding_feedback="Synthetic source checked.",
                extension_feedback="Test proxy.",
            ),
            code=code,
            sandbox_report=sandbox,
            status=NodeStatus.SANDBOX_FAILED,
            created_at=START + timedelta(seconds=len(events)),
        )
        if parent and parent.diagnosis and parent.code:
            remedy = rag.search_remediation(
                [s.value for s in parent.diagnosis.decay_symptoms], "reduce overlap"
            )[0]
            node.rag_citations.append(remedy.citation or remedy.chunk_id)
            node.code_diff = "\n".join(
                unified_diff(
                    parent.code.splitlines(), code.splitlines(), "spread", "scaled", lineterm=""
                )
            )
        if sandbox.passed and signal is not None:
            report = evaluator.evaluate(
                signal,
                df,
                labels,
                factor_id=name,
                sandbox_report=sandbox,
                alpha158_factors={col: alpha[col] for col in alpha},
            )
            evaluated += 1
            node.diagnosis = report
            node.novelty_metrics = report.novelty
            node.fitness_score = report.fitness.total_score
            emit(
                "diagnosing",
                GatePayload(
                    gate=GateSummary(passed=report.gate.passed, reasons=report.gate.reasons)
                ),
                node,
            )
            if report.gate.passed:
                node.action, node.status = AgentDecision.ACCEPT, NodeStatus.ACCEPTED
                accepted = (signal * report.signal_sign).rename(name)
            else:
                node.action, node.status = AgentDecision.REFINE, NodeStatus.REFINED
        nodes.append(node)
        emit("decision", NodePayload(status=node.status, evaluated=evaluated), node)

    expected = [NodeStatus.SANDBOX_FAILED, NodeStatus.REFINED, NodeStatus.ACCEPTED]
    if accepted is None or [node.status for node in nodes] != expected:
        raise ValueError("The demo requires leak to fail, spread to refine and scaled to pass")
    emit(
        "finish",
        RunPayload(status="completed", evaluated=evaluated, budget=config.evolution.budget),
    )
    return _persist(config, runs_dir / exp_id, nodes, events, accepted, idea, evaluated)


def _persist(
    config: ExperimentConfig,
    output: Path,
    nodes: list[EvolutionNode],
    events: list[EventRecord],
    accepted: pd.Series,
    idea: RetrievalResult,
    evaluated: int,
) -> Path:
    exp_id = output.name
    manifest = RunManifest(
        exp_id=exp_id,
        ablation_name=config.evolution.ablation_name,
        is_mock=True,
        status="completed",
        budget=config.evolution.budget,
        evaluated=evaluated,
        last_event_id=events[-1].event_id,
    )
    previous, final = nodes[-2:]
    if not previous.diagnosis or not final.diagnosis:
        raise ValueError("Missing refinement pair")
    memory = ExperienceEntry(
        entry_id="lesson-1",
        exp_id=exp_id,
        node_id=final.node_id,
        factor_family=idea.factor_family,
        decay_symptoms=previous.diagnosis.decay_symptoms,
        revision_type="scale",
        derivation_type=final.derivation_type,
        outcome=final.status,
        delta_fitness=final.diagnosis.fitness.total_score - previous.diagnosis.fitness.total_score,
        lesson="Scaling reduced redundancy in the synthetic example.",
    )
    coverage = ChapterCoverage(
        exp_id=exp_id,
        entries=[
            ChapterCoverageEntry(
                library_type=idea.library_type,
                book=idea.book,
                chapter=idea.chapter,
                explored_count=len(nodes),
                accepted_count=1,
                acceptance_rate=1 / len(nodes),
            )
        ],
    )
    universe = config.base.universe.primary
    if not re.fullmatch(r"\w[\w.-]*", universe):
        raise ValueError("Expected a safe universe name")
    summaries = {}
    for mode in (
        SynthesisMode.EQUAL_WEIGHT,
        SynthesisMode.LIGHTGBM,
        SynthesisMode.ALPHA158_INCREMENTAL,
    ):
        summary = backtest.run_qlib_backtest(
            accepted, exp_id=exp_id, universe=universe, synthesis_mode=mode, config=config
        )
        if summary.universe != universe or summary.synthesis_mode != mode:
            raise ValueError("Backtest universe or synthesis mode does not match the request")
        summaries[f"{universe}_{mode.value}.json"] = summary

    output.mkdir(parents=True, exist_ok=False)
    (output / "backtest").mkdir()
    save_config_snapshot(config, output / "config_snapshot.yaml")
    for filename, records in (
        ("events", events),
        ("evolution_tree", nodes),
        ("experience_memory", [memory]),
    ):
        (output / f"{filename}.jsonl").write_text(
            "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
        )
    _write(output / "chapter_coverage.json", coverage)
    _write(output / "usage.json", UsageSummary(exp_id=exp_id))
    for filename, summary in summaries.items():
        _write(output / "backtest" / filename, summary)
    _write(output / "manifest.json", manifest)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--exp-id", default="demo")
    args = parser.parse_args()
    print(build_demo(args.runs_dir, exp_id=args.exp_id))
