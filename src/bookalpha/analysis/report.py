"""Collect report tables from the versioned run artifacts without executing candidates."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from statistics import fmean

from bookalpha.schemas import (
    BacktestSummary,
    CreativeExtension,
    CriticDecision,
    DerivationType,
    EvolutionNode,
    NodeStatus,
    PeriodMetrics,
    RunManifest,
    SynthesisMode,
    UsageSummary,
)
from bookalpha.schemas.backtest import TestFactorRanks

Row = dict[str, object]
WINDOWS = {
    "early-2024": (date(2024, 1, 1), date(2024, 2, 29)),
    "september-2024": (date(2024, 9, 1), date(2024, 9, 30)),
}
_TREE_MODELS = {
    SynthesisMode.LIGHTGBM,
    SynthesisMode.ALPHA158_BASELINE,
    SynthesisMode.ALPHA158_INCREMENTAL,
}


@dataclass
class Analysis:
    tables: dict[str, list[Row]] = field(default_factory=lambda: defaultdict(list))
    backtests: list[BacktestSummary] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)


def ratio(n: int, denominator: int) -> float | None:
    return n / denominator if denominator else None


def analyze_nodes(
    result: Analysis, manifest: RunManifest, nodes: list[EvolutionNode], usage: UsageSummary
) -> None:
    exp = manifest.exp_id
    evaluated = sum(n.diagnosis is not None for n in nodes)
    if len({n.node_id for n in nodes}) != len(nodes) or evaluated != manifest.evaluated:
        raise ValueError(f"{exp}: duplicate nodes or evaluation count mismatch")
    accepted = sum(n.status == NodeStatus.ACCEPTED for n in nodes)
    if any(n.status == NodeStatus.ACCEPTED and n.diagnosis is None for n in nodes):
        raise ValueError(f"{exp}: accepted node without diagnosis")
    counts = Counter(n.status.value for n in nodes)
    counters = usage.model_dump(exclude={"roles", "exp_id"})
    # v1 stores zero when the provider has not supplied any pricing.
    if usage.total_requests and usage.total_estimated_cost_usd == 0:
        counters["total_estimated_cost_usd"] = None
    result.tables["Experiments"].append(
        {
            "run": exp,
            "group": manifest.ablation_name,
            "budget": manifest.budget,
            "candidates": len(nodes),
            "evaluated": evaluated,
            "accepted": accepted,
            "acceptance": ratio(accepted, evaluated),
            "rejected": counts["REJECTED"],
            "reverted": counts["REVERTED"],
            "abandoned": counts["ABANDONED"],
            "sandbox_failed": counts["SANDBOX_FAILED"],
            **counters,
        }
    )
    for kind in DerivationType:
        subset = [n for n in nodes if n.derivation_type == kind]
        valid = [n.diagnosis.valid.rank_ic for n in subset if n.diagnosis is not None]
        kept = sum(n.status == NodeStatus.ACCEPTED for n in subset)
        result.tables["Derivations"].append(
            {
                "run": exp,
                "type": kind.value,
                "candidates": len(subset),
                "candidate_share": ratio(len(subset), len(nodes)),
                "evaluated": len(valid),
                "accepted": kept,
                "acceptance_per_evaluation": ratio(kept, len(valid)),
                "acceptance_per_candidate": ratio(kept, len(subset)),
                "mean_valid_rank_ic": fmean(valid) if valid else None,
            }
        )
    rejections = Counter(
        n.critic_review.reject_reason_category.value
        for n in nodes
        if n.critic_review and n.critic_review.decision == CriticDecision.REJECT
    )
    for reason, count in sorted(rejections.items()):
        result.tables["Critic rejections"].append(
            {
                "run": exp,
                "reason": reason,
                "count": count,
                "share": count / rejections.total(),
            }
        )
    for n in nodes:
        novelty = n.novelty_metrics or (n.diagnosis.novelty if n.diagnosis else None)
        result.tables["Originality"].append(
            {
                "run": exp,
                "group": manifest.ablation_name,
                "node": n.node_id,
                "type": n.derivation_type.value,
                "max_corr_alpha158": novelty.max_corr_alpha158 if novelty else None,
                "ast_dist_to_source": novelty.ast_dist_to_source if novelty else None,
            }
        )
        ext = n.creative_extension
        result.tables["Cases"].append(
            {
                "run": exp,
                "node": n.node_id,
                "parent": n.parent_id,
                "base": n.base_node_id,
                "status": n.status.value,
                "mechanism_or_revision": ext.economic_mechanism
                if isinstance(ext, CreativeExtension)
                else ext.structural_changes,
                "formula": ext.formula_latex,
                "sources": "; ".join(
                    f"{s.book}{f', p. {s.page}' if s.page is not None else ''} [{s.chunk_id}]"
                    for s in n.source_claim
                )
                or None,
                "rag_citations": "; ".join(n.rag_citations) or None,
                "valid_rank_ic": n.diagnosis.valid.rank_ic if n.diagnosis else None,
            }
        )


def _analyze_test_ranks(
    result: Analysis, exp_id: str, nodes: list[EvolutionNode], by_pool: dict[str, TestFactorRanks]
) -> None:
    accepted = [n for n in nodes if n.status == NodeStatus.ACCEPTED]
    for universe in ("csi300", "csi500"):
        key = {"run": exp_id, "universe": universe}
        observed = by_pool.get(universe)
        ranks = observed.factors if observed else {}
        horizon = observed.primary_horizon if observed else None
        if observed and ranks.keys() != {n.node_id for n in accepted}:
            raise ValueError(
                f"{exp_id}/{universe}: Test RankIC must cover exactly the accepted pool"
            )
        grouped: dict[DerivationType, list[float]] = defaultdict(list)
        for node in accepted:
            stat = ranks.get(node.node_id)
            result.tables["Test factors"].append(
                {
                    **key,
                    "type": node.derivation_type.value,
                    "node": node.node_id,
                    "primary_horizon": horizon,
                    "rank_ic": stat.rank_ic if stat else None,
                    "trading_days": stat.trading_days if stat else None,
                }
            )
            if stat is not None and stat.rank_ic is not None:
                grouped[node.derivation_type].append(stat.rank_ic)
        for kind in DerivationType:
            values = grouped[kind]
            result.tables["Test derivations"].append(
                {
                    **key,
                    "type": kind.value,
                    "primary_horizon": horizon,
                    "n_factors": len(values) if observed else None,
                    "mean_test_rank_ic": fmean(values) if values else None,
                }
            )


def _analyze_importance(result: Analysis, bt: BacktestSummary, key: Row) -> None:
    metadata = bt.metadata
    sample = metadata.get("shap_sample", {})
    result.tables["Model importance"].append(
        {
            **key,
            "fit_universe": metadata.get("fit_universe"),
            "auto_gain_share": metadata.get("auto_gain_share"),
            "auto_shap_share": metadata.get("auto_shap_share"),
            "shap_split": sample.get("split"),
            "shap_start_date": sample.get("start_date"),
            "shap_end_date": sample.get("end_date"),
            "shap_population_rows": sample.get("population_rows"),
            "shap_sample_rows": sample.get("sample_rows"),
            "shap_seed": sample.get("seed"),
            "shap_sample_policy": sample.get("policy"),
            "shap_unavailable": metadata.get("shap_unavailable"),
        }
    )
    gain_ranks = metadata.get("auto_gain_ranks", {})
    shap_ranks = metadata.get("auto_shap_ranks", {})
    shap_importance = metadata.get("mean_abs_shap", {})
    for node in bt.factor_ids:
        result.tables["Auto factor importance"].append(
            {
                **key,
                "node": node,
                "gain": bt.feature_importance.get(node),
                "gain_rank": gain_ranks.get(node),
                "mean_abs_shap": shap_importance.get(node),
                "shap_rank": shap_ranks.get(node),
            }
        )


def analyze_backtest(result: Analysis, bt: BacktestSummary) -> None:
    key: Row = {"run": bt.exp_id, "universe": bt.universe, "synthesis": bt.synthesis_mode.value}
    result.backtests.append(bt)
    if bt.synthesis_mode in _TREE_MODELS:
        _analyze_importance(result, bt, key)
    for split, metrics in (("train", bt.train), ("valid", bt.valid), ("test", bt.test)):
        result.tables["Performance"].append(
            {
                **key,
                "split": split,
                **(metrics or PeriodMetrics()).model_dump(),
            }
        )
    robust = bt.robustness
    result.tables["Robustness"].append(
        {
            **key,
            "bh_fdr_significant_ratio": robust.bh_fdr_significant_ratio if robust else None,
            "deflated_sharpe_ratio": robust.deflated_sharpe_ratio if robust else None,
        }
    )
    if robust:
        for period, metrics in robust.subperiod_metrics.items():
            result.tables["Producer subperiods"].append(
                {**key, "period": period, **metrics.model_dump()}
            )
    for name, (start, end) in WINDOWS.items():
        for split in ("train", "valid", "test"):
            points = [p for p in bt.daily if start <= p.trading_date <= end and p.split == split]
            if not points and split != "test":
                continue
            result.tables["Stress windows"].append(
                {
                    **key,
                    "window": name,
                    "split": split,
                    "observations": len(points),
                    "mean_daily_excess": fmean(p.excess_return for p in points) if points else None,
                    "mean_turnover": fmean(p.turnover for p in points) if points else None,
                }
            )


def collect(runs: Path, mock_only: bool) -> Analysis:
    result = Analysis()
    for path in sorted(runs.glob("*/manifest.json")):
        m = RunManifest.model_validate_json(path.read_bytes())
        root = path.parent
        if m.exp_id != root.name:
            raise ValueError(f"{path}: run identity mismatch")
        if m.is_mock != mock_only or m.status != "completed" or m.ablation_name == "live_demo":
            result.excluded.append(f"{m.exp_id} (mock={m.is_mock}, status={m.status})")
            continue
        nodes = []
        for index, line in enumerate((root / "evolution_tree.jsonl").read_bytes().splitlines(), 1):
            try:
                nodes.append(EvolutionNode.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{root}/evolution_tree.jsonl:{index}: {exc}") from exc
        usage = UsageSummary.model_validate_json((root / "usage.json").read_bytes())
        if usage.exp_id != m.exp_id:
            raise ValueError(f"{root}/usage.json: run identity mismatch")
        analyze_nodes(result, m, nodes, usage)
        available = {}
        test_ranks: dict[str, TestFactorRanks] = {}
        for file in sorted((root / "backtest").glob("*.json")):
            bt = BacktestSummary.model_validate_json(file.read_bytes())
            if (
                bt.exp_id != m.exp_id
                or file.stem != f"{bt.universe}_{bt.synthesis_mode.value}"
                or bt.metadata.get("is_mock", m.is_mock) != m.is_mock
            ):
                raise ValueError(f"{file}: inconsistent backtest identity or provenance")
            analyze_backtest(result, bt)
            available[(bt.universe, bt.synthesis_mode)] = bt.test is not None
            if (payload := bt.metadata.get("test_factor_rank_ic")) is not None:
                ranks = TestFactorRanks.model_validate(payload)
                if bt.test is None or test_ranks.setdefault(bt.universe, ranks) != ranks:
                    raise ValueError(f"{file}: inconsistent Test factor RankIC")
        _analyze_test_ranks(result, m.exp_id, nodes, test_ranks)
        for pool in ("csi300", "csi500"):
            for mode in SynthesisMode:
                observed = available.get((pool, mode))
                result.tables["Coverage"].append(
                    {
                        "run": m.exp_id,
                        "universe": pool,
                        "synthesis": mode.value,
                        "backtest_present": observed is not None,
                        "test_present": bool(observed),
                    }
                )
    if not result.tables.get("Experiments"):
        scope = "mock" if mock_only else "empirical"
        raise ValueError(f"{runs}: no completed {scope} runs")
    return result
