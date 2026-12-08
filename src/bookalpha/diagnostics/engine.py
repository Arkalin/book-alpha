"""Evolution-only six-dimensional diagnostics with conservative acceptance.

ICIR is daily mean/sample deviation, not annualized. Market regimes use a causal
panel proxy; daily-rebalanced open-to-open cost estimates are not Qlib fills or
T+1 guarantees. Missing evidence is disclosed in summary and gate reasons.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from bookalpha.config import EvolutionConfig, ExperimentConfig
from bookalpha.sandbox.quant_ops import _aligned, _index, _numeric
from bookalpha.schemas import (
    AVAILABLE_FIELDS,
    DecaySymptom,
    DiagnosisReport,
    DiagnosticEvidence,
    FitnessBreakdown,
    GateResult,
    NoveltyMetrics,
    SandboxReport,
    SplitMode,
    TemporalComparisonMetrics,
)

from ._metrics import daily_corr, split_metrics


def _sandbox_evidence(report: SandboxReport | None, config: EvolutionConfig) -> bool:
    return bool(
        report
        and report.passed
        and not report.timed_out
        and not report.error_type
        and report.ast_metrics
        and report.ast_metrics.passed
        and not report.ast_metrics.constant_only_change
        and not report.ast_metrics.violations
        and report.dynamic_check
        and report.dynamic_check.passed
        and report.dynamic_check.truncation_passed
        and report.dynamic_check.perturbation_passed
        and not report.dynamic_check.error_message
        and report.health_check
        and report.health_check.passed
        and report.health_check.index_aligned
        and report.health_check.is_numeric
        and not report.health_check.inf_count
        and not report.health_check.violations
        and report.health_check.coverage >= config.sandbox.min_coverage
        and report.health_check.min_cross_sectional_std > config.sandbox.min_cross_sectional_std
    )


def _similarity(
    signal: pd.Series, factors: Mapping[str, pd.Series] | None
) -> tuple[float | None, str | None]:
    candidates = []
    for name, values in sorted((factors or {}).items()):
        daily = daily_corr(signal, values)
        if len(daily):
            candidates.append((float(daily.abs().mean()), name))
    if not candidates:
        return None, None
    value, name = min(candidates, key=lambda pair: (-pair[0], pair[1]))
    return value, name


class FactorEvaluator:
    """Compute Train/Valid reports without obtaining or reading Test data."""

    def __init__(self, config: ExperimentConfig, *, mode: SplitMode = SplitMode.EVOLUTION) -> None:
        self.config = config
        self.mode = mode

    def evaluate(
        self,
        factor: pd.Series,
        df: pd.DataFrame,
        labels: Mapping[int, pd.Series],
        *,
        factor_id: str | None = None,
        pool_factors: Mapping[str, pd.Series] | None = None,
        alpha158_factors: Mapping[str, pd.Series] | None = None,
        sandbox_report: SandboxReport | None = None,
    ) -> DiagnosisReport:
        """Validate boundaries, calculate metrics, orient once and evaluate evidence gates."""
        config = self.config
        if self.mode != SplitMode.EVOLUTION:
            raise ValueError(
                "Only evolution Train + Valid diagnosis is supported; Test is isolated"
            )
        if sandbox_report is not None and not sandbox_report.passed:
            raise ValueError("Cannot diagnose a failed sandbox result")
        if (
            not isinstance(df, pd.DataFrame)
            or not set(AVAILABLE_FIELDS) <= set(df.columns)
            or not df.columns.is_unique
        ):
            raise ValueError("Missing market fields or duplicate columns")
        _index(df.close)
        dates = df.index.get_level_values("datetime")
        splits = config.base.splits
        if (dates >= pd.Timestamp(splits.test.start_date)).any():
            raise ValueError("Test isolation: input contains Test dates")
        train = (dates >= pd.Timestamp(splits.train.start_date)) & (
            dates <= pd.Timestamp(splits.train.end_date)
        )
        valid = (dates >= pd.Timestamp(splits.valid.start_date)) & (
            dates <= pd.Timestamp(splits.valid.end_date)
        )
        if not (train | valid).all() or not train.any() or not valid.any():
            raise ValueError("Panel must contain only nonempty Train and Valid ranges")
        calendar = pd.DatetimeIndex(df.attrs.get("trading_calendar", dates.unique())).sort_values()
        if calendar.hasnans or not calendar.is_unique or not dates.isin(calendar).all():
            raise ValueError("Trading calendar must contain every observation date exactly once")
        horizons = config.base.labels.diagnostic_horizons
        if not set(horizons) <= set(labels):
            raise ValueError("Missing required label horizon")
        signal = _numeric(factor)
        _aligned(df.close, signal)
        for values in [
            *labels.values(),
            *(pool_factors or {}).values(),
            *(alpha158_factors or {}).values(),
        ]:
            _aligned(signal, _numeric(values))
        split_inputs = {}
        for name, mask, period in [("train", train, splits.train), ("valid", valid, splits.valid)]:
            frame = df.loc[mask]
            sessions = calendar[
                (calendar >= pd.Timestamp(period.start_date))
                & (calendar <= pd.Timestamp(period.end_date))
            ]
            safe = {}
            for h in horizons:
                values = _numeric(labels[h]).loc[mask]
                # Labels mature after h+1 exchange sessions, even if the security leaves the pool.
                safe[h] = values.mask(dates[mask].isin(sessions[-(h + 1) :]))
            split_inputs[name] = (frame, safe)
        primary = config.base.labels.primary_horizon
        means = {
            name: daily_corr(signal.loc[frame.index], safe[primary], rank=True).mean()
            for name, (frame, safe) in split_inputs.items()
        }
        threshold = config.evolution.gate.min_valid_rank_ic
        orientation: Literal[1, -1] = (
            -1 if all(np.isfinite(v) and v <= -threshold and v < 0 for v in means.values()) else 1
        )
        oriented = signal * orientation
        notes = [
            "Market regimes use CSI300 closes and panel turnover amount."
            if "csi300_close" in df and df.csi300_close.notna().all()
            else "CSI300 data unavailable or incomplete; uncovered splits use a causal panel proxy.",
            "Cost returns are daily-rebalanced t+1-open diagnostic estimates, "
            "not Qlib fills or T+1 guarantees.",
        ]
        metric_evidence: dict[str, bool] = {}
        results = {
            name: split_metrics(
                oriented.loc[frame.index], frame, safe, config, notes, name, metric_evidence
            )
            for name, (frame, safe) in split_inputs.items()
        }
        train_metrics, valid_metrics = results["train"], results["valid"]
        epsilon = config.evolution.fitness.epsilon
        if epsilon <= 0:
            raise ValueError("Fitness epsilon must be positive")
        comparison = TemporalComparisonMetrics(
            ic_retention_ratio=valid_metrics.ic / train_metrics.ic
            if abs(train_metrics.ic) >= epsilon
            else None,
            rank_ic_retention_ratio=valid_metrics.rank_ic / train_metrics.rank_ic
            if abs(train_metrics.rank_ic) >= epsilon
            else None,
            sign_consistent=bool(train_metrics.rank_ic * valid_metrics.rank_ic > 0),
        )
        valid_index = df.index[valid]
        pool_value, pool_id = _similarity(
            oriented.loc[valid_index],
            {k: v.loc[valid_index] for k, v in (pool_factors or {}).items()},
        )
        if pool_factors and pool_value is None:
            raise ValueError("Pool correlation unavailable: no comparable finite cross sections")
        alpha_value, alpha_id = _similarity(
            oriented.loc[valid_index],
            {k: v.loc[valid_index] for k, v in (alpha158_factors or {}).items()},
        )
        if alpha_value is None:
            notes.append("Alpha158 similarity unavailable: no usable comparison factors supplied")
        novelty = NoveltyMetrics(
            max_pool_corr=pool_value or 0,
            most_similar_factor_id=pool_id,
            max_corr_alpha158=alpha_value,
            most_similar_alpha158=alpha_id,
            ast_dist_to_source=sandbox_report.ast_metrics.ast_dist_to_source
            if sandbox_report and sandbox_report.ast_metrics
            else None,
        )
        evidence = _sandbox_evidence(sandbox_report, config.evolution)
        if not evidence:
            notes.append("Missing complete successful sandbox evidence")
        fitness = FitnessBreakdown(**{name: 0.0 for name in FitnessBreakdown.model_fields})
        ast_nodes = (
            sandbox_report.ast_metrics.ast_nodes
            if sandbox_report and sandbox_report.ast_metrics and sandbox_report.ast_metrics.passed
            else None
        )
        if ast_nodes is not None:
            weights = config.evolution.fitness
            fitness.complexity_penalty = weights.lambda_cplx * max(
                0, ast_nodes - weights.ast_node_baseline
            )
        else:
            notes.append("AST complexity unavailable; complexity penalty recorded as zero")
        gate = GateResult(
            passed=False,
            sign_consistent=comparison.sign_consistent,
            rank_ic_passed=False,
            rank_icir_passed=False,
            resid_rank_ic_passed=False,
            long_excess_positive=False,
            redundancy_passed=True,
            sandbox_passed=evidence,
            reasons=[],
        )
        report = DiagnosisReport(
            factor_id=factor_id,
            primary_horizon=primary,
            signal_sign=orientation,
            sign_flipped=orientation == -1,
            train=train_metrics,
            valid=valid_metrics,
            temporal_comparison=comparison,
            novelty=novelty,
            fitness=fitness,
            gate=gate,
            summary=" ".join(dict.fromkeys(notes)),
            evidence=DiagnosticEvidence(**metric_evidence, sandbox=evidence),
        )
        report.decay_symptoms = classify_decay_symptoms(report, config.evolution)
        report.fitness = compute_fitness_score(report, config.evolution)
        report.gate = evaluate_accept_gate(report, config.evolution)
        return report


def diagnose_factor(
    factor: pd.Series,
    df: pd.DataFrame,
    labels: Mapping[int, pd.Series],
    config: ExperimentConfig,
    *,
    factor_id: str | None = None,
    sandbox_report: SandboxReport | None = None,
) -> DiagnosisReport:
    """Convenience Train/Valid diagnosis; comparison pools are optional on evaluate."""
    return FactorEvaluator(config).evaluate(
        factor, df, labels, factor_id=factor_id, sandbox_report=sandbox_report
    )


def classify_decay_symptoms(report: DiagnosisReport, config: EvolutionConfig) -> list[DecaySymptom]:
    """Threshold the 15 canonical symptoms, skipping unavailable measurements."""
    t = config.symptom_thresholds
    v = report.valid

    def below(value: float | None, limit: float) -> bool:
        return value is not None and value < limit

    def above(value: float | None, limit: float) -> bool:
        return value is not None and value > limit

    regimes = [v.regime.trend_rank_ic, v.regime.volatility_rank_ic, v.regime.volume_rank_ic]
    spreads = [max(g.values()) - min(g.values()) for g in regimes if len(g) > 1]
    retained = (
        abs(v.style.resid_rank_ic) / abs(v.style.raw_rank_ic)
        if (
            report.evidence is not None
            and report.evidence.valid_residual_ic
            and abs(v.style.raw_rank_ic) > config.fitness.epsilon
        )
        else None
    )
    slopes = [v.temporal.rolling_60d_ic_slope, v.temporal.rolling_120d_ic_slope]
    rules = {
        DecaySymptom.OVERFIT_DROP: below(
            report.temporal_comparison.rank_ic_retention_ratio, t.overfit_retention_min
        ),
        DecaySymptom.SIGN_FLIP: not report.temporal_comparison.sign_consistent,
        DecaySymptom.TEMPORAL_DECAY: any(below(s, t.temporal_slope_min) for s in slopes),
        DecaySymptom.FAST_HORIZON_DECAY: below(v.horizon.half_life_days, t.fast_decay_halflife_max),
        DecaySymptom.TOO_SLOW_LAG: above(v.horizon.ar1_autocorr, t.slow_lag_ar1_min),
        DecaySymptom.REGIME_SENSITIVE: any(x > t.regime_ic_spread_min for x in spreads),
        DecaySymptom.HIGH_VOL_CRASH: below(
            v.regime.volatility_rank_ic.get("high"), t.high_vol_ic_max
        ),
        DecaySymptom.STYLE_BETA_DRIFT: below(retained, t.style_resid_retention_min),
        DecaySymptom.INDUSTRY_CONCENTRATION: any(
            x > t.industry_top1_share_max for x in v.style.industry_ic_shares.values()
        ),
        DecaySymptom.COST_EROSION: above(v.turnover_cost.sharpe_erosion, t.cost_sharpe_drop_max),
        DecaySymptom.ILLIQUID_LIMIT_TRAP: above(v.turnover_cost.limit_ic_loss, t.limit_ic_loss_max),
        DecaySymptom.OUTLIER_NONLINEAR: above(v.distribution.ic_rank_ic_gap, t.outlier_ic_gap_max),
        DecaySymptom.SHORT_SIDE_ONLY: below(
            v.distribution.long_excess_share, t.long_excess_share_min
        ),
        DecaySymptom.NON_MONOTONIC: below(
            v.distribution.quantile_5_monotonicity, t.monotonicity_spearman_min
        ),
        DecaySymptom.HIGH_REDUNDANCY: report.novelty.max_pool_corr >= t.high_redundancy_corr,
    }
    return [symptom for symptom in DecaySymptom if rules[symptom]]


def compute_fitness_score(report: DiagnosisReport, config: EvolutionConfig) -> FitnessBreakdown:
    """Recompute additive fitness; retain the AST penalty measured by the evaluator.

    The shared report carries the measured complexity penalty rather than AST nodes.
    Reweighting that one term requires reevaluation with the original SandboxReport.
    """
    w = config.fitness
    if (
        w.epsilon <= 0
        or min(w.lambda_decay, w.lambda_to, w.lambda_cplx, w.lambda_corr, w.resid_icir_weight) < 0
    ):
        raise ValueError("Fitness weights must be nonnegative with positive epsilon")
    valid = report.valid
    bonus = w.resid_icir_weight * valid.style.resid_rank_icir
    decay = w.lambda_decay * max(
        0, (report.train.ic - valid.ic) / (abs(report.train.ic) + w.epsilon)
    )
    turnover = w.lambda_to * valid.turnover_cost.top_n_daily_turnover
    complexity = max(0, report.fitness.complexity_penalty)
    correlation = w.lambda_corr * max(0, report.novelty.max_pool_corr - w.corr_penalty_threshold)
    return FitnessBreakdown(
        valid_rank_icir=valid.rank_icir,
        valid_resid_rank_icir=valid.style.resid_rank_icir,
        resid_icir_bonus=bonus,
        decay_penalty=decay,
        turnover_penalty=turnover,
        complexity_penalty=complexity,
        correlation_penalty=correlation,
        total_score=valid.rank_icir + bonus - decay - turnover - complexity - correlation,
    )


def evaluate_accept_gate(report: DiagnosisReport, config: EvolutionConfig) -> GateResult:
    """Apply inclusive minimums and strict pool-correlation maximum; preserve missing evidence."""
    thresholds = config.gate
    v = report.valid
    evidence = report.evidence or DiagnosticEvidence()
    reasons = []
    for available, message in (
        (evidence.valid_primary_icir, "Missing valid ICIR variance"),
        (evidence.valid_residual_ic, "Missing valid residual IC evidence"),
        (
            evidence.valid_quantile_5 or not thresholds.require_positive_long_excess,
            "Missing valid five-quantile evidence",
        ),
        (evidence.sandbox, "Missing complete successful sandbox evidence"),
    ):
        if not available:
            reasons.append(message)
    flags = {
        "sign_consistent": report.temporal_comparison.sign_consistent,
        "rank_ic_passed": abs(v.rank_ic) >= thresholds.min_valid_rank_ic,
        "rank_icir_passed": evidence.valid_primary_icir
        and abs(v.rank_icir) >= thresholds.min_valid_rank_icir,
        "resid_rank_ic_passed": evidence.valid_residual_ic
        and abs(v.style.resid_rank_ic) >= thresholds.min_valid_resid_rank_ic,
        "long_excess_positive": evidence.valid_quantile_5
        and v.distribution.long_excess_return is not None
        and v.distribution.long_excess_return > 0,
        "redundancy_passed": report.novelty.max_pool_corr < thresholds.max_pool_corr,
        "sandbox_passed": evidence.sandbox,
    }
    for name, passed in flags.items():
        optional = (
            name == "sign_consistent"
            and not thresholds.require_sign_consistency
            or name == "long_excess_positive"
            and not thresholds.require_positive_long_excess
        )
        if not passed and not optional:
            reasons.append(name + " condition failed")
    return GateResult(passed=not reasons, **flags, reasons=reasons)
