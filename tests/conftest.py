"""Lightweight shared fixtures for the BookAlpha tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from bookalpha.schemas import (
    AgentDecision,
    ASTMetrics,
    ChunkMetadata,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DecaySymptom,
    DerivationType,
    DiagnosisReport,
    DistributionAsymmetryMetrics,
    DynamicCheckResult,
    EvolutionNode,
    FactorFamily,
    FitnessBreakdown,
    GateResult,
    HealthCheckResult,
    HorizonDecayMetrics,
    LibraryType,
    NodeStatus,
    NoveltyMetrics,
    RegimeMetrics,
    RejectReasonCategory,
    RevisionExtension,
    SandboxReport,
    SourceClaim,
    SplitDiagnosisMetrics,
    StyleAttributionMetrics,
    TemporalComparisonMetrics,
    TemporalDecayMetrics,
    Transferability,
    TurnoverCostMetrics,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_chunk_metadata() -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id="finding_alphas_ch07_p084_02",
        library_type=LibraryType.ALPHA_IDEA,
        book="Finding Alphas",
        chapter="Ch.7 Alpha and Reversal",
        page=84,
        factor_family=FactorFamily.REVERSAL,
        required_fields=["open", "close", "volume", "vwap"],
        unimplementable_fields=["orderbook_l2"],
        transferability=Transferability.PROXYABLE,
        proxy_hints=["Use the close-to-VWAP gap as a proxy for intraday pressure."],
        decay_symptoms=[DecaySymptom.FAST_HORIZON_DECAY, DecaySymptom.COST_EROSION],
        has_formula=True,
        mechanism_summary="Temporary price pressure can drive short-horizon reversal.",
        text=r"Raw formula: $\mathrm{close} - \mathrm{vwap}$",
        citation="Finding Alphas, Ch. 7, p. 84",
    )


@pytest.fixture
def sample_sandbox_report() -> SandboxReport:
    return SandboxReport(
        passed=False,
        runtime_seconds=0.12,
        error_type="ValidationFailure",
        error_message="Factor failed AST and truncation checks.",
        ast_metrics=ASTMetrics(
            passed=False,
            ast_nodes=41,
            max_depth=8,
            num_constants=3,
            edit_distance=1,
            constant_only_change=True,
            ast_dist_to_source=9,
            violations=["Only a numeric constant changed."],
        ),
        dynamic_check=DynamicCheckResult(
            passed=False,
            truncation_passed=False,
            perturbation_passed=True,
            sample_instruments=30,
            sample_dates=200,
            split_date="2023-08-18",
            first_divergent_date="2023-08-17",
            max_abs_diff=0.04,
        ),
        health_check=HealthCheckResult(
            passed=True,
            index_aligned=True,
            is_numeric=True,
            coverage=0.98,
            min_cross_sectional_std=0.02,
            nan_ratio=0.02,
        ),
    )


@pytest.fixture
def sample_diagnosis_report() -> DiagnosisReport:
    valid = SplitDiagnosisMetrics(
        ic=0.018,
        rank_ic=0.022,
        rank_icir=0.23,
        temporal=TemporalDecayMetrics(
            annual_ic={"2023": 0.018},
            annual_rank_ic={"2023": 0.022},
            rolling_60d_ic_slope=-0.001,
            rolling_120d_ic_slope=None,
        ),
        horizon=HorizonDecayMetrics(
            horizon_rank_ic={1: 0.035, 5: 0.022, 20: 0.003},
            horizon_rank_icir={1: 0.35, 5: 0.23, 20: 0.04},
            ar1_autocorr=0.68,
            half_life_days=1.8,
        ),
        regime=RegimeMetrics(
            trend_rank_ic={"bull": 0.024, "bear": 0.014},
            trend_rank_icir={"bull": 0.25, "bear": 0.16},
            volatility_rank_ic={"high": 0.01, "low": 0.03},
            volatility_rank_icir={"high": 0.12, "low": 0.34},
            volume_rank_ic={"high": 0.028, "low": 0.019},
            volume_rank_icir={"high": 0.32, "low": 0.20},
        ),
        style=StyleAttributionMetrics(
            raw_rank_ic=0.022,
            resid_rank_ic=0.014,
            raw_rank_icir=0.23,
            resid_rank_icir=0.15,
            style_exposures={"log_market_cap": 0.12},
            industry_ic_shares={"banking": 0.18},
        ),
        turnover_cost=TurnoverCostMetrics(
            top_n_daily_turnover=0.24,
            gross_annual_return=0.13,
            net_annual_return=0.05,
            gross_sharpe=1.1,
            net_sharpe=0.42,
            sharpe_erosion=0.68,
            tradable_rank_ic=0.019,
            limit_ic_loss=0.003,
        ),
        distribution=DistributionAsymmetryMetrics(
            ic_rank_ic_gap=0.004,
            skewness=0.22,
            kurtosis=0.74,
            quantile_5_monotonicity=0.9,
            quantile_10_monotonicity=None,
            long_excess_return=0.07,
            short_excess_return=-0.04,
            long_excess_share=0.64,
            quantile_returns={"Q1": -0.04, "Q5": 0.07},
        ),
    )
    train = SplitDiagnosisMetrics.model_validate(
        {
            **valid.model_dump(),
            "ic": 0.03,
            "rank_ic": 0.035,
            "rank_icir": 0.33,
            "temporal": {
                **valid.temporal.model_dump(),
                "annual_ic": {"2020": 0.03},
                "annual_rank_ic": {"2020": 0.035},
            },
            "horizon": {
                **valid.horizon.model_dump(),
                "horizon_rank_ic": {1: 0.040, 5: 0.035, 20: 0.011},
            },
            "style": {**valid.style.model_dump(), "resid_rank_ic": 0.025},
        }
    )
    return DiagnosisReport(
        factor_id="close_vwap_reversal",
        signal_sign=-1,
        sign_flipped=True,
        train=train,
        valid=valid,
        temporal_comparison=TemporalComparisonMetrics(
            ic_retention_ratio=0.6,
            rank_ic_retention_ratio=0.63,
            sign_consistent=True,
        ),
        decay_symptoms=[DecaySymptom.FAST_HORIZON_DECAY, DecaySymptom.COST_EROSION],
        novelty=NoveltyMetrics(
            max_pool_corr=0.74,
            most_similar_factor_id="overnight_reversal",
            max_corr_alpha158=0.42,
            most_similar_alpha158="ROC5",
            ast_dist_to_source=9,
        ),
        fitness=FitnessBreakdown(
            valid_rank_icir=0.23,
            valid_resid_rank_icir=0.15,
            resid_icir_bonus=0.075,
            decay_penalty=0.12,
            turnover_penalty=0.048,
            complexity_penalty=0.0,
            correlation_penalty=0.12,
            total_score=0.017,
        ),
        gate=GateResult(
            passed=False,
            sign_consistent=True,
            rank_ic_passed=True,
            rank_icir_passed=True,
            resid_rank_ic_passed=True,
            long_excess_positive=True,
            redundancy_passed=False,
            sandbox_passed=True,
            reasons=["Pool correlation exceeds the acceptance threshold."],
        ),
        summary="Fast signal decay and high turnover limit the refinement.",
    )


@pytest.fixture
def creative_extension() -> CreativeExtension:
    return CreativeExtension(
        delta_from_source="Start from the link between liquidity and price pressure.",
        economic_mechanism="Reversal is stronger where temporary price pressure is larger.",
        formula_latex=r"\mathrm{vwap}_t - \mathrm{close}_t",
        expected_failure_modes=["persistent trend"],
    )


@pytest.fixture
def sample_evolution_node(
    sample_chunk_metadata: ChunkMetadata,
    sample_diagnosis_report: DiagnosisReport,
) -> EvolutionNode:
    chunk = sample_chunk_metadata
    return EvolutionNode(
        node_id="node-3",
        seed_id="seed-1",
        parent_id="node-2",
        base_node_id="node-1",
        iteration=2,
        action=AgentDecision.REFINE,
        reverted_from="node-2",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=[
            SourceClaim(
                chunk_id=chunk.chunk_id,
                book=chunk.book,
                page=chunk.page,
                chapter=chunk.chapter,
                summary=chunk.mechanism_summary,
            ),
        ],
        creative_extension=RevisionExtension(
            target_symptoms=[DecaySymptom.FAST_HORIZON_DECAY],
            structural_changes="Smooth the price-pressure signal with an EMA.",
            formula_latex=r"\mathrm{EMA}(s_t, 5)",
        ),
        critic_review=CriticReview(
            decision=CriticDecision.APPROVE,
            reject_reason_category=RejectReasonCategory.NONE,
            grounding_feedback="The citation supports the reversal mechanism.",
            extension_feedback="Smoothing targets the observed short half-life.",
        ),
        reject_reason_category=RejectReasonCategory.NONE,
        rag_citations=["Finding Alphas, Ch. 7, p. 84"],
        novelty_metrics=sample_diagnosis_report.novelty,
        code='def compute_factor(df):\n    return df["close"] - df["vwap"]',
        code_diff='-    return df["close"]\n+    return df["close"] - df["vwap"]',
        sandbox_report=SandboxReport(passed=True, runtime_seconds=0.08),
        diagnosis=sample_diagnosis_report,
        fitness_score=sample_diagnosis_report.fitness.total_score,
        status=NodeStatus.REVERTED,
        created_at=datetime(2025, 1, 2, 3, 4, tzinfo=timezone.utc),
    )
