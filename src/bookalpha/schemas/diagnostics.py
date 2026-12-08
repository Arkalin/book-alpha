"""Six-dimensional factor diagnosis, novelty, fitness, and acceptance metrics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import DecaySymptom, SplitMode


class _DiagnosisModel(BaseModel):
    # Non-finite numbers would be serialized as null and lose their meaning on reload.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TemporalDecayMetrics(_DiagnosisModel):
    annual_ic: dict[str, float]
    annual_rank_ic: dict[str, float]
    rolling_60d_ic_slope: float | None
    rolling_120d_ic_slope: float | None


class TemporalComparisonMetrics(_DiagnosisModel):
    """Retention and sign agreement between the train and validation splits."""

    ic_retention_ratio: float | None
    rank_ic_retention_ratio: float | None
    sign_consistent: bool


class HorizonDecayMetrics(_DiagnosisModel):
    horizon_rank_ic: dict[int, float]
    horizon_rank_icir: dict[int, float]
    ar1_autocorr: float | None
    half_life_days: float | None


class RegimeMetrics(_DiagnosisModel):
    trend_rank_ic: dict[str, float]
    trend_rank_icir: dict[str, float]
    volatility_rank_ic: dict[str, float]
    volatility_rank_icir: dict[str, float]
    volume_rank_ic: dict[str, float]
    volume_rank_icir: dict[str, float]


class StyleAttributionMetrics(_DiagnosisModel):
    raw_rank_ic: float
    resid_rank_ic: float
    raw_rank_icir: float
    resid_rank_icir: float
    style_exposures: dict[str, float]
    industry_ic_shares: dict[str, float]


class TurnoverCostMetrics(_DiagnosisModel):
    top_n_daily_turnover: float
    gross_annual_return: float | None
    net_annual_return: float | None
    gross_sharpe: float | None
    net_sharpe: float | None
    sharpe_erosion: float | None
    tradable_rank_ic: float | None
    limit_ic_loss: float | None


class DistributionAsymmetryMetrics(_DiagnosisModel):
    ic_rank_ic_gap: float
    skewness: float | None
    kurtosis: float | None
    quantile_5_monotonicity: float | None
    quantile_10_monotonicity: float | None
    long_excess_return: float | None
    short_excess_return: float | None
    long_excess_share: float | None
    quantile_returns: dict[str, float]


class NoveltyMetrics(_DiagnosisModel):
    max_pool_corr: float = Field(ge=0.0, le=1.0)
    most_similar_factor_id: str | None = None
    max_corr_alpha158: float | None = Field(default=None, ge=0.0, le=1.0)
    most_similar_alpha158: str | None = None
    ast_dist_to_source: int | None = Field(default=None, ge=0)


class FitnessBreakdown(_DiagnosisModel):
    valid_rank_icir: float
    valid_resid_rank_icir: float
    resid_icir_bonus: float
    decay_penalty: float
    turnover_penalty: float
    complexity_penalty: float
    correlation_penalty: float
    total_score: float


class GateResult(_DiagnosisModel):
    passed: bool
    sign_consistent: bool
    rank_ic_passed: bool
    rank_icir_passed: bool
    resid_rank_ic_passed: bool
    long_excess_positive: bool
    redundancy_passed: bool
    sandbox_passed: bool
    reasons: list[str] = Field(default_factory=list)


class SplitDiagnosisMetrics(_DiagnosisModel):
    """Aggregate IC and the six diagnostic dimensions for one data split."""

    ic: float
    rank_ic: float
    rank_icir: float
    temporal: TemporalDecayMetrics
    horizon: HorizonDecayMetrics
    regime: RegimeMetrics
    style: StyleAttributionMetrics
    turnover_cost: TurnoverCostMetrics
    distribution: DistributionAsymmetryMetrics


class DiagnosticEvidence(_DiagnosisModel):
    """Whether required measurements exist; false is distinct from a measured zero."""

    train_primary_icir: bool = False
    valid_primary_icir: bool = False
    train_residual_ic: bool = False
    valid_residual_ic: bool = False
    train_quantile_5: bool = False
    valid_quantile_5: bool = False
    sandbox: bool = False


class DiagnosisReport(_DiagnosisModel):
    factor_id: str | None = None
    split_mode: SplitMode = SplitMode.EVOLUTION
    primary_horizon: int = Field(default=5, ge=1)
    signal_sign: Literal[1, -1] = 1
    sign_flipped: bool = False
    train: SplitDiagnosisMetrics
    valid: SplitDiagnosisMetrics
    temporal_comparison: TemporalComparisonMetrics
    decay_symptoms: list[DecaySymptom] = Field(default_factory=list)
    novelty: NoveltyMetrics
    fitness: FitnessBreakdown
    gate: GateResult
    summary: str | None = None
    evidence: DiagnosticEvidence | None = None
