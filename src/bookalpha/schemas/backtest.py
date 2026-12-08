"""Synthesis settings and persisted backtest metrics."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

from .common import SplitMode


class SynthesisMode(str, Enum):
    EQUAL_WEIGHT = "equal_weight"
    ROLLING_ICIR = "rolling_icir"
    LIGHTGBM = "lightgbm"
    ALPHA158_INCREMENTAL = "alpha158_incremental"
    ALPHA158_BASELINE = "alpha158_baseline"


class PeriodMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ic: float | None = None
    icir: float | None = None
    rank_ic: float | None = None
    rank_icir: float | None = None
    quantile_5_monotonicity: float | None = None
    quantile_10_monotonicity: float | None = None
    long_short_annual_return: float | None = None
    annual_return: float | None = None
    excess_annual_return: float | None = None
    information_ratio: float | None = None
    sharpe: float | None = None
    max_drawdown: float | None = None
    excess_max_drawdown: float | None = None
    calmar: float | None = None
    daily_turnover: float | None = None


class FactorRankIC(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rank_ic: float | None = Field(ge=-1, le=1)
    trading_days: NonNegativeInt

    @model_validator(mode="after")
    def check_sample(self) -> FactorRankIC:
        if (self.rank_ic is None) != (self.trading_days == 0):
            raise ValueError("RankIC must be available exactly when its sample is nonempty")
        return self


class TestFactorRanks(BaseModel):
    """Stored in the existing metadata envelope of each finalized backtest."""

    model_config = ConfigDict(extra="forbid")

    primary_horizon: PositiveInt
    factors: dict[str, FactorRankIC]


class RobustnessMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_evaluated: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    acceptance_rate: float = Field(ge=0.0, le=1.0)
    rejected_count: int = Field(default=0, ge=0)
    reverted_count: int = Field(default=0, ge=0)
    abandoned_count: int = Field(default=0, ge=0)
    bh_fdr_significant_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    deflated_sharpe_ratio: float | None = None
    subperiod_metrics: dict[str, PeriodMetrics] = Field(default_factory=dict)


class DailyPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    trading_date: date
    split: Literal[SplitMode.TRAIN, SplitMode.VALID, SplitMode.TEST]
    nav: float = Field(gt=0)
    benchmark_nav: float = Field(gt=0)
    excess_return: float
    drawdown: float = Field(ge=-1, le=0)
    turnover: float = Field(ge=0)


class BacktestSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exp_id: str
    universe: str
    synthesis_mode: SynthesisMode
    train: PeriodMetrics
    valid: PeriodMetrics
    test: PeriodMetrics | None = None
    robustness: RobustnessMetrics | None = None
    factor_ids: list[str] = Field(default_factory=list)
    feature_importance: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    daily: list[DailyPoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_daily(self) -> BacktestSummary:
        if self.test is None and any(p.split == SplitMode.TEST for p in self.daily):
            raise ValueError("Test series requires Test metrics")
        order = [SplitMode.TRAIN, SplitMode.VALID, SplitMode.TEST]
        for previous, point in zip(self.daily, self.daily[1:], strict=False):
            if point.trading_date <= previous.trading_date:
                raise ValueError("daily dates must increase strictly")
            if order.index(point.split) < order.index(previous.split):
                raise ValueError("daily splits must be chronological")
        return self
