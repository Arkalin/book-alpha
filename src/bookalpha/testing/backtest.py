"""Synthetic curves for dashboard/report development, not Qlib performance."""

from __future__ import annotations

import pandas as pd

from bookalpha.config import ExperimentConfig
from bookalpha.schemas import BacktestSummary, DailyPoint, PeriodMetrics, SplitMode, SynthesisMode


def run_qlib_backtest(
    signal: pd.Series,
    *,
    exp_id: str,
    universe: str,
    synthesis_mode: SynthesisMode,
    config: ExperimentConfig,
    split_mode: SplitMode = SplitMode.EVOLUTION,
) -> BacktestSummary:
    dates = signal.index.get_level_values("datetime").unique().sort_values()
    splits = config.base.splits
    if split_mode != SplitMode.EVOLUTION or dates.max().date() > splits.valid.end_date:
        raise ValueError("Demo curves only support Train + Valid")
    points = []
    scale = (list(SynthesisMode).index(synthesis_mode) + 1) * 0.001
    for split in (SplitMode.TRAIN, SplitMode.VALID):
        bounds = getattr(splits, split.value)
        sample = [d.date() for d in dates if bounds.start_date <= d.date() <= bounds.end_date]
        nav = peak = 1.0
        for day, change in zip(sample[-3:], [scale, -scale, scale * 2], strict=True):
            nav *= 1 + change
            peak = max(peak, nav)
            points.append(
                DailyPoint(
                    trading_date=day,
                    split=split,
                    nav=nav,
                    benchmark_nav=1.0,
                    excess_return=change,
                    drawdown=nav / peak - 1,
                    turnover=0.12,
                )
            )
    return BacktestSummary(
        exp_id=exp_id,
        universe=universe,
        synthesis_mode=synthesis_mode,
        train=PeriodMetrics(rank_ic=0.035, daily_turnover=0.12, max_drawdown=-scale),
        valid=PeriodMetrics(rank_ic=0.022, daily_turnover=0.12, max_drawdown=-scale),
        daily=points,
        metadata={"is_mock": True},
        factor_ids=[str(signal.name)] if signal.name is not None else [],
    )
