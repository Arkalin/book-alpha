"""Qlib daily open execution and split-local reporting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from bookalpha.backtest.metrics import period_report
from bookalpha.data import loader
from bookalpha.schemas import BacktestSummary, DailyPoint, PeriodMetrics, SplitMode, SynthesisMode

if TYPE_CHECKING:
    from bookalpha.config import ExperimentConfig

_BENCHMARK = {"csi300": "SH000300", "csi500": "SH000905"}
_INITIAL_CASH = 100_000_000.0


def _execute(
    provider: Any,
    dates: pd.DatetimeIndex,
    scores: pd.Series,
    eligible: pd.MultiIndex,
    universe: str,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, dict[str, str]]:
    from qlib.backtest import backtest  # type: ignore[import-untyped,import-not-found]
    from qlib.contrib.strategy.signal_strategy import (  # type: ignore[import-untyped,import-not-found]
        TopkDropoutStrategy,
    )

    from bookalpha.backtest.exchange import UniverseExchange

    settings = getattr(config.backtest.strategies, universe)
    if settings.topk < 1 or not 0 <= settings.n_drop <= settings.topk:
        raise ValueError("TopkDropout requires topk >= 1 and 0 <= n_drop <= topk")
    matching, costs = config.backtest.matching, config.backtest.costs
    if matching.signal_delay_days != 1 or matching.execution_price != "open":
        raise ValueError("The forward-open label and execution flags require T+1 open execution")
    if min(costs.buy_commission, costs.sell_commission, costs.slippage, costs.stamp_duty) < 0:
        raise ValueError("Trading costs cannot be negative")
    if len(dates) < 2:
        raise ValueError("A split needs at least two trading sessions")

    benchmark = _BENCHMARK[universe]
    close = provider.features([benchmark], ["$close"], dates[0], dates[-1])
    close = close["$close"].droplevel("instrument").reindex(dates)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError(f"Missing or invalid benchmark closes for {benchmark}")
    benchmark_returns = close.pct_change().fillna(0.0)

    # Qlib substitutes close when a deal price is missing. Block that order
    # explicitly, and apply directional flags at the actual execution open.
    common = "If($open > 0, 0, 1)"
    if matching.enable_suspension_filter:
        common += " + $is_suspended"
    buy, sell = common + " + $is_st", common
    if matching.enable_limit_filter:
        buy += " + $open_limit_up"
        sell += " + $open_limit_down"
    exchange = UniverseExchange(
        eligible=eligible,
        codes=list(eligible.get_level_values("instrument").unique()),
        start_time=dates[1],
        end_time=dates[-1],
        deal_price="$open",
        limit_threshold=(buy, sell),
        open_cost=costs.buy_commission + costs.slippage,
        close_cost=costs.sell_commission + costs.stamp_duty + costs.slippage,
        min_cost=0.0,
    )
    strategy = TopkDropoutStrategy(
        signal=scores.dropna(),
        topk=settings.topk,
        n_drop=settings.n_drop,
        # Qlib's bottom slice [-n_drop:] includes every holding when n_drop=0.
        hold_thresh=len(dates) if settings.n_drop == 0 else int(matching.enforce_t_plus_1),
        forbid_all_trade_at_limit=False,
    )
    # TopkDropout already reads the previous session's signal. Starting on
    # day 2 also prevents a split's first order from using another split.
    portfolio, _ = backtest(
        start_time=dates[1],
        end_time=dates[-1],
        strategy=strategy,
        executor={
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        benchmark=benchmark_returns,
        account=_INITIAL_CASH,
        exchange_kwargs={"exchange": exchange},
    )
    report, held_positions = portfolio["1day"]
    daily = report[["return", "cost", "bench", "turnover"]]
    if not daily.index.equals(dates[1:]):
        raise ValueError("Qlib report dates do not match the exchange calendar")
    first = pd.DataFrame(0.0, index=dates[:1], columns=daily.columns)
    # A delisting without a settlement price can strand a held position at
    # Qlib's last mark. Record affected names rather than invent a payout.
    spans = provider.list_instruments(provider.instruments("all"), dates[1], dates[-1])
    expiring = {
        code: intervals[-1][1] for code, intervals in spans.items() if intervals[-1][1] < dates[-1]
    }
    stale = {}
    if expiring:
        for day, position in held_positions.items():
            for code in expiring.keys() & position.get_stock_list():
                if day > expiring[code]:
                    stale[code] = str(expiring[code].date())
    return pd.concat([first, daily]), stale


def run_qlib_backtest(
    signal: pd.Series,
    *,
    exp_id: str,
    universe: str,
    synthesis_mode: SynthesisMode,
    config: ExperimentConfig,
    split_mode: SplitMode = SplitMode.EVOLUTION,
) -> BacktestSummary:
    """Evaluate a signal on independent, initially all-cash accounts in each split."""
    if universe not in _BENCHMARK:
        raise ValueError(f"Unsupported backtest universe {universe!r}")
    if split_mode == SplitMode.TEST and not config.config_frozen:
        raise ValueError("Test evaluation requires a frozen experiment configuration")
    if signal.index.names != ["datetime", "instrument"] or not signal.index.is_unique:
        raise ValueError("Expected unique signal index (datetime, instrument)")
    market = loader.load_market_data(config.base, universe=universe, mode=split_mode)
    if not signal.index.isin(market.index).all():
        raise ValueError("Signal contains rows outside the requested split or eligible universe")
    horizon = config.base.labels.primary_horizon
    labels = loader.load_forward_returns(
        config.base, universe=universe, mode=split_mode, horizons=[horizon], market=market
    )[horizon]
    splits = (
        (SplitMode.TRAIN, SplitMode.VALID)
        if split_mode == SplitMode.EVOLUTION
        else (SplitMode(split_mode),)
    )
    values = signal.reindex(market.index).astype(float)
    if np.isinf(values).any():
        raise ValueError("Signal contains infinity")
    summaries: dict[SplitMode, PeriodMetrics] = {}
    subperiods: dict[str, dict[str, Any]] = {}
    stale: dict[str, dict[str, str]] = {}
    points: list[DailyPoint] = []
    with loader.qlib_provider(config.base, split_mode) as provider:
        for split in splits:
            bounds = getattr(config.base.splits, split.value)
            dates = pd.DatetimeIndex(
                provider.calendar(str(bounds.start_date), str(bounds.end_date))
            )
            subset = values.loc[values.index.get_level_values("datetime").isin(dates)]
            if subset.dropna().empty:
                raise ValueError(f"No finite scores for the {split.value} period")
            split_labels = labels.reindex(subset.index)
            report, stale[split.value] = _execute(
                provider, dates, subset, subset.index, universe, config
            )
            metrics, series = period_report(report, subset, split_labels, split, horizon)
            summaries[split] = metrics
            points.extend(series)
            for period in config.backtest.stats.extreme_subperiods:
                sample = report.loc[str(period.start_date) : str(period.end_date)]
                if sample.empty:
                    continue
                # Forward labels must also mature within the subperiod.
                days = subset.index.get_level_values("datetime")
                score_window = subset.loc[days.isin(sample.index[: -(horizon + 1)])]
                label_window = split_labels.reindex(score_window.index)
                stats, _ = period_report(sample, score_window, label_window, split, horizon)
                subperiods[period.name] = stats.model_dump()
    return BacktestSummary(
        exp_id=exp_id,
        universe=universe,
        synthesis_mode=synthesis_mode,
        train=summaries.get(SplitMode.TRAIN, PeriodMetrics()),
        valid=summaries.get(SplitMode.VALID, PeriodMetrics()),
        test=summaries.get(SplitMode.TEST),
        factor_ids=signal.attrs.get("factor_ids", [str(signal.name)] if signal.name else []),
        feature_importance=signal.attrs.get("feature_importance", {}),
        metadata={
            **signal.attrs.get("metadata", {}),
            "is_mock": False,
            "benchmark": _BENCHMARK[universe],
            "initial_cash": _INITIAL_CASH,
            "account_reset": "New cash account and rebased benchmark at each split's first close",
            "held_past_quote_coverage": stale,
            "subperiod_metrics": subperiods,
        },
        daily=points,
    )


def run_alpha158_baseline(
    config: ExperimentConfig,
    *,
    exp_id: str,
    universe: str,
    split_mode: SplitMode = SplitMode.EVOLUTION,
) -> BacktestSummary:
    """Fit the Alpha158-only comparator on the same Train/Valid protocol as the pool."""
    from bookalpha.backtest.synthesis import fit_synthesis

    if split_mode == SplitMode.TEST and not config.config_frozen:
        raise ValueError("Test evaluation requires a frozen experiment configuration")
    primary = config.base.universe.primary
    history = loader.load_market_data(config.base, universe=primary)
    features = loader.load_alpha158(config.base, universe=primary)
    horizon = config.base.labels.primary_horizon
    labels = loader.load_forward_returns(
        config.base, universe=primary, horizons=[horizon], market=history
    )[horizon]
    model = fit_synthesis(
        {},
        labels,
        mode=SynthesisMode.ALPHA158_BASELINE,
        config=config.backtest,
        splits=config.base.splits,
        alpha158=features,
        random_seed=config.base.random_seed,
    )
    if split_mode == SplitMode.TEST or universe != primary:
        features = loader.load_alpha158(config.base, universe=universe, mode=split_mode)
    elif split_mode != SplitMode.EVOLUTION:
        bounds = getattr(config.base.splits, split_mode.value)
        features = features.loc[str(bounds.start_date) : str(bounds.end_date)]
    signal = model.predict({}, alpha158=features)
    return run_qlib_backtest(
        signal,
        exp_id=exp_id,
        universe=universe,
        synthesis_mode=SynthesisMode.ALPHA158_BASELINE,
        config=config,
        split_mode=split_mode,
    )
